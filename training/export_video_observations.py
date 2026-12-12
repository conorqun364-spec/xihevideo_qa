"""Export source-timestamped observations for offline traffic or fire/smoke calibration."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from fractions import Fraction
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def write_row(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


class SampleClock:
    """Choose the first source frame in each time bin, keeping its unmodified PTS."""
    def __init__(self, fps):
        self.fps = fps
        self.origin = None
        self.previous = None
        self.slot = -1

    def tick(self, pts, time_base):
        t = pts * time_base
        if self.previous is not None and t <= self.previous:
            raise ValueError(f"Source frame PTS is not strictly increasing: {pts}")
        self.previous = t
        if self.origin is None:
            self.origin = t
        slot = (t - self.origin) * self.fps if self.fps else self.slot + 1
        slot = int(slot)
        if slot == self.slot:
            return None
        self.slot = slot
        return slot


def append_coverage(intervals, pts, interrupted):
    if not intervals or interrupted:
        intervals.append([pts, pts])
    else:
        intervals[-1][1] = pts


def tracker_options(args):
    import yaml
    from ultralytics.utils import ROOT

    path = args.tracker or ROOT / "cfg" / "trackers" / "bytetrack.yaml"
    settings = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(settings, dict) or settings.get("tracker_type") != "bytetrack":
        raise ValueError("Expected a ByteTrack YAML with tracker_type: bytetrack")
    for name in ("track_low_thresh", "track_high_thresh", "new_track_thresh", "match_thresh"):
        if type(settings.get(name)) not in (int, float) or not 0 <= settings[name] <= 1:
            raise ValueError(f"Expected {name} in [0, 1]")
    if not args.conf <= settings["track_low_thresh"] < settings["track_high_thresh"]:
        raise ValueError("Expected collection conf <= track_low_thresh < track_high_thresh")
    if type(settings.get("track_buffer")) is not int or settings["track_buffer"] < 1:
        raise ValueError("track_buffer must be a positive integer")
    if type(settings.get("fuse_score")) is not bool:
        raise ValueError("fuse_score must be a boolean")
    return settings


def slicing_profile(args):
    size = getattr(args, "tile_size", 0)
    if not size:
        return None
    if args.task != "fire-smoke" or size < 32 or size % 32:
        raise ValueError("Smoke slicing requires fire-smoke task and tile size divisible by 32")
    if not (0 <= args.tile_overlap < 1 and args.tile_batch >= 1 and 0 < args.tile_merge_iou <= 1):
        raise ValueError("Invalid smoke slicing overlap, batch or merge IoU")
    return dict(size=size, overlap=args.tile_overlap, batch=args.tile_batch,
                merge_iou=args.tile_merge_iou, classes=["smoke"], include_full_frame=True,
                adapter_sha256=file_digest(Path(__file__).with_name("sliced_detection.py")))


def detect(model, image, args):
    import numpy as np

    if getattr(args, "tile_size", 0):
        from sliced_detection import predict_sliced
        from ultralytics.engine.results import Boxes
        rows, info = predict_sliced(model, image, imgsz=args.imgsz, device=args.device,
                                   conf=args.conf, iou=args.iou, max_det=args.max_det,
                                   tile_size=args.tile_size, overlap=args.tile_overlap,
                                   tile_batch=args.tile_batch, merge_iou=args.tile_merge_iou)
        boxes = Boxes(rows, image.shape[:2])
        detections = [{"class": model.names[int(label)], "score": float(score), "xyxy": xyxy.tolist()}
                      for xyxy, score, label in zip(boxes.xyxyn, boxes.conf, boxes.cls, strict=True)]
        return boxes, detections, info["invalid_geometry_count"]

    result = model.predict(image, imgsz=args.imgsz, device=args.device, conf=args.conf,
                           iou=args.iou, max_det=args.max_det, classes=[1] if args.task == "traffic" else None,
                           rect=False, half=False, verbose=False)[0]
    boxes = result.boxes.cpu().numpy()
    coords = boxes.xyxyn
    if not np.isfinite(boxes.data).all():
        raise ValueError("Detector returned a non-finite box, class or score")
    valid = (coords[:, 2:] > coords[:, :2]).all(axis=1)
    if (coords < 0).any() or (coords > 1).any():
        raise ValueError("Detector returned coordinates outside the decoded frame")
    invalid_count = int((~valid).sum())
    boxes = boxes[valid]
    detections = [
        {"class": result.names[int(label)], "score": float(score), "xyxy": xyxy.tolist()}
        for xyxy, score, label in zip(boxes.xyxyn, boxes.conf, boxes.cls, strict=True)
    ]
    return boxes, detections, invalid_count


def export(args):
    slicing = slicing_profile(args)
    if version("ultralytics") != "8.4.0":
        raise ValueError("Use ultralytics==8.4.0 for this tracker and detector adapter")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    from av import open as open_video
    from ultralytics import YOLO

    is_traffic = args.task == "traffic"
    if is_traffic:
        import lap  # Required up front so the tracker does not try to install it on import.
        from ultralytics.trackers.byte_tracker import BYTETracker

    weights, video = args.weights.resolve(strict=True), args.video.resolve(strict=True)
    if weights.suffix.lower() != ".pt":
        raise ValueError("Expected local .pt detection weights")
    if args.output.exists():
        raise FileExistsError(args.output)
    file_stats = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in (weights, video)}
    names = ["person", "vehicle"] if is_traffic else ["fire", "smoke"]
    model = YOLO(str(weights))
    if model.task != "detect" or model.names != dict(enumerate(names)):
        raise ValueError(f"Expected a detection checkpoint with classes {names}")
    settings = tracker_options(args) if is_traffic else None
    common = dict(camera_id=args.camera_id, source_video_id=args.source_video_id,
                  source_sha256=file_digest(video), weights_sha256=file_digest(weights),
                  collection_confidence=args.conf)
    packages = ["ultralytics", "torch", "av"] + (["lap"] if is_traffic else [])
    profile = dict(weights_sha256=common["weights_sha256"], names=names, imgsz=args.imgsz, fps=args.fps,
                   device=args.device, iou=args.iou, confidence=args.conf, max_det=args.max_det,
                   max_gap_seconds=args.max_gap, rect=False, half=False, tracker=settings,
                   versions={name: version(name) for name in packages})
    if slicing is not None:
        profile["slicing"] = slicing
    common["detector_profile_sha256"] = hashlib.sha256(
        json.dumps(profile, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    run = dict(**common, task=args.task, source=str(video), weights=str(weights), profile=profile,
               status="running", coverage_pts=[], sampled=0, analyzed=0, corrupt=0,
               invalid_detections=0, decoded=0)
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = args.output / "run.json"
    write_json(metadata, run)
    pending_frames = args.output / "frames.partial"
    pending_tracks = args.output / "tracks.partial"
    max_gap = Fraction(str(args.max_gap))
    try:
        with ExitStack() as resources:
            container = resources.enter_context(open_video(str(video)))
            stream = container.streams.video[args.video_stream]
            tb = Fraction(stream.time_base)
            if tb <= 0:
                raise ValueError("Invalid source time base")
            time_base = f"{tb.numerator}/{tb.denominator}"
            cadence = Fraction(args.fps)
            if is_traffic and stream.average_rate and stream.average_rate > 0:
                cadence = min(cadence, Fraction(stream.average_rate))
            clock = SampleClock(cadence)
            run.update(stream_index=stream.index, time_base=time_base,
                       sampling_rate_limit_hz=str(cadence) if cadence else None)
            frames = resources.enter_context(pending_frames.open("x", encoding="utf-8"))
            tracks = resources.enter_context(pending_tracks.open("x", encoding="utf-8")) if is_traffic else None
            tracker = BYTETracker(SimpleNamespace(**settings), frame_rate=float(cadence)) if is_traffic else None
            previous_slot = previous_pts = previous_size = None
            interrupted = True
            segment = -1
            for index, frame in enumerate(container.decode(stream)):
                run["decoded"] += 1
                if frame.pts is None or frame.time_base is None or Fraction(frame.time_base) != tb:
                    raise ValueError(f"Missing PTS or changing time base at source frame {index}")
                pts = frame.pts
                run.setdefault("first_decoded_pts", pts)
                run["last_decoded_pts"] = pts
                slot = clock.tick(pts, tb)
                if slot is None:
                    if frame.is_corrupt:
                        interrupted = True
                    continue
                run["sampled"] += 1
                size = (frame.width, frame.height)
                row = dict(**common, pts=pts, time_base=[tb.numerator, tb.denominator],
                           frame_id=f"{stream.index}:{pts}", source_frame_index=index)
                if frame.is_corrupt:
                    write_row(frames, dict(**row, status="error", detections=[], reason="corrupt_frame"))
                    run["corrupt"] += 1
                    interrupted = True
                    continue
                if previous_pts is not None and (pts - previous_pts) * tb > max_gap:
                    interrupted = True
                if size != previous_size or (previous_slot is not None and slot != previous_slot + 1):
                    interrupted = True
                if interrupted:
                    segment += 1
                    if tracker is not None:
                        tracker.reset()
                image = frame.to_ndarray(format="bgr24")
                boxes, detections, invalid = detect(model, image, args)
                write_row(frames, dict(**row, status="ok", detections=detections,
                                       segment=segment, invalid_geometry_count=invalid))
                run["analyzed"] += 1
                run["invalid_detections"] += invalid
                if tracker is not None:
                    for x1, y1, x2, y2, track_id, score, cls, _ in tracker.update(boxes, image):
                        if int(cls) != 1:
                            raise ValueError("Unexpected non-vehicle track")
                        box = [min(1., max(0., float(v) / span))
                               for v, span in zip((x1, y1, x2, y2), size * 2, strict=True)]
                        if box[2] <= box[0] or box[3] <= box[1]:
                            raise ValueError(f"Invalid ByteTrack box at source PTS {pts}")
                        write_row(tracks, dict(**common, pts=pts, time_base=time_base, observed=True,
                                               track_id=f"{segment}:{int(track_id)}", score=float(score),
                                               bbox_xyxy=box))
                append_coverage(run["coverage_pts"], pts, interrupted)
                previous_slot, previous_pts, previous_size = slot, pts, size
                interrupted = False
            if not run["analyzed"]:
                raise ValueError("Video has no successfully analyzed frames")
        if any(signature != (p.stat().st_size, p.stat().st_mtime_ns) for p, signature in file_stats.items()):
            raise ValueError("Source video or weights changed during export")
        pending_frames.rename(args.output / "frames.jsonl")
        if is_traffic:
            pending_tracks.rename(args.output / "tracks.jsonl")
        run["status"] = "completed"
        write_json(metadata, run)
    except BaseException as exc:
        run.update(status="failed", error=str(exc))
        write_json(metadata, run)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="task", required=True)
    for task in ("traffic", "fire-smoke"):
        mode = modes.add_parser(task)
        for name in ("video", "weights", "output"):
            mode.add_argument("--" + name, type=Path, required=True)
        mode.add_argument("--camera-id", required=True)
        mode.add_argument("--source-video-id", required=True)
        mode.add_argument("--imgsz", type=int, default=640)
        mode.add_argument("--max-det", type=int, default=300)
        mode.add_argument("--device", default="cpu", help="cpu or a CUDA index, e.g. 0")
        mode.add_argument("--iou", type=float, default=0.7)
        mode.add_argument("--conf", type=float, default=0.05)
        mode.add_argument("--max-gap", type=float, default=1.)
        mode.add_argument("--video-stream", type=int, default=0, help="Ordinal among video streams")
        mode.add_argument("--fps", type=int, default=10 if task == "traffic" else 0,
                          help="Maximum observations per source second; 0 means all frames (fire-smoke only)")
        if task == "traffic":
            mode.add_argument("--tracker", type=Path, help="ByteTrack YAML for this candidate")
        else:
            mode.add_argument("--tile-size", type=int, default=0, help="Optional smoke crop size in source pixels; 0 disables slicing")
            mode.add_argument("--tile-overlap", type=float, default=.2)
            mode.add_argument("--tile-batch", type=int, default=4)
            mode.add_argument("--tile-merge-iou", type=float, default=.5)
    args = parser.parse_args()
    if args.imgsz < 32 or args.imgsz % 32 or args.max_det < 1 or args.fps < int(args.task == "traffic"):
        parser.error("Invalid imgsz, max-det or fps")
    if not (0 < args.max_gap and math.isfinite(args.max_gap) and 0 <= args.conf <= 1 and 0 < args.iou <= 1):
        parser.error("Invalid max-gap, conf or iou")
    if args.video_stream < 0 or not args.camera_id.strip() or not args.source_video_id.strip():
        parser.error("Invalid stream or source identifiers")
    export(args)


if __name__ == "__main__":
    main()
