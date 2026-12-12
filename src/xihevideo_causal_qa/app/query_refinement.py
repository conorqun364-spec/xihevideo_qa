"""Bounded source-media observations owned by one query, never the video index.

Call prepare() on the SQLite owner thread: initially for audio, and only after
unsuccessful verification for visual questions. Freeze the StoredEvidence
manifest after the query so every added dependency is replayed.
Frame intervals are source PTS intervals, not the distance between samples.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
import tempfile
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

from PIL import Image, ImageChops, ImageStat

from xihevideo_causal_qa.app.ingestion import transcript_segments, validate_captions
from xihevideo_causal_qa.app.preprocessing_adapter import run_process
from xihevideo_causal_qa.app.query_providers import StoredEvidence, audio_question, structured
from xihevideo_causal_qa.contracts import canonical_json, sha256_digest
from xihevideo_causal_qa.events.observation import EvidenceArtifact, EvidenceSpan
from xihevideo_causal_qa.media.timeline import AnalysisWindowMapping, LocalTimeSpan, TimelineContext
from xihevideo_causal_qa.query.intent_router import QuestionKind, classify_question_kind
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.media_fingerprint import compute_source_checksum
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan, TimeBasis
from xihevideo_causal_qa.storage.artifact_contracts import ArtifactKind, ArtifactRef
from xihevideo_causal_qa.storage.occurrence_repository import OccurrenceRepository


MAX_FRAMES = 8
MAX_WINDOW_MS = 12_000
MAX_TEMPORAL_DECODED_FRAMES = 240
MAX_TEMPORAL_IMAGES = 32


def prepare_refinement(evidence, settings, objects, artifacts, scope, revision, query_id, models, cancellation):
    """Construct a lazy query refiner; construction never decodes or calls models."""
    return QueryRefinement(evidence, settings, objects, artifacts, scope, revision, query_id, models, cancellation)


class QueryRefinement:
    def __init__(self, evidence, settings, objects, artifacts, scope, revision, query_id, models, cancellation):
        self.evidence, self.settings, self.objects = evidence, settings, objects
        self.artifacts, self.scope, self.revision = artifacts, scope, revision
        self.models, self.cancellation = models, cancellation
        self.namespace = sha256_digest((scope, query_id)).split(':')[1]
        self.protection_owner = cancellation.run_id or query_id
        self.gaps = []
        self.prepared = False
        self.temporal_ids = ()
        self.temporal_complete = False
        self.temporal_window = None
        self._temporal_prepared = False
        self._temporal_window_clipped = False
        self._temporal_decoded_ms = ()
        self._temporal_selected_ms = ()

    def temporal_prior_frame_ms(self, target_start_ms):
        """Return the preceding decoded timestamp only for a complete selected frame."""
        if (not self.temporal_complete or type(target_start_ms) is not int or
                target_start_ms not in self._temporal_selected_ms):
            return None
        index = self._temporal_decoded_ms.index(target_start_ms)
        return self._temporal_decoded_ms[index - 1] if index else None

    def _run(self, command):
        self.cancellation.guard_new_work()
        timeout = min(30.0, self.settings.timeout)
        if self.cancellation.deadline is not None:
            timeout = min(timeout, (self.cancellation.deadline - datetime.now(timezone.utc)).total_seconds())
        result = run_process(command, timeout=max(.001, timeout), cancel_event=self.cancellation.event)
        self.cancellation.guard_new_work()
        if result.returncode:
            raise ContractError(ErrorCode.PROVIDER_UNAVAILABLE, 'query source media decode failed')
        return result

    def _window(self, question, duration, span):
        rows = sorted(self.evidence.rows.values(), key=lambda row: row['start_ms'])
        audio = audio_question(question)
        relevant = [row for row in rows if row.get('modality') == 'asr'] if audio else rows
        kind = classify_question_kind(question)
        if not audio and kind is QuestionKind.GENERAL:
            return None
        if span is not None:
            if not isinstance(span, GlobalTimeSpan) or not 0 <= span.start_ms < span.end_ms <= duration:
                raise ContractError(ErrorCode.TIMELINE_MISMATCH, 'refinement target escaped source timeline')
            end = min(span.end_ms, span.start_ms + MAX_WINDOW_MS)
            if end < span.end_ms:
                self.gaps.append('query_refinement_window_limited')
            return span.start_ms, end
        if not audio and duration > MAX_WINDOW_MS:
            self.gaps.append('query_refinement_window_limited')
            return None
        if not audio and rows:
            covered = sum(min(100, row['end_ms'] - row['start_ms']) for row in rows
                          if row['id'] in self.evidence.images)
            if covered >= duration / 2:
                return None
        start = 0
        if duration > MAX_WINDOW_MS:
            # Prefer an explicitly requested time or a broad stored proposal;
            # otherwise this is only an opening-window search, never full recall.
            time = re.search(r'(\d+(?:\.\d+)?)\s*(?:s\b|seconds?\b|\u79d2)', question, re.I)
            broad = next((row for row in relevant if row['end_ms'] - row['start_ms'] > 1000), None)
            center = int(float(time.group(1)) * 1000) if time else broad['start_ms'] if broad else 0
            start = max(0, min(duration - MAX_WINDOW_MS, center - MAX_WINDOW_MS // 2))
            self.gaps.append('query_refinement_window_limited')
        return start, min(duration, start + MAX_WINDOW_MS)

    def prepare(self, question, span=None):
        self.cancellation.guard_new_work()
        if self.prepared:
            return self
        self.prepared = True
        return self._prepare(question, self._window(question, self.revision.duration_ms, span))

    def prepare_temporal(self, question, span=None):
        """Decode a bounded source window before temporal localization."""
        self.cancellation.guard_new_work()
        if self._temporal_prepared:
            return self
        duration = self.revision.duration_ms
        if span is not None:
            if (not isinstance(span, GlobalTimeSpan) or
                    not 0 <= span.start_ms < span.end_ms <= duration or
                    span.end_ms - span.start_ms > MAX_WINDOW_MS):
                raise ContractError(ErrorCode.TIMELINE_MISMATCH, 'temporal target escaped bounded source timeline')
            window = (span.start_ms, span.end_ms)
        elif duration <= MAX_WINDOW_MS:
            window = (0, duration)
        else:
            self.gaps.append('query_refinement_window_limited')
            return self
        return self._prepare(question, window, temporal=True)

    def _prepare(self, question, window, *, temporal=False):
        if window is None:
            return self
        media = self.artifacts.media_repository
        mappings = [mapping for mapping in media.list_pts_mappings(self.scope.revision_id)
                    if mapping.mapping_status == 'valid']
        if not mappings:
            self.gaps.append('query_refinement_mapping_missing')
            return self
        versions = {OccurrenceRepository(self.artifacts._connection).get_evidence_span(row['id']).timestamp_mapping_version
                    for row in self.evidence.rows.values()}
        self.mapping = next((mapping for mapping in mappings if mapping.timestamp_mapping_version in versions), mappings[-1])
        if ((self.mapping.revision_id, self.mapping.source_checksum, self.mapping.timeline_version) !=
                (self.scope.revision_id, self.scope.source_checksum, self.scope.timeline_version)):
            raise ContractError(ErrorCode.REVISION_MISMATCH, 'refinement mapping source mismatch')
        end = min(window[1], math.floor(self.mapping.rows[-1].global_ms))
        if window[0] >= end:
            self.gaps.append('query_refinement_window_missing')
            return self
        self.window = window[0], end
        if temporal:
            self.temporal_window = self.window
            self._temporal_window_clipped = self.window != window
            if self._temporal_window_clipped:
                self.gaps.append('query_refinement_window_missing')
        self.path = self.objects.path_for(self.revision.storage_key)
        if compute_source_checksum(str(self.path)) != self.scope.source_checksum:
            raise ContractError(ErrorCode.REVISION_MISMATCH, 'refinement source checksum mismatch')
        probe = self._run([self.settings.ffprobe, '-v', 'error', '-protocol_whitelist', 'file,pipe',
            '-show_streams', '-show_entries', 'format=start_time:stream=codec_type', '-of', 'json', str(self.path)])
        self.source_info = json.loads(probe.stdout)
        if not temporal and audio_question(question) and not any(stream.get('codec_type') == 'audio'
                                               for stream in self.source_info.get('streams', ())):
            self.gaps.append('source_audio_verification_missing')
            return self
        with tempfile.TemporaryDirectory(prefix='xihe-query-') as directory:
            if temporal:
                self._temporal_frames(Path(directory))
            elif audio_question(question):
                self._audio(Path(directory))
            else:
                self._frames(Path(directory))
        self.cancellation.guard_new_work()
        if temporal:
            self._temporal_prepared = True
        return self

    def _put(self, payload, kind, media_type, sources, identity):
        self.cancellation.guard_new_work()
        checksum = 'sha256:' + hashlib.sha256(payload).hexdigest()
        key = sha256_digest((identity, checksum, tuple(sources))).split(':')[1]
        ref = ArtifactRef.create(kind=kind, scope=self.scope,
            storage_key=f'query-refinement/{self.namespace}/{key}', content_digest=checksum,
            size_bytes=len(payload), media_type=media_type, source_refs=tuple(sources),
            provenance=('application:query-refinement:v1',), created_at=datetime.now(timezone.utc))
        self.artifacts.put(payload, ref)
        self.artifacts.media_repository.add_active_artifact_reference(ref.artifact_id,
            reference_type='query_evidence', owner_id=self.protection_owner, created_at=ref.created_at)
        # Fail closed if external cleanup raced publication and protection.
        self.artifacts.read(ref)
        self.evidence.references[ref.artifact_id] = ref
        return ref

    def _register(self, text, start, end, modality, sources, *, thumbnail=None):
        if not 0 <= start < end <= min(self.revision.duration_ms, self.mapping.rows[-1].global_ms):
            raise ContractError(ErrorCode.TIMELINE_MISMATCH, 'refined evidence exceeds source timeline')
        reference = self._put(text.encode('utf-8'), ArtifactKind.EVIDENCE, 'text/plain; charset=utf-8',
                              sources, (modality, start, end))
        mapping = AnalysisWindowMapping('query-' + self.namespace,
            TimelineContext(self.scope.revision_id, self.scope.source_checksum, self.scope.timeline_version),
            LocalTimeSpan(start, end, TimeBasis.ANALYSIS_WINDOW_LOCAL), GlobalTimeSpan(start, end),
            self.mapping.timestamp_mapping_version, self.revision.policy_config_hash)
        artifact = EvidenceArtifact(reference, modality, start, end,
            self.settings.asr_model if modality == 'asr' else self.settings.vlm_model,
            'configured', 'application-query-refinement-v1', sources[0],
            ('application:query-refinement:v1', 'coverage:partial'))
        span = EvidenceSpan.from_artifact(artifact, mapping)
        OccurrenceRepository(self.artifacts._connection).append_evidence_spans((span,))
        row = dict(id=span.evidence_id, artifact_id=reference.artifact_id, start_ms=start, end_ms=end,
            description=text, thumbnail_key=thumbnail.storage_key if thumbnail else None)
        # Reuse every original StoredEvidence lineage and immutable-text check.
        loaded = StoredEvidence(self.artifacts._connection, self.artifacts, [row], self.scope,
                                self.revision.duration_ms, self.cancellation)
        self.evidence.rows.update(loaded.rows)
        self.evidence.images.update(loaded.images)
        self.evidence.references.update(loaded.references)
        if modality == 'asr':
            self.evidence.verified_transcripts.add(span.evidence_id)
        return span.evidence_id

    def _bounds(self):
        return tuple((Fraction(value) + self.mapping.source_origin_ms) / 1000 for value in self.window)

    def _input(self):
        start, end = self._bounds()
        # Input -ss is relative to the container start. Using absolute PTS here
        # silently double-counts nonzero origins in supported older FFmpeg builds.
        origin = self.source_info.get('format', {}).get('start_time')
        if origin in (None, 'N/A'):
            raise ContractError(ErrorCode.TIMELINE_MISMATCH, 'source has no proved seek origin')
        seek = max(Fraction(0), start - Fraction(origin))
        return [self.settings.ffmpeg, '-hide_banner', '-loglevel', 'info', '-nostdin',
            '-threads', '1', '-filter_threads', '1', '-protocol_whitelist', 'file,pipe',
            '-copyts', '-ss', f'{float(seek):.9f}', '-t', f'{float(end-start):.9f}', '-i', str(self.path)]

    def _frames(self, directory):
        start, end = self._bounds()
        packet_result = self._run([self.settings.ffprobe, '-v', 'error', '-protocol_whitelist', 'file,pipe',
            '-select_streams', 'v:0', '-read_intervals', f'{float(start):.9f}%{float(end):.9f}',
            '-show_packets', '-show_entries', 'packet=pts,duration', '-of', 'json', str(self.path)])
        packets = {int(item['pts']): int(item['duration']) for item in json.loads(packet_result.stdout)['packets']
                   if 'pts' in item and 'duration' in item}
        step = (self.window[1] - self.window[0]) / 1000 / MAX_FRAMES
        filters = (f'trim=start={float(start):.9f}:end={float(end):.9f},'
            f'select=isnan(prev_selected_t)+gte(t-prev_selected_t\\,{step:.9f}),'
            "scale=w='min(640,iw)':h='min(640,ih)':force_original_aspect_ratio=decrease,showinfo")
        result = self._run(self._input() + ['-to', f'{float(end):.9f}', '-map', '0:v:0', '-an',
            '-vf', filters, '-vsync', '0', '-frames:v', str(MAX_FRAMES), '-q:v', '3', '-y',
            str(directory / 'frame-%04d.jpg')])
        observed = re.findall(r'\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:', result.stderr.decode('utf-8', 'replace'))
        files = sorted(directory.glob('frame-*.jpg'))
        if not files:
            self.gaps.append('query_refinement_no_frames')
            return
        if len(files) > MAX_FRAMES or len(observed) < len(files):
            raise ContractError(ErrorCode.TIMELINE_MISMATCH, 'refinement decoded PTS count mismatch')
        by_pts = {row.original_pts: row for row in self.mapping.rows if not row.is_boundary}
        frames = []
        for index, path in enumerate(files):
            self.cancellation.guard_new_work()
            number, pts = (int(item) for item in observed[index])
            mapped = by_pts.get(pts)
            if number != index or mapped is None or packets.get(pts, 0) <= 0:
                raise ContractError(ErrorCode.TIMELINE_MISMATCH, 'refinement frame has no proved source PTS duration')
            exact = pts * Fraction(mapped.source_timebase) * 1000 - self.mapping.source_origin_ms
            first = math.ceil(exact)
            last = min(first + 100, math.floor(exact + packets[pts] * Fraction(mapped.source_timebase) * 1000),
                       self.window[1], self.revision.duration_ms)
            if not self.window[0] <= first < last or Fraction(mapped.global_ms) != exact:
                raise ContractError(ErrorCode.TIMELINE_MISMATCH, 'refinement frame escaped source mapping')
            frames.append((first, last, pts, path.read_bytes()))
        audit = self._put(canonical_json(dict(window=self.window, source_origin_ms=str(self.mapping.source_origin_ms),
            mapping_version=self.mapping.timestamp_mapping_version,
            frames=[dict(start_ms=a, end_ms=b, pts=p, duration_pts=packets[p]) for a, b, p, _ in frames])).encode(),
            ArtifactKind.RUNTIME_OBSERVATION, 'application/json', (self.scope.revision_id,), 'decoded-pts')
        for offset in range(0, len(frames), 8):
            batch = frames[offset:offset + 8]
            value = structured(self.models, dict(task='refine_frames',
                frames=[dict(timestamp_ms=a, end_ms=b) for a, b, _, _ in batch]),
                'Describe only what is visible in each original source frame. Do not infer unseen movement or causes. '
                'Schema: {"frames":[{"timestamp_ms":integer,"caption":string,"actions":[string],"objects":[string]}]}. '
                'Return exactly one entry per supplied timestamp.',
                images=tuple((str(a), 'data:image/jpeg;base64,' + base64.b64encode(data).decode('ascii'))
                             for a, _, _, data in batch))
            captions = validate_captions(canonical_json(value), [a for a, _, _, _ in batch])
            response = self._put(canonical_json(value).encode(), ArtifactKind.RUNTIME_OBSERVATION,
                'application/json', (audit.artifact_id,), ('captions', offset))
            for (a, b, pts, data), caption in zip(batch, captions):
                frame = self._put(data, ArtifactKind.FRAME, 'image/jpeg', (audit.artifact_id,), ('frame', pts))
                self._register(caption['caption'], a, b, 'vlm', (frame.artifact_id, response.artifact_id), thumbnail=frame)
        self.gaps.append('bounded_query_frame_sampling')

    def _temporal_frames(self, directory):
        start, end = self._bounds()
        packet_result = self._run([self.settings.ffprobe, '-v', 'error', '-protocol_whitelist', 'file,pipe',
            '-select_streams', 'v:0', '-read_intervals', f'{float(start):.9f}%{float(end):.9f}',
            '-show_packets', '-show_entries', 'packet=pts,duration', '-of', 'json', str(self.path)])
        packets = {}
        for item in json.loads(packet_result.stdout)['packets']:
            if 'pts' in item:
                if 'duration' not in item or int(item['duration']) <= 0:
                    raise ContractError(ErrorCode.TIMELINE_MISMATCH, 'temporal frame has no source duration')
                packets[int(item['pts'])] = int(item['duration'])
        filters = (f'trim=start={float(start):.9f}:end={float(end):.9f},'
            "scale=w='min(640,iw)':h='min(640,ih)':force_original_aspect_ratio=decrease,"
            'format=rgb24,showinfo')
        result = self._run(self._input() + ['-nostats', '-to', f'{float(end):.9f}', '-map', '0:v:0', '-an',
            '-vf', filters, '-vsync', '0', '-frames:v', str(MAX_TEMPORAL_DECODED_FRAMES),
            '-c:v', 'png', '-y', str(directory / 'frame-%04d.png')])
        observed = re.findall(r'\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:',
                              result.stderr.decode('utf-8', 'replace'))
        files = sorted(directory.glob('frame-*.png'))
        if not files:
            self.gaps.append('query_refinement_no_frames')
            return
        if len(files) > MAX_TEMPORAL_DECODED_FRAMES or len(observed) < len(files):
            raise ContractError(ErrorCode.TIMELINE_MISMATCH, 'temporal decoded PTS count mismatch',
                                details={'images': len(files), 'pts_rows': len(observed)})
        by_pts = {row.original_pts: row for row in self.mapping.rows if not row.is_boundary}
        frames = []
        previous_start = None
        for index, path in enumerate(files):
            self.cancellation.guard_new_work()
            number, pts = (int(item) for item in observed[index])
            mapped = by_pts.get(pts)
            if number != index or mapped is None or packets.get(pts, 0) <= 0:
                raise ContractError(ErrorCode.TIMELINE_MISMATCH, 'temporal frame has no proved source PTS duration')
            exact = pts * Fraction(mapped.source_timebase) * 1000 - self.mapping.source_origin_ms
            first = math.ceil(exact)
            last_exact = exact + packets[pts] * Fraction(mapped.source_timebase) * 1000
            last = min(math.floor(last_exact), self.window[1], self.revision.duration_ms)
            if (not self.window[0] <= first < last or Fraction(mapped.global_ms) != exact or
                    (previous_start is not None and first <= previous_start)):
                raise ContractError(ErrorCode.TIMELINE_MISMATCH, 'temporal frame escaped source mapping')
            data = path.read_bytes()
            if len(data) > 8 * 1024 * 1024:
                raise ContractError(ErrorCode.OBSERVATION_INVALID, 'temporal frame exceeds image limit')
            frames.append(dict(start_ms=first, end_ms=last, pts=pts, duration_pts=packets[pts],
                               digest='sha256:' + hashlib.sha256(data).hexdigest(), data=data,
                               exact_start=exact, exact_end=last_exact))
            previous_start = first

        representatives = {}
        unique = []
        for index, frame in enumerate(frames):
            if frame['digest'] not in representatives:
                representatives[frame['digest']] = index
                unique.append(index)
        selected = self._temporal_representatives(frames, unique)
        selected_set = set(selected)
        expected = tuple(sorted((row.original_pts for row in by_pts.values()
            if self.window[0] <= row.global_ms < self.window[1]),
            key=lambda pts: by_pts[pts].global_ms))
        decoded = tuple(frame['pts'] for frame in frames)
        if len(expected) > MAX_TEMPORAL_DECODED_FRAMES:
            self.gaps.append('query_temporal_decode_limited')
        if len(unique) > len(selected):
            self.gaps.append('query_temporal_image_budget_limited')
        continuous = (frames[0]['exact_start'] <= self.window[0] and
            frames[-1]['exact_end'] >= self.window[1] and
            all(left['exact_end'] >= right['exact_start'] for left, right in zip(frames, frames[1:])))
        complete = (not self._temporal_window_clipped and self.window[0] == 0 and
                    decoded == expected and continuous and len(unique) == len(selected) and
                    len(files) <= MAX_TEMPORAL_DECODED_FRAMES)
        if not continuous:
            self.gaps.append('query_temporal_timing_gap')
        if decoded != expected and 'query_temporal_decode_limited' not in self.gaps:
            self.gaps.append('query_temporal_decode_limited')
        if not complete and not any(gap.startswith('query_temporal_') for gap in self.gaps):
            self.gaps.append('query_temporal_coverage_limited')

        observations = []
        for offset in range(0, len(selected), MAX_FRAMES):
            self.cancellation.guard_new_work()
            batch = [frames[index] for index in selected[offset:offset + MAX_FRAMES]]
            value = structured(self.models, dict(task='refine_frames',
                frames=[dict(timestamp_ms=frame['start_ms'], end_ms=frame['end_ms']) for frame in batch]),
                'Describe only what is visible in each supplied source frame. Do not infer unseen movement, '
                'causes, absence between frames, or the first occurrence of an event. '
                'Schema: {"frames":[{"timestamp_ms":integer,"caption":string,"actions":[string],"objects":[string]}]}. '
                'Return exactly one entry per supplied timestamp.',
                images=tuple((str(frame['start_ms']), 'data:image/png;base64,' +
                    base64.b64encode(frame['data']).decode('ascii')) for frame in batch))
            self.cancellation.guard_new_work()
            try:
                captions = validate_captions(canonical_json(value), [frame['start_ms'] for frame in batch])
            except ValueError as exc:
                if len(batch) == 1:
                    raise ContractError(ErrorCode.OBSERVATION_INVALID, 'source frame caption is invalid') from exc
                batch_attempt = value
                singles = []
                captions = []
                for frame in batch:
                    self.cancellation.guard_new_work()
                    single = structured(self.models, dict(task='refine_frames',
                        frames=[dict(timestamp_ms=frame['start_ms'], end_ms=frame['end_ms'])]),
                        'Describe only this supplied source frame. Do not infer unseen movement or event onset. '
                        'Schema: {"frames":[{"timestamp_ms":integer,"caption":string,'
                        '"actions":[string],"objects":[string]}]}. Return exactly one entry with the supplied timestamp.',
                        images=((str(frame['start_ms']), 'data:image/png;base64,' +
                            base64.b64encode(frame['data']).decode('ascii')),))
                    try:
                        captions.extend(validate_captions(canonical_json(single), [frame['start_ms']]))
                    except ValueError as error:
                        raise ContractError(ErrorCode.OBSERVATION_INVALID,
                                            'source frame caption is invalid') from error
                    singles.append(single)
                value = dict(batch_attempt=batch_attempt, single_frame_responses=singles)
            observations.append((batch, value, captions))

        audit_frames = []
        for frame in frames:
            representative = frames[representatives[frame['digest']]]
            audit_frames.append(dict(start_ms=frame['start_ms'], end_ms=frame['end_ms'], pts=frame['pts'],
                duration_pts=frame['duration_pts'], digest=frame['digest'],
                selected=frame['pts'] == representative['pts'] and
                    representatives[frame['digest']] in selected_set,
                representative_pts=(representative['pts'] if representatives[frame['digest']] in selected_set
                                    else None)))
        audit = self._put(canonical_json(dict(task='temporal_frame_scan', window=self.window,
            source_checksum=self.scope.source_checksum, source_origin_ms=str(self.mapping.source_origin_ms),
            mapping_version=self.mapping.timestamp_mapping_version, coverage='decoded_frame_observations',
            decoded_count=len(frames), expected_count=len(expected), distinct_count=len(unique),
            representative_count=len(selected), complete=complete, frames=audit_frames)).encode(),
            ArtifactKind.RUNTIME_OBSERVATION, 'application/json', (self.scope.revision_id,), 'temporal-pts')
        ids = []
        for offset, (batch, value, captions) in enumerate(observations):
            response = self._put(canonical_json(value).encode(), ArtifactKind.RUNTIME_OBSERVATION,
                'application/json', (audit.artifact_id,), ('temporal-captions', offset))
            for frame, caption in zip(batch, captions):
                image = self._put(frame['data'], ArtifactKind.FRAME, 'image/png',
                                  (audit.artifact_id,), ('temporal-frame', frame['pts']))
                ids.append(self._register(caption['caption'], frame['start_ms'], frame['end_ms'], 'vlm',
                                          (image.artifact_id, response.artifact_id), thumbnail=image))
        self.cancellation.guard_new_work()
        self.temporal_ids = tuple(ids)
        self._temporal_decoded_ms = tuple(frame['start_ms'] for frame in frames)
        self._temporal_selected_ms = tuple(frames[index]['start_ms'] for index in selected)
        self.temporal_complete = complete

    def _temporal_representatives(self, frames, unique):
        if len(unique) <= MAX_TEMPORAL_IMAGES:
            return unique
        grid_count = 16
        first_ms, last_ms = frames[0]['start_ms'], frames[-1]['start_ms']
        first_by_digest = {frames[index]['digest']: index for index in unique}
        grid = set()
        for slot in range(grid_count):
            target_ms = first_ms + (last_ms - first_ms) * slot / (grid_count - 1)
            nearest = min(range(len(frames)), key=lambda index: abs(frames[index]['start_ms'] - target_ms))
            grid.add(first_by_digest[frames[nearest]['digest']])
        scores = []
        previous = None
        for index, frame in enumerate(frames):
            self.cancellation.guard_new_work()
            with Image.open(io.BytesIO(frame['data'])) as image:
                current = image.convert('RGB')
            if previous is not None and index in unique:
                difference = (float('inf') if previous.size != current.size else
                    sum(ImageStat.Stat(ImageChops.difference(previous, current)).sum))
                scores.append((difference, index))
            previous = current
        chosen = set(grid)
        for _, index in sorted(scores, key=lambda item: (-item[0], item[1])):
            if len(chosen) >= MAX_TEMPORAL_IMAGES:
                break
            chosen.add(index)
            previous = next(candidate for candidate in reversed(unique) if candidate < index)
            if len(chosen) < MAX_TEMPORAL_IMAGES:
                chosen.add(previous)
        if len(chosen) < MAX_TEMPORAL_IMAGES:
            chosen.update(index for index in unique if index not in chosen)
        return sorted(chosen)[:MAX_TEMPORAL_IMAGES]

    def _audio(self, directory):
        if not self.settings.asr_model or not callable(getattr(self.models, 'transcribe', None)):
            self.gaps.append('source_audio_verification_missing')
            return
        start, end = self._bounds()
        path = directory / 'source.wav'
        filters = (f'aresample=16000,atrim=start={float(start):.9f}:end={float(end):.9f},'
                   'ashowinfo,asetpts=PTS-STARTPTS')
        result = self._run(self._input() + ['-map', '0:a:0?', '-vn', '-af', filters, '-ac', '1',
            '-ar', '16000', '-t', f'{float(end-start):.9f}', '-c:a', 'pcm_s16le', '-y', str(path)])
        samples = [(int(pts), int(count)) for pts, count in re.findall(
            r'\bpts:(-?\d+)\s+pts_time:.*?\bnb_samples:(\d+)', result.stderr.decode('utf-8', 'replace'))]
        if not samples or not path.is_file():
            self.gaps.append('source_audio_verification_missing')
            return
        cursor = samples[0][0]
        for pts, count in samples:
            if pts != cursor or count <= 0:
                raise ContractError(ErrorCode.TIMELINE_MISMATCH, 'source audio has timestamp gaps')
            cursor += count
        origin = Fraction(samples[0][0] * 1000, 16000) - self.mapping.source_origin_ms
        duration = math.floor(Fraction((cursor - samples[0][0]) * 1000, 16000))
        if origin < self.window[0] or origin + duration > self.window[1] or duration <= 0:
            raise ContractError(ErrorCode.TIMELINE_MISMATCH, 'source audio escaped requested timeline')
        data = path.read_bytes()
        if len(data) > 1024 * 1024:
            raise ContractError(ErrorCode.OBSERVATION_INVALID, 'query audio exceeds bounded window')
        timing = self._put(canonical_json(dict(window=self.window, sample_rate=16000, samples=samples,
            source_origin_ms=str(self.mapping.source_origin_ms), mapping_version=self.mapping.timestamp_mapping_version)).encode(),
            ArtifactKind.RUNTIME_OBSERVATION, 'application/json', (self.scope.revision_id,), 'audio-pts')
        audio = self._put(data, ArtifactKind.AUDIO, 'audio/wav', (timing.artifact_id,), 'source-audio')
        self.cancellation.guard_new_work()
        raw = self.models.transcribe(path)
        self.cancellation.guard_new_work()
        segments = transcript_segments(raw, duration)
        audit = self._put(canonical_json(raw).encode(), ArtifactKind.RUNTIME_OBSERVATION, 'application/json',
                          (audio.artifact_id,), 'asr')
        if len(segments) > MAX_FRAMES:
            self.gaps.append('query_transcript_segments_truncated')
        for a, b, text, _ in segments[:MAX_FRAMES]:
            self._register(text, math.ceil(origin + a), math.floor(origin + b), 'asr', (audit.artifact_id,))
        if not segments:
            self.gaps.append('source_audio_speech_missing')
