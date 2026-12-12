from __future__ import annotations

import hashlib
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping


@dataclass(frozen=True, slots=True)
class ArtifactSpec:
    url: str
    size_bytes: int
    sha256: str
    filename: str


SLOW_R50_AVA_ARTIFACTS: dict[str, ArtifactSpec] = {
    "action_model": ArtifactSpec(
        url=(
            "https://dl.fbaipublicfiles.com/pytorchvideo/model_zoo/ava/"
            "SLOW_4x16_R50_DETECTION.pyth"
        ),
        size_bytes=254_776_575,
        sha256="30520afe4526463684daedfd3a92c9ddf4ed477d67cccd614abe3770d8c270a3",
        filename="slow_r50_ava_v2_2.pyth",
    ),
    "person_model": ArtifactSpec(
        url=(
            "https://download.pytorch.org/models/"
            "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
        ),
        size_bytes=14_069_355,
        sha256="a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2",
        filename="ssdlite320_person.pth",
    ),
    "label_map": ArtifactSpec(
        url="https://dl.fbaipublicfiles.com/pytorchvideo/data/class_names/ava_action_list.pbtxt",
        size_bytes=2_649,
        sha256="6759290ef3cb5b0339291f2e9dc8994ce74277123f75911fc30d53e30baa5e28",
        filename="ava_action_list.pbtxt",
    ),
}


DownloadFunction = Callable[[str, Path], None]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_paths(
    model_dir: str | Path,
    *,
    specs: Mapping[str, ArtifactSpec] = SLOW_R50_AVA_ARTIFACTS,
) -> dict[str, Path]:
    root = Path(model_dir).expanduser().resolve()
    return {name: root / spec.filename for name, spec in specs.items()}


def verify_artifact(path: Path, spec: ArtifactSpec) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == spec.size_bytes
        and sha256_file(path) == spec.sha256
    )


def verify_model_bundle(
    model_dir: str | Path,
    *,
    specs: Mapping[str, ArtifactSpec] = SLOW_R50_AVA_ARTIFACTS,
) -> dict[str, Path]:
    paths = artifact_paths(model_dir, specs=specs)
    invalid = [name for name, spec in specs.items() if not verify_artifact(paths[name], spec)]
    if invalid:
        raise RuntimeError(
            "Slow R50 AVA model bundle is missing or invalid: " + ", ".join(sorted(invalid))
        )
    return paths


def _download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "xihevideo/slow-r50-ava"})
    with urllib.request.urlopen(request, timeout=300) as response:
        with destination.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)


def ensure_artifact(
    destination: Path,
    spec: ArtifactSpec,
    *,
    force: bool = False,
    downloader: DownloadFunction = _download,
) -> Path:
    if not force and verify_artifact(destination, spec):
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.part")
    try:
        downloader(spec.url, temporary)
        if not verify_artifact(temporary, spec):
            size = temporary.stat().st_size if temporary.exists() else 0
            digest = sha256_file(temporary) if temporary.exists() else "missing"
            raise RuntimeError(
                f"artifact verification failed for {spec.filename}: size={size}, sha256={digest}"
            )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def ensure_model_bundle(
    model_dir: str | Path,
    *,
    force: bool = False,
    downloader: DownloadFunction = _download,
) -> dict[str, Path]:
    paths = artifact_paths(model_dir)
    return {
        name: ensure_artifact(paths[name], spec, force=force, downloader=downloader)
        for name, spec in SLOW_R50_AVA_ARTIFACTS.items()
    }

