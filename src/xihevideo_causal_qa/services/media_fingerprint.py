from __future__ import annotations

import hashlib
import math
import re

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.media.ffprobe_timestamps import MediaProbe
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


_SOURCE_CHECKSUM_PATTERN = re.compile(r"sha256:[0-9a-f]{64}")


def compute_source_checksum(path: str, chunk_size: int = 1 << 20) -> str:
    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size <= 0
    ):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "chunk_size must be a positive integer",
            details={"field": "chunk_size"},
        )

    digest = hashlib.sha256()
    with open(path, "rb") as source:
        while True:
            chunk = source.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def compute_media_fingerprint(probe: MediaProbe, source_checksum: str) -> str:
    if not isinstance(probe, MediaProbe):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "media fingerprint requires a typed MediaProbe",
            details={"field": "probe"},
        )
    if (
        not isinstance(source_checksum, str)
        or _SOURCE_CHECKSUM_PATTERN.fullmatch(source_checksum) is None
    ):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "source_checksum must be a canonical SHA-256 digest",
            details={"field": "source_checksum"},
        )
    if not math.isfinite(probe.duration_seconds) or probe.duration_seconds <= 0:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "probe duration must be positive and finite",
            details={"field": "probe.duration_seconds"},
        )

    return sha256_digest(
        {
            "source_checksum": source_checksum,
            "duration_seconds": probe.duration_seconds,
            "ffprobe_version": probe.ffprobe_version,
            "streams": tuple(
                {
                    "index": stream.index,
                    "codec_type": stream.codec_type,
                    "codec_name": stream.codec_name,
                    "time_base": stream.time_base,
                    "start_pts": stream.start_pts,
                    "frame_count": stream.frame_count,
                    "packet_count": stream.packet_count,
                    "width": stream.width,
                    "height": stream.height,
                    "sample_rate": stream.sample_rate,
                    "disposition": stream.disposition,
                }
                for stream in probe.streams
            ),
        }
    )


__all__ = ["compute_media_fingerprint", "compute_source_checksum"]
