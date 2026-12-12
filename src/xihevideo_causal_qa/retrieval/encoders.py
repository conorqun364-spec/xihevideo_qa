"""Explicit multimodal provider contracts; vectors are transient until Milvus writes."""
from __future__ import annotations

import math
import struct
from numbers import Real
from dataclasses import dataclass
from typing import Protocol, Sequence

from xihevideo_causal_qa.contracts import sha256_digest


@dataclass(frozen=True, slots=True)
class EncoderContract:
    channel: str
    model_id: str
    model_version: str
    dimension: int
    normalization: str
    metric: str
    similarity_contract_id: str
    input_modalities: tuple[str, ...]
    allow_seed_encoding: bool = False

    def __post_init__(self):
        if any(not isinstance(v, str) or not v.strip() for v in (
            self.channel, self.model_id, self.model_version, self.similarity_contract_id
        )):
            raise ValueError('encoder identifiers must be nonempty')
        if isinstance(self.dimension, bool) or not isinstance(self.dimension, int) or self.dimension < 1:
            raise ValueError('invalid encoder dimension')
        if self.normalization not in ('l2', 'none') or self.metric not in ('cosine', 'inner_product', 'l2'):
            raise ValueError('unsupported normalization or metric')
        modalities = tuple(self.input_modalities)
        if not modalities or any(m not in ('frame', 'audio', 'asr', 'ocr', 'action', 'object', 'track', 'sound', 'vlm', 'text') for m in modalities):
            raise ValueError('unsupported evidence modalities')
        object.__setattr__(self, 'input_modalities', modalities)

    def digest(self):
        return sha256_digest(self)

    def matches(self, value):
        return all(getattr(self, k) == getattr(value, k) for k in (
            'channel', 'model_id', 'model_version', 'dimension', 'normalization',
            'metric', 'similarity_contract_id'))


def validate_vector(values: Sequence[float], contract: EncoderContract, *, normalize=False) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or len(values) != contract.dimension:
        raise ValueError('vector dimension mismatch')
    if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in values):
        raise ValueError('non-finite or non-numeric vector')
    vector = tuple(float(v) for v in values)
    norm = math.sqrt(sum(v * v for v in vector))
    if not math.isfinite(norm):
        raise ValueError('vector norm overflow')
    if contract.normalization == 'l2':
        if norm == 0:
            raise ValueError('zero norm vector')
        if normalize:
            vector = tuple(v / norm for v in vector)
        elif not math.isclose(norm, 1.0, rel_tol=1e-5, abs_tol=1e-5):
            raise ValueError('vector normalization mismatch')
    # Milvus FLOAT_VECTOR is float32. Hash the actual persisted precision.
    try:
        result = tuple(struct.unpack('<f', struct.pack('<f', v))[0] for v in vector)
    except (OverflowError, struct.error) as exc:
        raise ValueError('vector float32 overflow') from exc
    if any(not math.isfinite(v) for v in result):
        raise ValueError('non-finite float32 vector')
    return result


def vector_checksum(values):
    import hashlib
    return 'sha256:' + hashlib.sha256(b''.join(struct.pack('<f', v) for v in values)).hexdigest()


class EncoderProvider(Protocol):
    def encode(self, value: object, *, role: str, contract: EncoderContract) -> Sequence[float]: ...


class EncoderRegistry:
    def __init__(self, *, max_attempts=2):
        if not isinstance(max_attempts, int) or isinstance(max_attempts, bool) or not 1 <= max_attempts <= 5:
            raise ValueError('encoder attempts must be bounded between 1 and 5')
        self.max_attempts = max_attempts
        self._providers = {}

    def register(self, contract: EncoderContract, provider: EncoderProvider):
        if not isinstance(contract, EncoderContract) or not callable(getattr(provider, 'encode', None)):
            raise ValueError('typed encoder contract and provider required')
        existing = self._providers.get(contract.digest())
        if existing is not None and existing is not provider:
            raise ValueError('encoder contract already registered')
        self._providers[contract.digest()] = provider

    def _provider(self, contract: EncoderContract, role: str):
        if role not in ('evidence', 'query', 'seed'):
            raise ValueError('unknown encoder role')
        if role == 'seed' and not contract.allow_seed_encoding:
            raise ValueError('seed_branch_incompatible')
        provider = self._providers.get(contract.digest())
        if provider is None:
            raise ConnectionError('encoder unavailable')
        return provider

    def encode(self, value, contract: EncoderContract, *, role: str):
        provider = self._provider(contract, role)
        for attempt in range(self.max_attempts):
            try:
                values = provider.encode(value, role=role, contract=contract)
                return validate_vector(values, contract, normalize=True)
            except (TimeoutError, ConnectionError):
                if attempt + 1 == self.max_attempts:
                    raise

    def encode_many(self, values: Sequence[object], contract: EncoderContract, *,
                    role: str) -> tuple[tuple[float, ...], ...]:
        """Return ordered validated vectors; batch support on providers is optional."""
        provider = self._provider(contract, role)
        values = tuple(values)
        if not values:
            return ()
        encode_many = getattr(provider, 'encode_many', None)
        if not callable(encode_many):
            return tuple(self.encode(value, contract, role=role) for value in values)
        for attempt in range(self.max_attempts):
            try:
                vectors = tuple(encode_many(values, role=role, contract=contract))
                if len(vectors) != len(values):
                    raise ValueError('encoder batch cardinality mismatch')
                return tuple(validate_vector(vector, contract, normalize=True) for vector in vectors)
            except (TimeoutError, ConnectionError):
                if attempt + 1 == self.max_attempts:
                    raise
