"""Bind real text embeddings to the existing scoped Milvus index runtime."""
from __future__ import annotations

import hashlib
from collections.abc import Mapping

from xihevideo_causal_qa.contracts import create_phase0_authority_root, sha256_digest
from xihevideo_causal_qa.retrieval.composition import VectorIndexRuntime
from xihevideo_causal_qa.retrieval.encoders import EncoderContract, EncoderRegistry, validate_vector
from xihevideo_causal_qa.retrieval.milvus_store import MilvusStore
from xihevideo_causal_qa.storage.index_repository import IndexRepository
from xihevideo_causal_qa.storage.media_repository import MediaRepository


class TextEmbeddingProvider:
    def __init__(self, models):
        self.models = models

    def encode(self, value, *, role, contract):
        if isinstance(value, bytes):
            try:
                value = value.decode('utf-8')
            except UnicodeDecodeError as exc:
                raise ValueError('text encoder requires UTF-8 evidence') from exc
        if not isinstance(value, str) or not value.strip():
            raise ValueError('text encoder requires nonempty text')
        vectors = self.models.embed([value])
        if len(vectors) != 1 or not vectors[0]:
            raise ValueError('encoder returned no matching vector')
        return vectors[0]


def discover_text_contract(models, settings) -> EncoderContract:
    vectors = models.embed(['video evidence'])
    if len(vectors) != 1 or not vectors[0]:
        raise ValueError('embedding service returned no vector')
    dimension = len(vectors[0])
    identity = sha256_digest((settings.embedding_model, dimension, 'semantic-text-v1'))
    contract = EncoderContract(
        channel='semantic_text', model_id=settings.embedding_model,
        model_version='1', dimension=dimension, normalization='l2', metric='cosine',
        similarity_contract_id='text-' + identity.split(':')[1][:24],
        input_modalities=('vlm', 'asr', 'ocr'), allow_seed_encoding=False,
    )
    validate_vector(vectors[0], contract, normalize=True)
    return contract


def build_index_runtime(connection, objects, models, settings, root=None, contract=None):
    """A query must supply its persisted contract rather than rediscovering it."""
    from xihevideo_causal_qa.storage.filesystem_store import FileSystemArtifactStore

    if isinstance(contract, Mapping):
        contract = EncoderContract(**dict(contract))
    if contract is None:
        contract = discover_text_contract(models, settings)
    if contract.model_id != settings.embedding_model:
        raise ValueError('configured embedding model differs from the published index')
    encoders = EncoderRegistry(max_attempts=2)
    encoders.register(contract, TextEmbeddingProvider(models))
    media = MediaRepository(connection, storage_checksum_reader=lambda key:
        'sha256:' + hashlib.sha256(objects.read(key)).hexdigest())
    artifacts = FileSystemArtifactStore(objects, media)
    root = root or create_phase0_authority_root(
        root_id='xihevideo-application', provenance=('application:root:v1',))
    store = MilvusStore(
        uri=settings.milvus_uri, token=getattr(settings, 'milvus_token', None),
        database=getattr(settings, 'milvus_database', 'default'),
        timeout=min(max(float(settings.timeout), 10.0), 90.0),
    )
    try:
        runtime = VectorIndexRuntime(IndexRepository(connection), store, encoders, objects,
                                     artifacts.get_reference, root)
    except Exception:
        close = getattr(store.client, 'close', None)
        if callable(close):
            close()
        raise
    return runtime, contract
