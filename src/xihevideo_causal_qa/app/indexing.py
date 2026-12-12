"""Bind real text embeddings to the configured scoped vector index runtime."""
from __future__ import annotations

import hashlib
from collections.abc import Mapping
from contextlib import nullcontext

from xihevideo_causal_qa.contracts import create_phase0_authority_root, sha256_digest
from xihevideo_causal_qa.retrieval.composition import VectorIndexRuntime
from xihevideo_causal_qa.retrieval.encoders import EncoderContract, EncoderRegistry, validate_vector
from xihevideo_causal_qa.retrieval.indexer import EvidenceIndexer
from xihevideo_causal_qa.retrieval.milvus_store import MilvusStore
from xihevideo_causal_qa.storage.index_repository import IndexRepository
from xihevideo_causal_qa.storage.media_repository import MediaRepository


def _embed_with_timing(models, texts):
    # Guarded query models own timing; raw ingestion models delegate it here.
    if getattr(models, 'owns_embedding_timing', False) is True:
        return models.embed(texts)
    try:
        from xihevideo_causal_qa.app.telemetry import CURRENT_TELEMETRY
    except ImportError:
        telemetry = None
    else:
        telemetry = CURRENT_TELEMETRY.get()
    with telemetry.measure('model.embedding') if telemetry is not None else nullcontext():
        return models.embed(texts)


class TextEmbeddingProvider:
    def __init__(self, models):
        self.models = models

    def encode(self, value, *, role, contract):
        return self.encode_many((value,), role=role, contract=contract)[0]

    @staticmethod
    def _text(value):
        if isinstance(value, bytes):
            try:
                value = value.decode('utf-8')
            except UnicodeDecodeError as exc:
                raise ValueError('text encoder requires UTF-8 evidence') from exc
        if not isinstance(value, str) or not value.strip():
            raise ValueError('text encoder requires nonempty text')
        return value

    def encode_many(self, values, *, role, contract):
        texts = [self._text(value) for value in values]
        if not texts:
            return []
        vectors = _embed_with_timing(self.models, texts)
        if len(vectors) != len(texts) or any(not vector for vector in vectors):
            raise ValueError('encoder returned no matching vector')
        return vectors


def discover_text_contract(models, settings) -> EncoderContract:
    vectors = _embed_with_timing(models, ['video evidence'])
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


def create_vector_store(settings):
    if getattr(settings, 'vector_backend', 'sqlite') == 'sqlite':
        from xihevideo_causal_qa.retrieval.sqlite_store import SQLiteVectorStore
        path = getattr(settings, 'vector_database_path', None) or settings.data_dir / 'vectors.sqlite3'
        metadata_path = getattr(settings, 'database_path', None) or settings.data_dir / 'application.sqlite3'
        if path.resolve() == metadata_path.resolve():
            raise ValueError('vector database must be separate from application metadata')
        return SQLiteVectorStore(path, timeout=min(max(float(settings.timeout), 10.0),90.0))
    return MilvusStore(uri=settings.milvus_uri, token=getattr(settings, 'milvus_token', None),
        database=getattr(settings, 'milvus_database', 'default'),
        timeout=min(max(float(settings.timeout), 10.0),90.0))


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
    store = create_vector_store(settings)
    try:
        runtime = VectorIndexRuntime(IndexRepository(connection), store, encoders, objects,
                                     artifacts.get_reference, root)
        runtime.indexer = EvidenceIndexer(runtime.repository, store, encoders, objects,
            artifacts.get_reference, batch_size=getattr(settings, 'embedding_batch_size', 32))
    except Exception:
        close = getattr(store.client, 'close', None)
        if callable(close):
            close()
        raise
    return runtime, contract
