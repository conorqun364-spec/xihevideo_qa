from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

from xihevideo_causal_qa.retrieval.indexer import schema_for
from xihevideo_causal_qa.services.index_manifest_contracts import (
    IndexManifest, IndexManifestStatus, IndexPublishStatus, MilvusGenerationSnapshot,
)


def build_index_manifest(generation, store, report):
    schema = schema_for(generation, store)
    c = generation.contract
    now = datetime.now(timezone.utc)
    return IndexManifest(
        manifest_id='manifest-' + generation.generation_id, scope=generation.scope,
        base_index_revision=generation.base_index_revision, channel=c.channel,
        index_generation=generation.generation_id, milvus_database=schema.database,
        collection_name=schema.collection, partition_names=(schema.partition,),
        schema_version=schema.schema_version, vector_field_name=schema.vector_field,
        filter_fields_digest=schema.filter_fields_digest, model_id=c.model_id,
        model_version=c.model_version, dimension=c.dimension, normalization=c.normalization,
        similarity_contract_id=c.similarity_contract_id, metric=c.metric, ann_index_type=getattr(store,'index_type','AUTOINDEX'),
        ann_params={}, expected_row_count=len(generation.evidence_ids), actual_row_count=report.row_count,
        content_digest=report.content_digest, status=IndexManifestStatus.VALIDATING,
        load_status='loaded' if report.healthy else 'unavailable', publish_status=IndexPublishStatus.STAGED,
        provenance=('phase3d:manifest', f'encoder_contract:{c.digest()}',
            getattr(store,'search_provenance','milvus:scoped_ann')), created_at=now, validated_at=now,
    )


def validation_snapshot(manifest, report):
    fields = ('scope', 'base_index_revision', 'milvus_database', 'collection_name', 'partition_names',
        'index_generation', 'schema_version', 'vector_field_name', 'filter_fields_digest', 'model_id',
        'model_version', 'dimension', 'normalization', 'similarity_contract_id', 'metric', 'ann_index_type', 'ann_params')
    return MilvusGenerationSnapshot(**{k: getattr(manifest, k) for k in fields},
        row_count=report.row_count, content_digest=report.content_digest, queryable=report.healthy,
        provenance=('phase3d:vector-readback',))


def validate_index_manifest(generation, stored, report, store, repository, authority):
    if stored.status not in (IndexManifestStatus.VALIDATING, IndexManifestStatus.READY) or stored.load_status != 'loaded':
        raise ValueError('manifest_not_ready')
    if stored.manifest_id != 'manifest-' + generation.generation_id:
        raise ValueError('manifest identity mismatch')
    expected = build_index_manifest(generation, store, report)
    for field in ('scope', 'base_index_revision', 'channel', 'index_generation', 'milvus_database',
        'collection_name', 'partition_names', 'schema_version', 'vector_field_name', 'filter_fields_digest',
        'model_id', 'model_version', 'dimension', 'normalization', 'similarity_contract_id', 'metric',
        'ann_index_type', 'ann_params', 'expected_row_count', 'actual_row_count', 'content_digest'):
        if getattr(stored, field) != getattr(expected, field):
            raise ValueError(f'manifest_{field}_mismatch')
    if not report.healthy:
        raise ValueError('generation reconciliation failed')
    validating = replace(stored, status=IndexManifestStatus.VALIDATING,
        publish_status=IndexPublishStatus.STAGED, published_at=None, validated_at=expected.validated_at)
    snapshot = validation_snapshot(validating, report)
    receipt = authority.validate_manifest_integrity(validating,
        repository.records(generation.generation_id), repository.entries(generation.generation_id), snapshot)
    if not receipt.ready:
        raise ValueError('manifest validation failed: ' + ','.join(receipt.issues))
    return validating, snapshot, receipt
