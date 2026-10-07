from __future__ import annotations

from dataclasses import dataclass

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.retrieval.encoders import EncoderContract
from xihevideo_causal_qa.services.revision_contracts import ScopeContext


FILTER_FIELDS = (
    'tenant_id', 'organization_id', 'video_id', 'original_video_revision_id',
    'timeline_version', 'channel', 'model_id', 'model_version',
    'similarity_contract_id', 'index_generation', 'status', 'source_checksum',
    'base_index_revision', 'normalization', 'metric', 'dimension',
)


@dataclass(frozen=True, slots=True)
class MilvusSchema:
    database: str
    collection: str
    partition: str
    generation_id: str
    contract: EncoderContract
    schema_version: str = '3d-1.0'
    vector_field: str = 'vector'

    def __post_init__(self):
        if not all(isinstance(v, str) and v.strip() for v in (
            self.database, self.collection, self.partition, self.generation_id, self.schema_version, self.vector_field
        )):
            raise ValueError('Milvus schema identifiers must be nonempty')
        if self.vector_field in FILTER_FIELDS or self.vector_field == 'milvus_primary_key':
            raise ValueError('vector field collides with metadata')

    @property
    def filter_fields_digest(self):
        return sha256_digest(FILTER_FIELDS)

    def fields(self):
        return (
            {'field_name': 'milvus_primary_key', 'datatype': 'VARCHAR', 'is_primary': True, 'max_length': 160},
            {'field_name': self.vector_field, 'datatype': 'FLOAT_VECTOR', 'dim': self.contract.dimension},
            *({'field_name': name, 'datatype': 'VARCHAR', 'max_length': 300} for name in FILTER_FIELDS if name != 'dimension'),
            {'field_name': 'dimension', 'datatype': 'INT64'},
            {'field_name': 'evidence_id', 'datatype': 'VARCHAR', 'max_length': 200},
            {'field_name': 'root_evidence_family_id', 'datatype': 'VARCHAR', 'max_length': 200},
            {'field_name': 'global_start_ms', 'datatype': 'INT64'},
            {'field_name': 'global_end_ms', 'datatype': 'INT64'},
            {'field_name': 'vector_checksum', 'datatype': 'VARCHAR', 'max_length': 100},
            {'field_name': 'evidence_digest', 'datatype': 'VARCHAR', 'max_length': 100},
        )

    def filter_values(self, scope: ScopeContext, base_index_revision: str):
        values = {
            'tenant_id': scope.tenant_id, 'organization_id': scope.organization_id,
            'video_id': scope.video_id, 'original_video_revision_id': scope.revision_id,
            'timeline_version': scope.timeline_version, 'channel': self.contract.channel,
            'model_id': self.contract.model_id, 'model_version': self.contract.model_version,
            'similarity_contract_id': self.contract.similarity_contract_id,
            'index_generation': self.generation_id, 'status': 'ready',
            'source_checksum': scope.source_checksum, 'base_index_revision': base_index_revision,
            'normalization': self.contract.normalization, 'metric': self.contract.metric,
            'dimension': self.contract.dimension,
        }
        return values

    def expression(self, scope: ScopeContext, base_index_revision: str):
        return ' and '.join(f'{key} == {json_string(value)}' for key, value in self.filter_values(scope, base_index_revision).items())


def json_string(value):
    import json
    return json.dumps(value, ensure_ascii=True, separators=(',', ':'))


def build_milvus_schema(*, scope: ScopeContext, contract: EncoderContract, generation_id: str, database='default'):
    return MilvusSchema(
        database=database, collection='xihevideo_' + contract.digest().split(':')[1][:24],
        partition='g_' + sha256_digest((scope, generation_id)).split(':')[1][:32], generation_id=generation_id, contract=contract,
    )
