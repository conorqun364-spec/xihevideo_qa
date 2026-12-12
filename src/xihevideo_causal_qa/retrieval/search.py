"""Independent, calibrated query and seed searches over frozen published generations."""
from __future__ import annotations

from dataclasses import dataclass

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.retrieval.candidate_policy import expand_probe_if_needed, select_dynamic_candidates
from xihevideo_causal_qa.retrieval.contracts import ProviderRetrievalHit
from xihevideo_causal_qa.retrieval.encoders import validate_vector
from xihevideo_causal_qa.retrieval.indexer import row_metadata, schema_for
from xihevideo_causal_qa.retrieval.score_calibration import calibrate_score, default_calibration


@dataclass(frozen=True, slots=True)
class BranchTrace:
    branch_id: str
    status: str
    policy_id: str
    calibration_id: str
    probe_limits: tuple[int, ...] = ()
    best_score: float | None = None
    dynamic_threshold: float | None = None
    qualified_range_incomplete: bool = False
    qualified_but_not_scheduled: tuple[str, ...] = ()
    gap_reasons: tuple[str, ...] = ()
    encoding_source: str = ''


class ScopedEmbeddingPort:
    def __init__(self, runtime, snapshot, generations, calibrations):
        self.runtime = runtime
        self.snapshot = snapshot
        self.generations = generations
        self.calibrations = dict(calibrations or {})

    def _calibration(self, contract):
        value = self.calibrations.get(contract.similarity_contract_id)
        return value if value is not None else default_calibration(contract)

    def _ready(self, generation):
        revision = self.runtime.repository.get_published_revision(self.snapshot.base_index_revision)
        if revision.scope != self.snapshot.scope or set(revision.index_generations) != set(self.snapshot.index_generations):
            raise ValueError('query snapshot generation mismatch')
        current = self.runtime.repository.get_generation(generation.generation_id)
        if current != generation or current.status != 'ready':
            raise ValueError('generation_not_ready')
        # Fresh readback is required even for a service created before an outage/invalidation.
        self.runtime._validate(current)

    def embed_original_query(self, generation):
        return self.runtime.encoders.encode(self.snapshot.original_user_query_text,
            generation.contract, role='query')

    def resolve_seed_embedding(self, seed, generation):
        if not generation.contract.matches(seed) or seed.index_generation != generation.generation_id:
            raise ValueError('seed_branch_incompatible')
        records = self.runtime.repository.get_ready_records(generation.scope, generation.generation_id)
        compatible = []
        for record in records:
            evidence, payload = self.runtime.indexer.validate_evidence(generation.scope, record.evidence_id)
            if evidence.global_start_ms <= seed.span.start_ms and evidence.global_end_ms >= seed.span.end_ms:
                compatible.append((evidence.global_end_ms - evidence.global_start_ms, record.vector_primary_key))
        if compatible:
            key = min(compatible)[1]
            rows = [row for row in self.runtime.store.query_rows(schema_for(generation, self.runtime.store)) if row['milvus_primary_key'] == key]
            if len(rows) != 1:
                raise ValueError('seed projection missing')
            return validate_vector(rows[0]['vector'], generation.contract), f'reused:{key}'
        return self.runtime.encoders.encode(seed, generation.contract, role='seed'), 'seed_encoder'

    def search_branch(self, generation, policy, *, seed=None):
        branch_id = f'query:original:{generation.contract.channel}' if seed is None else f'seed:{seed.retrieval_seed_id}:{generation.contract.channel}'
        limits = []
        calibration_id = generation.contract.similarity_contract_id
        encoding_source = ''
        try:
            self._ready(generation)
            calibration = self._calibration(generation.contract)
            if seed is None:
                vector = self.embed_original_query(generation)
                encoding_source = 'original_user_query_text'
            else:
                vector, encoding_source = self.resolve_seed_embedding(seed, generation)
            schema = schema_for(generation, self.runtime.store)
            records = self.runtime.repository.get_ready_records(generation.scope, generation.generation_id)
            entries = {e.primary_key: e for e in self.runtime.repository.entries(generation.generation_id)}
            by_key = {r.vector_primary_key: r for r in records}
            limit = policy.probe_initial
            while True:
                limits.append(limit)
                remote = self.runtime.store.search_vectors(schema, vector, generation.scope,
                    base_index_revision=generation.base_index_revision, allowed_keys=tuple(by_key),
                    span=self.snapshot.search_span, limit=limit)
                calibrated = [(hit, calibrate_score(hit.raw_score, calibration,
                    metric=generation.contract.metric, similarity_contract_id=generation.contract.similarity_contract_id)) for hit in remote]
                calibrated.sort(key=lambda item: (-item[1], item[0].primary_key))
                hits = []
                for rank, (hit, score) in enumerate(calibrated, 1):
                    record = by_key[hit.primary_key]
                    evidence, _ = self.runtime.indexer.validate_evidence(generation.scope, record.evidence_id)
                    if hit.metadata != row_metadata(record, evidence, schema, entries[hit.primary_key].vector_checksum):
                        raise ValueError('retrieved evidence lineage mismatch')
                    c = generation.contract
                    hits.append(ProviderRetrievalHit(
                        candidate_id='candidate-' + sha256_digest((generation.scope, evidence.global_span)).split(':')[1][:24],
                        scope=generation.scope, span=evidence.global_span, channel=c.channel,
                        model_id=c.model_id, model_version=c.model_version, dimension=c.dimension,
                        normalization=c.normalization, metric=c.metric, similarity_contract_id=c.similarity_contract_id,
                        index_generation=generation.generation_id, base_index_revision=generation.base_index_revision,
                        raw_score=hit.raw_score, calibrated_score=score, rank=rank,
                        provenance=(f'evidence:{evidence.evidence_id}', f'root_family:{evidence.root_evidence_family_id}',
                            f'calibration:{sha256_digest(calibration)}', f'query_digest:{self.snapshot.original_user_query_digest}',
                            getattr(self.runtime.store, 'search_provenance', 'milvus:scoped_ann')),
                    ).assign_branch(branch_id))
                decision = expand_probe_if_needed(hits, policy, current_limit=limit)
                if not decision.expand:
                    break
                limit = decision.limit
            selection = select_dynamic_candidates(hits, policy)
            trace = BranchTrace(branch_id, 'succeeded', policy.policy_id, sha256_digest(calibration), tuple(limits),
                selection.best_score, selection.dynamic_threshold, decision.reason == 'qualified_range_incomplete',
                tuple(h.candidate_id for h in selection.qualified_but_not_scheduled), (), encoding_source)
            return selection.eligible, trace
        except Exception as exc:
            return (), BranchTrace(branch_id, 'failed', policy.policy_id, calibration_id, tuple(limits),
                gap_reasons=(f'{branch_id}:{type(exc).__name__}:{exc}',), encoding_source=encoding_source)
