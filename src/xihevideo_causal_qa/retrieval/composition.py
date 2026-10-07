"""Public Phase 3D composition shared by rollout and the existing embedding facade."""
from __future__ import annotations

from dataclasses import replace

from xihevideo_causal_qa.contracts.authority_root import _is_trusted_phase0_root
from xihevideo_causal_qa.retrieval.generation import candidate_revision, issue_validated_authority
from xihevideo_causal_qa.retrieval.indexer import EvidenceIndexer, IndexBuild
from xihevideo_causal_qa.retrieval.manifest import build_index_manifest, validate_index_manifest
from xihevideo_causal_qa.retrieval.reconciliation import reconcile_generation, ReconciliationReport
from xihevideo_causal_qa.retrieval.search import ScopedEmbeddingPort, BranchTrace
from xihevideo_causal_qa.retrieval.fusion import cluster_and_fuse_occurrences
from xihevideo_causal_qa.retrieval.contracts import (
    CandidateSearchResult, EffectiveEmbeddingPolicy, EmbeddingDecision, RetrievalSeedSpan,
)
from xihevideo_causal_qa.services.index_manifest_contracts import BaseIndexStatus, IndexManifestAuthority, IndexPublishResult, IndexManifestStatus
from xihevideo_causal_qa.runtime.errors import ErrorCode
from xihevideo_causal_qa.services.embedding_retrieval_service import EmbeddingRetrievalService


class VectorIndexRuntime:
    def __init__(self, repository, store, encoders, objects, artifact_lookup, authority_root):
        if not _is_trusted_phase0_root(authority_root):
            raise ValueError('factory-issued Phase0AuthorityRoot required')
        self.repository = repository
        self.store = store
        self.encoders = encoders
        self.root = authority_root
        self.indexer = EvidenceIndexer(repository, store, encoders, objects, artifact_lookup)

    def index_evidence_revision(self, scope, evidence_ids, encoder_contract, *, generation, base_index_revision):
        try:
            staged = self.indexer.stage(scope, evidence_ids, encoder_contract, generation, base_index_revision)
            report = reconcile_generation(staged, self.repository, self.store, self.indexer.validate_evidence)
            if not report.healthy:
                raise ValueError(';'.join(report.issues))
            if staged.status != 'ready':
                manifest = build_index_manifest(staged, self.store, report)
                self.repository.save_manifest(manifest)
                self._validate(staged)
                self.repository.save_manifest(manifest.transition(IndexManifestStatus.READY))
                self.repository.set_generation_state(generation, 'ready')
            else:
                self._validate(staged)
            return IndexBuild(generation, 'ready')
        except Exception as exc:
            issues = (f'{type(exc).__name__}:{exc}',)
            try:
                stored = self.repository.get_generation(generation)
                if stored.status != 'ready' and stored.scope == scope and stored.contract == encoder_contract and stored.base_index_revision == base_index_revision and stored.evidence_ids == tuple(sorted(set(evidence_ids))):
                    self.repository.set_generation_state(generation, 'failed', issues)
                    from xihevideo_causal_qa.contracts import sha256_digest
                    failed_manifest = build_index_manifest(stored,self.store,
                        ReconciliationReport(generation,False,issues,content_digest=sha256_digest(())))
                    self.repository.save_manifest(failed_manifest.transition(IndexManifestStatus.FAILED))
            except (KeyError, ValueError):
                pass
            return IndexBuild(generation, 'failed_retryable' if isinstance(exc, (ConnectionError, TimeoutError, KeyError)) else 'failed', issues)

    def reconcile_generation(self, generation_id):
        generation = self.repository.get_generation(generation_id)
        report = reconcile_generation(generation, self.repository, self.store, self.indexer.validate_evidence)
        if report.healthy:
            try:
                manifest = self.repository.get_manifest(generation_id)
                validate_index_manifest(generation, manifest, report, self.store, self.repository,
                    IndexManifestAuthority(self.root.root_id + ':reconciliation'))
            except KeyError:
                if generation.status == 'ready':
                    report = replace(report,healthy=False,issues=('manifest_missing',))
            except ValueError as exc:
                report = replace(report,healthy=False,issues=(f'manifest:{exc}',))
        if report.orphan_primary_keys and not self.repository.connection.in_transaction:
            self.repository.queue_orphans(generation_id, report.orphan_primary_keys)
        return report

    def _validate(self, generation):
        report = self.reconcile_generation(generation.generation_id)
        return validate_index_manifest(generation, self.repository.get_manifest(generation.generation_id),
            report, self.store, self.repository, IndexManifestAuthority(self.root.root_id + ':validator'))

    def _authority_inputs(self, generations):
        values = []
        for g in generations:
            if g.status != 'ready':
                raise ValueError('generation_not_ready')
            manifest, snapshot, _ = self._validate(g)
            values.append((manifest, snapshot, self.repository.records(g.generation_id), self.repository.entries(g.generation_id)))
        return tuple(values)

    def publish_base_index_revision(self, generation_ids, expected_active):
        try:
            generations = tuple(self.repository.get_generation(g) for g in generation_ids)
            candidate = candidate_revision(generations, expected_active)
        except (ValueError, KeyError, IndexError):
            return IndexPublishResult(False, None, None, ErrorCode.INDEX_NOT_READY)
        def validate(current, candidate):
            _, active, manifests = issue_validated_authority(self.root, candidate, self._authority_inputs(generations), current)
            return active, manifests
        return self.repository.publish(candidate, expected_active, validate)

    def restore_base_index_revision(self, base_revision, expected_current):
        def validate(target):
            generations = tuple(self.repository.get_generation(g) for g in target.index_generations)
            self._authority_inputs(generations)
            if candidate_revision(generations, None).required_manifest_ids != target.required_manifest_ids:
                raise ValueError('historical manifest set mismatch')
            return True
        return self.repository.restore_base_index_revision(base_revision, expected_current, validate)

    def for_snapshot(self, snapshot, *, seed_authority=None, calibrations=None):
        """Return the answer-less retrieval service for one immutable QuerySnapshot."""
        return PublishedEmbeddingRetrievalService(
            self, snapshot, seed_authority=seed_authority, calibrations=calibrations,
        )


class PublishedEmbeddingRetrievalService(EmbeddingRetrievalService):
    def __init__(self, runtime, snapshot, *, seed_authority=None, calibrations=None):
        self.runtime = runtime
        self.snapshot = snapshot
        self.seed_authority = seed_authority
        if seed_authority is not None and (
            not runtime.root.owns_authority('localization_seed', seed_authority)
            or seed_authority._snapshot is not snapshot
        ):
            raise ValueError('seed authority must be issued by this composition root for this snapshot')
        self._generations = ()
        self.port = ScopedEmbeddingPort(runtime, snapshot, (), calibrations)
        super().__init__(self.port, seed_authority=seed_authority)
        self._binding_failure = None
        self._bind_authority()

    def _bind_authority(self):
        try:
            self._generations = tuple(self.runtime.repository.get_generation(generation_id)
                for generation_id in self.snapshot.index_generations)
            self.port.generations = self._generations
            revision = self.runtime.repository.get_published_revision(self.snapshot.base_index_revision)
            if revision.scope != self.snapshot.scope or tuple(revision.index_generations) != tuple(self.snapshot.index_generations):
                raise ValueError('query snapshot generation mismatch')
            candidate = replace(revision, status=BaseIndexStatus.STAGED, predecessor=None)
            authority, _, _ = issue_validated_authority(self.runtime.root, candidate,
                self.runtime._authority_inputs(self._generations))
            self._manifest_authority = authority
            self._query_contracts = tuple(authority.issue_query_embedding_contract(manifest_id)
                for manifest_id in revision.required_manifest_ids)
            self._binding_failure = None
        except Exception as exc:
            self._query_contracts = ()
            self._binding_failure = f'index_binding:{type(exc).__name__}:{exc}'

    def is_bound_to(self, snapshot, authority_root, seed_authority=None):
        return snapshot is self.snapshot and authority_root is self.runtime.root and (
            seed_authority is None or seed_authority is self.seed_authority)

    def _check(self, snapshot, policy):
        if snapshot is not self.snapshot or snapshot.query_snapshot_id != self.snapshot.query_snapshot_id:
            raise ValueError('query snapshot is immutable and must be the bound object')
        if policy.policy_id != self.snapshot.adaptive_candidate_policy_id:
            raise ValueError('candidate policy override is not trusted')

    def _decision(self, seeds, policy, effective, reason):
        return EmbeddingDecision(
            requested_policy='use_embedding', effective_policy=effective, reason_code=reason,
            query_snapshot_id=self.snapshot.query_snapshot_id,
            original_query_digest=self.snapshot.original_user_query_digest,
            scope=self.snapshot.scope, span=self.snapshot.search_span,
            base_index_revision=self.snapshot.base_index_revision,
            index_generations=self.snapshot.index_generations,
            query_embedding_contract_ids=tuple(c.query_embedding_contract_id for c in self._query_contracts),
            retrieval_seed_ids=tuple(s.retrieval_seed_id for s in seeds),
            adaptive_candidate_policy_id=policy.policy_id,
            provenance=('phase3d:published-retrieval', f'snapshot:{self.snapshot.query_snapshot_id}'),
        )

    def _run(self, policy, seeds):
        if self._binding_failure is not None:
            self._bind_authority()
        if self._binding_failure is not None:
            return CandidateSearchResult(self._decision(seeds, policy, EffectiveEmbeddingPolicy.UNAVAILABLE,
                'index_not_ready'), (), 'failed', 'failed' if seeds else 'not_requested',
                (self._binding_failure,))
        all_hits = []
        traces = []
        for generation in self._generations:
            hits, trace = self.port.search_branch(generation, policy)
            all_hits.extend(hits)
            traces.append(trace)
        for seed in seeds:
            matching = [g for g in self._generations if g.generation_id == seed.index_generation and g.contract.channel == seed.channel]
            for generation in matching:
                hits, trace = self.port.search_branch(generation, policy, seed=seed)
                all_hits.extend(hits)
                traces.append(trace)
        candidates, omitted = cluster_and_fuse_occurrences(self.snapshot, tuple(all_hits), tuple(traces), policy)
        gaps = tuple(gap for trace in traces for gap in trace.gap_reasons)
        query_traces = tuple(trace for trace in traces if trace.branch_id.startswith('query:'))
        seed_traces = tuple(trace for trace in traces if trace.branch_id.startswith('seed:'))
        query_status = ('succeeded' if query_traces and all(t.status == 'succeeded' for t in query_traces)
            else 'partial' if any(t.status == 'succeeded' for t in query_traces) else 'failed')
        if not seed_traces:
            seed_status = 'not_requested'
        elif all(t.status == 'succeeded' for t in seed_traces):
            seed_status = 'succeeded'
        elif any(t.status == 'succeeded' for t in seed_traces):
            seed_status = 'partial'
        else:
            seed_status = 'failed' if query_status == 'failed' else 'partial'
        all_failed = query_status == 'failed' and (not seed_traces or seed_status == 'failed')
        coverage_complete = False
        return CandidateSearchResult(
            decision=self._decision(seeds, policy,
                EffectiveEmbeddingPolicy.UNAVAILABLE if all_failed else EffectiveEmbeddingPolicy.USE_EMBEDDING,
                'all_embedding_branches_failed' if all_failed else ('qualified_retrieval_seed' if seeds else 'original_query_search')),
            candidates=candidates, query_branch_status=query_status, seed_branch_status=seed_status,
            gap_reasons=gaps, branch_traces=tuple(traces), qualified_but_not_scheduled=omitted,
            coverage_complete=coverage_complete,
        )

    def search_video_embeddings(self, snapshot, policy):
        self._check(snapshot, policy)
        return self._run(policy, ())

    def expand_similar_occurrences(self, snapshot, seeds, policy):
        self._check(snapshot, policy)
        qualified = tuple(seed for seed in seeds if isinstance(seed, RetrievalSeedSpan)
            and seed.qualified and self.seed_authority is not None
            and self.seed_authority.is_issued_seed(seed)
            and seed.query_snapshot_id == snapshot.query_snapshot_id
            and seed.index_generation in snapshot.index_generations
            and seed.base_index_revision == snapshot.base_index_revision
            and self._belongs_to_snapshot(snapshot, seed))
        if not qualified:
            return CandidateSearchResult(
                decision=self._decision((), policy, EffectiveEmbeddingPolicy.UNAVAILABLE, 'no_qualified_retrieval_seed'),
                candidates=(), query_branch_status='not_started', seed_branch_status='not_started',
                gap_reasons=('localization_seed_unavailable',), coverage_complete=False,
            )
        return self._run(policy, qualified)
