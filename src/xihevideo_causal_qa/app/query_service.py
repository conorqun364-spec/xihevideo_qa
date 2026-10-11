"""Application composition of AgentService and its authoritative QueryEngine."""
from __future__ import annotations

import hashlib
import json
from contextlib import closing
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

from xihevideo_causal_qa.contracts import canonical_json, create_phase0_authority_root
from xihevideo_causal_qa.query.query_snapshot import QueryConfig
from xihevideo_causal_qa.query.workflow import QueryPorts
from xihevideo_causal_qa.retrieval.contracts import AdaptiveCandidatePolicy
from xihevideo_causal_qa.retrieval.encoders import EncoderContract
from xihevideo_causal_qa.rollout.flags import FeatureFlags, RolloutPolicy
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.runtime.repository import SQLiteRuntimeRepository
from xihevideo_causal_qa.runtime.supervisor import RuntimeSupervisor
from xihevideo_causal_qa.services.agent_service import AgentService
from xihevideo_causal_qa.services.causal_capability_health import (
    CapabilityHealthSnapshot, CapabilityPreflightContext, preflight_causal_capabilities,
)
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan, ScopeContext, validate_revision_scope
from xihevideo_causal_qa.storage.filesystem_store import FileSystemArtifactStore
from xihevideo_causal_qa.storage.index_repository import IndexRepository
from xihevideo_causal_qa.storage.media_repository import MediaRepository
from xihevideo_causal_qa.storage.query_repository import QueryRepository
from xihevideo_causal_qa.storage.artifact_contracts import ArtifactRef
from xihevideo_causal_qa.storage.occurrence_repository import OccurrenceRepository
from xihevideo_causal_qa.tools.causal.adapters.action_adapter import ActionLocalizationAdapter
from xihevideo_causal_qa.tools.causal.composition import CausalToolComposition
from xihevideo_causal_qa.tools.causal.contracts import TrustedQueryContext
from xihevideo_causal_qa.tools.causal.embedding_facade import EmbeddingFacade
from xihevideo_causal_qa.tools.causal.facade_executor import CausalFacadeExecutor
from xihevideo_causal_qa.tools.causal.localization_facade import LocalizationFacade
from xihevideo_causal_qa.tools.causal.tool_specs import CAUSAL_TOOL_SPECS
from xihevideo_causal_qa.tools.causal.verification_facade import VerificationFacade
from xihevideo_causal_qa.tools.registry import ToolHealth, ToolUseContext, assemble_causal_tool_pool

from .indexing import build_index_runtime
from .query_providers import (
    ApplicationEvidenceFacade, GuardedModels, ModelProposalAdapter,
    QueryCancellation, QueryEvidenceProviders, StoredEvidence,
)


def _json(value):
    return json.loads(canonical_json(value))


_MANIFEST_ID = 'application-evidence-manifest-v1'


def _saved_failure(query):
    code = query.get('error') or query['status']
    return dict(status='unresolved' if code == 'cancelled' else 'failed', answer='',
                answer_status='unresolved', citations=[], gaps=[code],
                run_id=query.get('run_id'), envelope={}, error=code)


class _BoundInvoker:
    """Reserve the snapshot before binding its trusted facade context."""

    executor = None

    def invoke(self, request):
        if self.executor is None:
            raise ContractError(ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE, 'query facades are not bound')
        return self.executor.invoke(request)


class QueryService:
    def __init__(self, settings, repository, objects, models):
        self.settings = settings
        self.repository = repository
        self.objects = objects
        self.models = models

    def _stores(self, connection):
        media = MediaRepository(connection, storage_checksum_reader=lambda key:
            'sha256:' + hashlib.sha256(self.objects.read(key)).hexdigest())
        return media, FileSystemArtifactStore(self.objects, media)

    def answer(self, query_id, cancel_event):
        """Return a JSON-compatible result for JobManager; preserve core trace."""
        query = self.repository.get_query(query_id)
        if query is None:
            raise KeyError(query_id)
        cancellation = QueryCancellation(cancel_event)
        try:
            cancellation.guard_new_work()
            if query.get('status') in {'cancelled', 'failed', 'interrupted'} or query.get('error') == 'cancelled':
                return _saved_failure(query)
            if query.get('run_id'):
                history = self.history(query_id)
                if history['complete'] and history['envelope']:
                    envelope = history['envelope']
                    return dict(status='unresolved' if envelope['answer_status'] == 'unresolved' else 'succeeded',
                        answer=envelope.get('answer_text', ''), answer_status=envelope['answer_status'],
                        citations=history['citations'], gaps=list(envelope.get('gaps', ())),
                        run_id=query['run_id'], envelope=envelope)
                return dict(status='failed', answer='', answer_status='unresolved', citations=[],
                            gaps=['replay_incomplete'], run_id=query['run_id'], envelope={}, error='replay_incomplete')
            return self._answer(query, cancellation)
        except ContractError as exc:
            status = 'unresolved' if exc.code in {ErrorCode.INDEX_NOT_READY, ErrorCode.CANCELLED,
                                                 ErrorCode.CANDIDATE_UNVERIFIED, ErrorCode.CAUSAL_EVIDENCE_INCOMPLETE} else 'failed'
            return self._failure(query_id, exc.code.value, status=status)
        except Exception as exc:
            # Provider bodies and filesystem paths must never enter public errors.
            code = 'cancelled' if cancellation.cancel_requested else 'query_provider_failed'
            if isinstance(exc, (KeyError, ValueError, TypeError)):
                code = 'query_source_invalid'
            return self._failure(query_id, code)

    def _answer(self, query, cancellation):
        video = self.repository.get_video(query['video_id'])
        if video is None:
            raise ContractError(ErrorCode.REVISION_MISMATCH, 'query video is missing')
        metadata = video.get('metadata') or {}
        if not metadata.get('scope') or not metadata.get('encoder_contract'):
            raise ContractError(ErrorCode.INDEX_NOT_READY, 'video has not been analyzed')
        scope = ScopeContext(**metadata['scope'])
        if (scope.video_id != video['id'] or video.get('revision_id') != scope.revision_id or
                video.get('checksum', scope.source_checksum) != scope.source_checksum):
            raise ContractError(ErrorCode.REVISION_MISMATCH, 'video metadata source mismatch')
        contract = EncoderContract(**metadata['encoder_contract'])
        generation = metadata.get('index_generation')
        base = metadata.get('base_index_revision')
        if not generation or not base:
            raise ContractError(ErrorCode.INDEX_NOT_READY, 'video has no frozen index identity')
        models = GuardedModels(self.models, cancellation)
        run = None
        runtime = None
        with closing(self.repository.connection()) as connection:
            core = SQLiteRuntimeRepository(connection)
            media, artifacts = self._stores(connection)
            revision = media.get_revision(scope)
            if media.get_revision_metadata(scope.revision_id).status.value != 'active':
                raise ContractError(ErrorCode.REVISION_MISMATCH, 'source revision is not active')
            if (revision.storage_key != video['storage_key'] or revision.duration_ms != video['duration_ms']):
                raise ContractError(ErrorCode.REVISION_MISMATCH, 'video differs from its source revision')
            ready = video.get('status') == 'ready'
            rows = self.repository.list_evidence(video['id'])
            evidence = StoredEvidence(connection, artifacts, rows, scope, revision.duration_ms, cancellation)
            index_ready = self._index_ready(connection, scope, generation, base, contract)
            config = QueryConfig(progressive_causal_qa_enabled=True, embedding_enabled=True,
                phase3c_ready=ready and bool(evidence.rows), phase3d_ready=ready and index_ready,
                boundary_refinement_enabled=False, media_enrichment_enabled=False)
            # Explicit application-local QA opt-in, scoped to this video's tenant.
            # Production FeatureFlags/RolloutPolicy defaults remain disabled.
            rollout = RolloutPolicy('application-local-qa-v1', FeatureFlags(
                progressive_causal_qa_enabled=True, hybrid_video_retrieval_enabled=True),
                (scope.tenant_id,), 100)
            invoker = _BoundInvoker()
            agent = AgentService(core, facade_invoker=invoker, artifact_store=artifacts,
                runtime_enabled=True, query_config=config, rollout_policy_provider=lambda: rollout, max_retries=0)
            tools = tuple(spec.canonical_name for spec in CAUSAL_TOOL_SPECS
                          if spec.canonical_name != 'check_causal_sufficiency')
            timeout = max(30, min(900, int(self.settings.timeout * 4)))
            try:
                cancellation.guard_new_work()
                run = agent.start_run(request_id=query['id'], idempotency_key=f'application-query:{query["id"]}',
                    original_user_query_text=query['question'], scope=scope,
                    search_span=GlobalTimeSpan(0, revision.duration_ms),
                    media_fingerprint=revision.revision.media_fingerprint,
                    base_index_revision=base, index_generations=(generation,), allowed_tools=tools,
                    main_model_id=self.settings.agent_model or self.settings.vlm_model,
                    deadline=datetime.now(timezone.utc) + timedelta(seconds=timeout),
                    budget={'wall_time_ms': timeout * 1000})
                self.repository.update_query(query['id'], run_id=run.run_id)
                engine = agent.query_engine(run.run_id)
                cancellation.run_id = run.run_id
                cancellation.deadline = engine.snapshot.deadline
                root = create_phase0_authority_root(root_id=f'application-query:{run.run_id}',
                                                     provenance=('application:query-root:v1',))
                obs = root.create_localization_observation_authority(engine.snapshot,
                    authority_id=f'application-observation:{run.run_id}', provenance=('application:localization:v1',))
                seeds = root.create_localization_seed_authority(engine.snapshot, observation_authority=obs,
                    authority_id=f'application-seed:{run.run_id}', provenance=('application:localization:v1',))
                embedding = None
                if config.phase3c_ready and config.phase3d_ready:
                    cancellation.guard_new_work()
                    runtime, actual_contract = build_index_runtime(connection, self.objects, models, self.settings,
                                                                   root=root, contract=contract)
                    cancellation.guard_new_work()
                    if actual_contract != contract or runtime.root is not root:
                        raise ContractError(ErrorCode.RETRIEVAL_CONTRACT_MISMATCH, 'query index binding changed')
                    retrieval = runtime.for_snapshot(engine.snapshot, seed_authority=seeds)
                    embedding = EmbeddingFacade(retrieval, AdaptiveCandidatePolicy(
                        engine.snapshot.adaptive_candidate_policy_id, .6, .85, 8, 32, 2, 16, 8, .25))
                providers = QueryEvidenceProviders(evidence, models, contract, cancellation)
                evidence_facade = ApplicationEvidenceFacade(providers)
                composition = CausalToolComposition.create(
                    localization_facade=LocalizationFacade((ActionLocalizationAdapter('application:descriptions:v1', providers.locate),)),
                    verification_facade=VerificationFacade(verification_providers=(providers.verify,), boundary_provider=providers.boundary),
                    evidence_facade=evidence_facade, embedding_facade=embedding)
                pool = self._pool(composition, tools, index_ready=embedding is not None, ttl_seconds=timeout + 30)
                context = TrustedQueryContext(engine.snapshot, root, obs, seeds, frozenset(tools),
                    frozenset({'action'}), dict(pool.provider_versions), datetime.now(timezone.utc))
                invoker.executor = CausalFacadeExecutor(pool=pool, trusted_context=context)
                manifest = evidence.manifest(artifacts, scope, run.run_id)
                envelope = agent.run_query(run.run_id, context, ports=QueryPorts(
                    embedding_facade=embedding, evidence_facade=evidence_facade,
                    model=ModelProposalAdapter(models), candidate_sink=providers.candidate_sink,
                    cancellation_token=cancellation, evidence_gaps=metadata.get('gaps', ())))
                QueryRepository(connection).put(run.run_id, 'overlay', _MANIFEST_ID, manifest)
                # Never pair a cancelled application result with a successful
                # answer envelope when cancellation wins the final return race.
                cancellation.guard_new_work()
                result = self._result(query, _json(envelope), run.run_id, evidence.rows.values())
                return self._persist(query['id'], result)
            except Exception as exc:
                code = 'cancelled' if cancellation.cancel_requested else (
                    exc.code.value if isinstance(exc, ContractError) else 'query_provider_failed')
                if run is not None and not core.get_run(run.run_id).is_terminal:
                    core.finish_run(run.run_id, ExecutionStatus.CANCELLED if code == 'cancelled'
                                    else ExecutionStatus.FAILED_TERMINAL, reason_code=code)
                return self._failure(query['id'], code, run_id=run.run_id if run else None,
                                     status='unresolved' if code == 'cancelled' else 'failed')
            finally:
                if runtime is not None:
                    close = getattr(runtime.store.client, 'close', None)
                    if callable(close):
                        close()

    @staticmethod
    def _index_ready(connection, scope, generation, base, contract):
        repository = IndexRepository(connection)
        try:
            stored = repository.get_generation(generation)
            published = repository.get_published_revision(base)
        except KeyError:
            return False
        validate_revision_scope(scope, stored.scope)
        validate_revision_scope(scope, published.scope)
        if (stored.contract != contract or stored.base_index_revision != base or
                tuple(published.index_generations) != (generation,)):
            raise ContractError(ErrorCode.RETRIEVAL_CONTRACT_MISMATCH, 'published index identity mismatch')
        return stored.status == 'ready'

    @staticmethod
    def _pool(composition, tools, *, index_ready, ttl_seconds):
        health = {name: ToolHealth.healthy(version, provider_identity=composition.provider_identities[name])
                  if name in composition.configured_tool_names else ToolHealth.failed(
                      provider_version=version, provider_identity=composition.provider_identities[name],
                      reason_code='provider_not_configured')
                  for name, version in composition.provider_versions.items()}
        policy = ToolUseContext(frozenset(tools), frozenset(), health)
        now = datetime.now(timezone.utc)
        snapshot = CapabilityHealthSnapshot.create(tool_health=health, index_ready=index_ready,
            observed_at=now, ttl_seconds=ttl_seconds, provenance=('application:bound-provider-contracts:v1',))
        report = preflight_causal_capabilities(CapabilityPreflightContext(snapshot, snapshot.snapshot_id,
            policy.allowed_tool_names, policy.denied_tool_names, now))
        return assemble_causal_tool_pool(policy, health_report=report, composition=composition, now=now)

    def _result(self, query, envelope, run_id, evidence_rows):
        status = envelope['answer_status']
        citations = {}
        evidence = {row['id']: row for row in evidence_rows}
        for citation in envelope.get('citations', ()):
            refs = citation.get('evidence_refs', citation.get('source_evidence_ids', ()))
            if citation.get('evidence_ref'):
                refs = (citation['evidence_ref'],)
            for ref in refs:
                row = evidence.get(ref)
                if row is None:
                    raise ContractError(ErrorCode.REVISION_MISMATCH, 'citation has no matching video evidence')
                start, end = citation['start_ms'], citation['end_ms']
                if end <= row['start_ms'] or start >= row['end_ms']:
                    raise ContractError(ErrorCode.TIMELINE_MISMATCH, 'citation does not overlap its evidence')
                item = dict(evidence_id=ref, artifact_id=row['artifact_id'], video_id=query['video_id'],
                    start_ms=start, end_ms=end, description=citation.get('claim', row['description']),
                    thumbnail_artifact_id=row.get('thumbnail_artifact_id'),
                    thumbnail_url=f'/api/artifacts/{quote(row["thumbnail_artifact_id"], safe="")}'
                        if row.get('thumbnail_artifact_id') else None,
                    **{key: citation[key] for key in ('relation', 'causal_level', 'precision') if key in citation})
                key = (ref, start, end)
                merged = citations.setdefault(key, item)
                if 'precision' in citation:
                    merged['precision'] = citation['precision']
                if 'claim' in citation:
                    claim = {name: citation[name] for name in ('claim', 'relation', 'causal_level') if name in citation}
                    claims = merged.setdefault('claims', [])
                    if claim not in claims:
                        claims.append(claim)
                    merged['description'] = ' '.join(dict.fromkeys(value['claim'] for value in claims))
                    for name in ('relation', 'causal_level'):
                        if name in claim and name not in merged:
                            merged[name] = claim[name]
        return dict(status='unresolved' if status == 'unresolved' else 'succeeded',
                    answer=envelope.get('answer_text', ''), answer_status=status, citations=list(citations.values()),
                    gaps=list(envelope.get('gaps', ())), run_id=run_id, envelope=envelope)

    def _persist(self, query_id, result):
        # Managed work has exactly one publisher: JobManager.finish_job().
        # Standalone calls take a terminal CAS under the same database lock.
        with closing(self.repository.connection()) as connection, connection:
            connection.execute('BEGIN IMMEDIATE')
            managed = connection.execute('SELECT 1 FROM app_jobs WHERE query_id=? LIMIT 1', (query_id,)).fetchone()
            if managed:
                return result
            saved = connection.execute('SELECT status,error,run_id FROM app_queries WHERE id=?', (query_id,)).fetchone()
            if saved is None:
                raise KeyError(query_id)
            if saved[0] in {'cancelled', 'failed', 'interrupted'} or saved[1] == 'cancelled':
                return _saved_failure(dict(status=saved[0], error=saved[1], run_id=saved[2]))
            if saved[0] not in {'pending', 'running'}:
                return result
            connection.execute('UPDATE app_queries SET status=?,answer=?,citations=?,gaps=?,run_id=?,error=?,updated_at=? '
                'WHERE id=? AND status=?', (result['status'], canonical_json(result['answer']),
                canonical_json(result['citations']), canonical_json(result['gaps']), result['run_id'],
                result.get('error'), datetime.now(timezone.utc).isoformat(), query_id, saved[0]))
        return result

    def _failure(self, query_id, code, *, run_id=None, status='failed'):
        if run_id is None:
            saved = self.repository.get_query(query_id)
            run_id = saved.get('run_id') if saved else None
        return self._persist(query_id, dict(status=status, answer='', answer_status='unresolved', citations=[],
                                           gaps=[code], run_id=run_id, envelope={}, error=code))

    def history(self, query_id):
        """Read digest-checked core records and artifacts without provider work."""
        query = self.repository.get_query(query_id)
        if query is None:
            raise KeyError(query_id)
        run_id = query.get('run_id')
        if not run_id:
            return dict(query_id=query_id, run_id=None, complete=False, envelope={}, trace=[], ledger=[])
        with closing(self.repository.connection()) as connection:
            core = SQLiteRuntimeRepository(connection)
            run = core.get_run(run_id)
            snapshot = connection.execute('SELECT snapshot_json FROM causal_query_snapshots WHERE run_id=?',
                                          (run_id,)).fetchone()
            if (run.request_id != query_id or snapshot is None or
                    json.loads(snapshot[0])['scope']['video_id'] != query['video_id']):
                raise ContractError(ErrorCode.REVISION_MISMATCH, 'query history belongs to another request')
            _, artifacts = self._stores(connection)
            replay = RuntimeSupervisor(core, artifact_store=artifacts).replay_run(run_id)
            records = QueryRepository(connection)
            answers = records.list_records(run_id, 'answer') if replay.complete else ()
            missing = set(replay.missing_artifact_ids)
            rows = ()
            manifest_valid = False
            if answers:
                try:
                    manifest = records.get(run_id, 'overlay', _MANIFEST_ID)
                    scope = ScopeContext(**json.loads(snapshot[0])['scope'])
                    if (manifest.get('schema_version') != 1 or manifest.get('run_id') != run_id or
                            ScopeContext(**manifest['scope']) != scope):
                        raise ValueError('invalid frozen evidence manifest')
                    dependencies = {}
                    for values in manifest['dependencies']:
                        reference = ArtifactRef(**{**values, 'scope': ScopeContext(**values['scope']),
                            'created_at': datetime.fromisoformat(values['created_at'])})
                        validate_revision_scope(scope, reference.scope)
                        dependencies[reference.artifact_id] = reference
                        try:
                            artifacts.read(reference)
                        except (KeyError, ValueError, OSError, ContractError):
                            missing.add(reference.artifact_id)
                    rows = manifest['rows']
                    occurrences = OccurrenceRepository(connection)
                    for row in rows:
                        source = occurrences.get_evidence_span(row['id'])
                        reference = dependencies[row['artifact_id']]
                        if ((source.video_id, source.original_video_revision_id, source.timeline_version,
                             source.source_checksum) != (scope.video_id, scope.revision_id,
                                                        scope.timeline_version, scope.source_checksum) or
                            (source.artifact_id, source.storage_key, source.source_digest,
                             source.global_start_ms, source.global_end_ms, source.modality.value) !=
                            (row['artifact_id'], reference.storage_key, reference.content_digest,
                             row['start_ms'], row['end_ms'], row['modality'])):
                            raise ValueError('frozen evidence source mismatch')
                        thumbnail = row.get('thumbnail_artifact_id')
                        if thumbnail and (thumbnail not in reference.source_refs or thumbnail not in dependencies):
                            raise ValueError('frozen thumbnail source mismatch')
                        if reference.artifact_id not in missing:
                            if artifacts.read(reference).decode('utf-8') != row['description']:
                                raise ValueError('frozen description source mismatch')
                    manifest_valid = True
                except (KeyError, TypeError, ValueError, OSError, ContractError):
                    manifest_valid = False
            complete = replay.complete and (not answers or manifest_valid) and not missing
            cancelled = query.get('status') in {'cancelled', 'failed', 'interrupted'} or query.get('error') == 'cancelled'
            envelope = answers[-1] if complete and answers and not cancelled else {}
            result = self._result(query, envelope, run_id, rows) if envelope else {'citations': []}
            public_fields = {'entry_id', 'transcript_entry_id', 'sequence_no', 'entry_kind', 'phase', 'tool_name',
                'subject_kind', 'status', 'event_type', 'created_at', 'retry_count', 'reason_code', 'error_code'}
            def public(entries):
                return [{key: value for key, value in row.items() if key in public_fields}
                        for row in _json(entries)]
            return dict(query_id=query_id, run_id=run_id, complete=complete,
                status=query['status'] if cancelled else replay.status.value if complete else 'unresolved',
                core_status=run.status.value, envelope=envelope, citations=result['citations'],
                trace=public(core.list_transcript_entries(run_id=run_id)),
                ledger=public(core.list_ledger(run_id=run_id)), missing_artifact_ids=sorted(missing),
                gaps=[] if complete else ['replay_incomplete'])
