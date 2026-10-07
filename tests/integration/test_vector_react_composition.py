from dataclasses import replace

from xihevideo_causal_qa.query.query_snapshot import QueryConfig
from xihevideo_causal_qa.query.workflow import QueryPorts
from xihevideo_causal_qa.retrieval.composition import VectorIndexRuntime
from xihevideo_causal_qa.tools.causal.adapters.action_adapter import ActionLocalizationAdapter
from xihevideo_causal_qa.tools.causal.composition import CausalToolComposition
from xihevideo_causal_qa.tools.causal.embedding_facade import EmbeddingFacade
from xihevideo_causal_qa.tools.causal.facade_executor import CausalFacadeExecutor
from xihevideo_causal_qa.tools.causal.localization_facade import LocalizationFacade
from xihevideo_causal_qa.tools.registry import assemble_causal_tool_pool
from tests.causal.test_localization_facade import observation
from tests.causal.test_production_registry import healthy_context, health_report
from tests.causal.test_react_workflow import setup, NOW
from tests.indexing.vector_support import setup_index, build


def test_published_vector_index_flows_through_real_facades_and_existing_query_engine():
    f = setup(text="When did the vehicle stop?")
    vector = setup_index()
    vector.runtime = VectorIndexRuntime(vector.repository, vector.store, vector.encoders,
                                       vector.objects, vector.artifacts.__getitem__, f.context.authority_root)
    assert build(vector, generation="generation-7", base="base-7").status == "ready"
    service = vector.runtime.for_snapshot(f.context.snapshot,
                                          seed_authority=f.context.localization_seed_authority)
    policy = replace(vector.policy, policy_id=f.context.snapshot.adaptive_candidate_policy_id)
    embedding = EmbeddingFacade(service, policy)

    def locate(request, context):
        row = observation("action", 1000, score=.9)
        row.update(channel="frame_visual", model_id="clip", model_version="1", dimension=3,
                   similarity_contract_id="clip-v1", index_generation="generation-7",
                   source_checksum=context.scope.source_checksum)
        return (row,)

    localization = LocalizationFacade((ActionLocalizationAdapter("test-action", locate),))
    composition = CausalToolComposition.create(localization_facade=localization,
                                               verification_facade=f.invoker.verification,
                                               embedding_facade=embedding)
    tool_context = healthy_context(allowed_tool_names=f.context.allowed_tool_names)
    pool = assemble_causal_tool_pool(tool_context,
        health_report=health_report(tool_context, observed_at=NOW, now=NOW), composition=composition, now=NOW)
    f.engine.tool_executor.facade_invoker = CausalFacadeExecutor(pool=pool, trusted_context=f.context,
                                                               clock=lambda: NOW)
    answer = f.engine.run_query(context=f.context, config=QueryConfig(progressive_causal_qa_enabled=True,
        embedding_enabled=True, force_embedding=True, phase3c_ready=True, phase3d_ready=True),
        ports=QueryPorts(embedding_facade=embedding))
    assert answer.answer_status.value == "answered_with_limitations", answer.gaps
    assert answer.occurrences
    expansion = embedding.result_for(f"{f.run.run_id}:expand")
    assert expansion.query_branch_status == "succeeded"
    assert expansion.seed_branch_status == "succeeded"
    assert sum(name == "search" for name, _ in vector.client.calls) >= 2
    assert [value for role, value, _ in vector.encoder.calls if role == "query"] == [f.request.original_user_query_text]
    attempts = sorted(f.repo.list_attempts(run_id=f.run.run_id), key=lambda item: item.created_at)
    names = [f.repo.get_tool_call(item.tool_call_id).tool_name for item in attempts]
    assert names[:2] == ["locate_video_candidates", "expand_similar_occurrences"]
    assert "verify_video_candidate" in names
