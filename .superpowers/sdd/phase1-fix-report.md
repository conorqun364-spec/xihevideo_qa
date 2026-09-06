# Phase 1 Whole-Branch Review Fix Report

Date: 2026-09-06

Review range: 7b5db1c..f39a00a

Phase 0 baseline: batch2-phase0-baseline-v1 resolves to ece40561254c198304f640551410df9083a2a9a4.

Implementation commit: dd44084f6eed9a9d6b701eab47b5ba3829e3219f

## Result

All two Critical, six Important, and one Minor findings are closed. The repair keeps the Phase 0 invocation and artifact contracts unchanged, adds one Phase 1 production composition root, freezes production assembly to CAUSAL_TOOL_SPECS, makes health preflight mandatory, and preserves fail-closed causal evidence semantics.

## Finding Matrix

### Critical 1: Production handlers did not satisfy the two-argument boundary

- Regression tests:
  - tests/causal/test_production_registry.py::test_production_composition_invokes_all_eight_bound_handlers_through_executor
  - tests/causal/test_production_registry.py::test_unconfigured_production_handlers_fail_closed_without_type_error
  - tests/causal/test_production_registry.py::test_default_production_sufficiency_handler_is_callable_without_provider
- RED: 8 canonical registration cases failed against f39a00a. The wrappers required a keyword-only facade argument and raised TypeError through the executor boundary.
- GREEN: 9 cases passed. All eight canonical handlers are invoked through request and context. Seven provider-backed defaults raise typed PROVIDER_UNAVAILABLE, and the provider-free sufficiency policy executes normally.
- Fix files:
  - src/xihevideo_causal_qa/tools/causal/composition.py
  - src/xihevideo_causal_qa/tools/registry.py
  - tests/causal/test_production_registry.py

### Critical 2: Failed or partial evidence could be sufficient

- Regression test: tests/causal/test_verification_evidence_facades.py::test_sufficiency_rejects_complete_packets_with_non_success_status
- RED: 4 non-success status cases were incorrectly sufficient.
- GREEN: 4 cases passed. Sufficiency now requires SUCCEEDED, complete coverage, no gaps, and non-empty before, target, and after evidence.
- Fix files:
  - src/xihevideo_causal_qa/tools/causal/evidence_facade.py
  - src/xihevideo_causal_qa/tools/causal/contracts.py
  - tests/causal/test_verification_evidence_facades.py

### Important 1: Health preflight had no enforced production consumer

- Regression tests:
  - tests/causal/test_production_registry.py::test_registry_refuses_expired_or_identity_mismatched_health_report
  - tests/causal/test_production_registry.py::test_registry_rejects_health_report_from_another_acl_policy
  - tests/causal/test_production_registry.py::test_registry_rejects_health_report_with_other_provider_versions
  - tests/causal/test_observation_validation.py::test_executor_refuses_expired_pool_and_audits_health_snapshot_without_calling_handler
  - tests/causal/test_observation_validation.py::test_executor_rejects_trusted_provider_version_mismatch_before_handler
- RED: 3 initial health-consumption cases failed. Stale or mismatched state could assemble or execute without a mandatory check.
- GREEN: 6 cases passed, including the two-case expiry and identity parameterization. Registry assembly requires a consistent typed report, executor invocation rechecks TTL and provider version, and health snapshot identity is carried in pool audit data, outcome provenance, and observations.
- Fix files:
  - src/xihevideo_causal_qa/services/causal_capability_health.py
  - src/xihevideo_causal_qa/tools/registry.py
  - src/xihevideo_causal_qa/tools/causal/facade_executor.py
  - tests/causal/test_production_registry.py
  - tests/causal/test_observation_validation.py
  - tests/causal/test_capability_filter.py

### Important 2: Production assembly accepted replacement specs

- Regression test: tests/causal/test_production_registry.py::test_production_assembler_does_not_accept_replacement_specs
- RED: 1 case failed because the specs parameter could replace the production contract set.
- GREEN: 1 case passed. assemble_causal_tool_pool has no specs or raw handlers parameter and iterates only CAUSAL_TOOL_SPECS.
- Fix files:
  - src/xihevideo_causal_qa/tools/registry.py
  - tests/causal/test_production_registry.py

### Important 3: Verification retained confirmation across partial or transport failure

- Regression tests:
  - tests/causal/test_verification_evidence_facades.py::test_partial_verifier_cannot_retain_confirmed_event_status
  - tests/causal/test_verification_evidence_facades.py::test_verifier_transport_failure_preserves_earlier_payload_as_explicit_gap
- RED: 2 cases failed.
- GREEN: 2 cases passed. Any required-provider partial, incomplete coverage, conflict, or transport gap forces unresolved while prior valid payloads remain present. Schema and ownership violations still fail the whole payload.
- Fix files:
  - src/xihevideo_causal_qa/tools/causal/verification_facade.py
  - src/xihevideo_causal_qa/tools/causal/contracts.py
  - tests/causal/test_verification_evidence_facades.py

### Important 4: Localization silently omitted missing or unusable roles

- Regression tests:
  - tests/causal/test_localization_facade.py::test_requested_role_without_adapter_is_an_explicit_coverage_gap
  - tests/causal/test_localization_facade.py::test_requested_role_without_valid_seed_is_an_explicit_gap
- RED: 3 cases failed: missing adapter, incomplete coverage, and no valid seed.
- GREEN: 3 cases passed. Every requested role must produce a valid seed or an explicit role-scoped gap. Complete coverage requires every requested role.
- Fix files:
  - src/xihevideo_causal_qa/tools/causal/localization_facade.py
  - src/xihevideo_causal_qa/tools/causal/contracts.py
  - tests/causal/test_localization_facade.py

### Important 5: Non-success observations validated fail-open

- Regression tests:
  - tests/causal/test_observation_validation.py::test_non_success_mapping_requires_minimum_auditable_structure
  - tests/causal/test_observation_validation.py::test_complete_auditable_non_success_mapping_is_valid
  - tests/causal/test_observation_validation.py::test_mapping_observation_identity_must_match_trusted_snapshot_and_scope
- RED: 6 genuine regression cases failed in the initial run.
- GREEN: 8 cases passed after adding status and identity coverage. Non-success observations now require incomplete coverage with gaps, provenance, source or evidence references, and stable technical error data for technical failures. Mapping results must match the trusted snapshot and scope.
- Fix files:
  - src/xihevideo_causal_qa/query/causal/observation_validator.py
  - src/xihevideo_causal_qa/tools/causal/contracts.py
  - src/xihevideo_causal_qa/tools/causal/facade_executor.py
  - tests/causal/test_observation_validation.py

### Important 6: Alias ACL semantics diverged inside facades

- Regression tests:
  - tests/causal/test_localization_facade.py::test_trusted_context_canonicalizes_alias_allowlist_and_provider_versions
  - tests/causal/test_localization_facade.py::test_trusted_context_rejects_conflicting_alias_provider_versions
- RED: 2 genuine cases failed after correcting a test-only missing replace import. The import error was not counted as RED evidence.
- GREEN: 2 cases passed. Trusted allowlists and known provider-version keys canonicalize at construction, while conflicting alias and canonical versions fail closed.
- Fix files:
  - src/xihevideo_causal_qa/tools/causal/contracts.py
  - tests/causal/test_localization_facade.py

### Minor 1: All embedding branches failed but policy remained enabled

- Regression test: tests/retrieval/test_embedding_tool_contract.py::test_embedding_policy_is_unavailable_when_query_and_all_seed_branches_fail
- RED: 1 case failed.
- GREEN: 1 case passed. Effective policy becomes UNAVAILABLE only when the query branch and every qualified seed branch fail, with all branch gap reasons preserved.
- Fix files:
  - src/xihevideo_causal_qa/services/embedding_retrieval_service.py
  - tests/retrieval/test_embedding_tool_contract.py

## Verification

- Per-finding GREEN groups: 9 + 4 + 6 + 1 + 2 + 3 + 8 + 2 + 1 passed.
- Direct causal and retrieval suite: 151 passed in 0.54s.
- Full suite: 242 passed in 4.91s.
- uv run python -m compileall src: passed.
- git diff --check: passed.
- Forbidden-file audit: passed. No changes were made to Phase 0 invocation, error, artifact, or migration contracts; migrations; Phase 3A or Phase 4A files; or old repositories.

## Self-Review

- The production registry uses only CAUSAL_TOOL_SPECS. Provider wiring is represented by a typed CausalToolComposition, not arbitrary spec or handler maps.
- Health validation uses a local import at the registry boundary to avoid a module initialization cycle while preserving the existing ToolHealth ownership.
- Technical failures produce gaps and auditable error data. They never become event_absent.
- Phase 1 still performs one handler call per invocation and does not own retries, deadlines, durable terminals, or QueryTrace persistence.
- User-provided .superpowers/sdd/phase1-review-findings.md and .superpowers/sdd/review-7b5db1c..f39a00a.diff were read but intentionally not included in the implementation commit.

## Residual Concerns

- The default production composition intentionally uses typed fail-closed adapters until deployment supplies concrete provider facades. Deployment wiring must inject the real facades and health versions together.
- Provider behavior is covered with deterministic contract doubles. No live VLM, Milvus, OCR, ASR, or audio endpoint was available for this repair wave.
- Health snapshot data is present in the pool, outcome, provenance, and observation. Durable QueryTrace persistence remains Phase 4A ownership under the frozen Batch 2 interface document.
