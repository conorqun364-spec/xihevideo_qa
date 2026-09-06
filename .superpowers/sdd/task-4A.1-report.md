# Phase 4A Task 4A.1 Implementation and Fix Report

Date: 2026-09-06
Worktree: `E:\code\my\_code\xihevideo_causal_qa\.worktrees\phase4a`
Baseline: `7b5db1c5aa66506a5f04b4be07d29d4117d0395c`
Implementation commit: `af79627` (`feat: add versioned agent definition contracts`)
Review-fix commit: `f35779694faa2ab43cf0a3e9bbccd1f99d068ae7` (`fix: tighten agent definition authority`)

## Scope

- Added versioned, hashable, deeply frozen AgentDefinition, permission, scope, budget, and output-kind contracts.
- Added explicit definition resolution, legacy adaptation/compatibility matrix, and parent-child narrowing validation.
- Child agents can only return Observation or EvidenceProposal and cannot publish answers or mutate revision, active index, or confirmed state.
- Unknown or disabled tools, phases, schemas, roles, resource budgets, and legacy drift fail closed; `tools=['*']` is rejected.
- Did not modify `runtime/errors.py`, Phase 0 DTOs, `services/migrations.py`, or legacy repositories.

## Review Fix RED/GREEN Evidence

- Policy constraints: RED `2 failed`; GREEN `2 passed`.
- Complete budget validation: RED `4 failed`; GREEN `4 passed`.
- Legacy matrix: RED `6 failed, 6 passed`; GREEN `12 passed`.
- Deep freeze: RED `1 failed`; GREEN `1 passed`.

## Final Verification

- `uv run pytest tests/runtime/test_agent_definition.py -q` -> `42 passed`.
- `uv run pytest -q` -> `200 passed`.
- `uv run python -m compileall -q src tests/runtime/test_agent_definition.py` -> exit 0.
- `git diff --check` -> exit 0.

## Changed Files

- `src/xihevideo_causal_qa/runtime/definitions.py`
- `src/xihevideo_causal_qa/runtime/__init__.py`
- `tests/runtime/test_agent_definition.py`

## Concern

- The compatibility matrix intentionally matches legacy and disabled tools strictly. Legacy definition drift fails closed and requires an explicit matrix update.

## Second Review RED/GREEN Evidence

Second-review fix subject: `fix: close remaining agent authority gaps`

### Controller-only sufficiency authority

- RED command: `uv run pytest tests/runtime/test_agent_definition.py::test_definition_rejects_controller_only_sufficiency_authority tests/runtime/test_agent_definition.py::test_resolution_rejects_tampered_controller_only_sufficiency_authority tests/runtime/test_agent_definition.py::test_child_validation_rejects_tampered_controller_only_authority -q`
- RED result: `4 failed in 0.23s`; both creation cases and resolution did not raise, and child validation returned `allowed=True`.
- GREEN command: `uv run pytest tests/runtime/test_agent_definition.py::test_definition_rejects_controller_only_sufficiency_authority tests/runtime/test_agent_definition.py::test_resolution_rejects_tampered_controller_only_sufficiency_authority tests/runtime/test_agent_definition.py::test_child_validation_rejects_tampered_controller_only_authority -q`
- GREEN result: `4 passed in 0.10s`.

### Registered spawner depth boundary

- RED command: `uv run pytest tests/runtime/test_agent_definition.py::test_registered_spawner_cannot_resolve_at_effective_max_depth -q`
- RED result: `1 failed in 0.21s`; the registered definition did not raise at the effective maximum depth.
- GREEN command: `uv run pytest tests/runtime/test_agent_definition.py::test_registered_spawner_cannot_resolve_at_effective_max_depth -q`
- GREEN result: `1 passed in 0.07s`.

### Legacy compatibility version

- RED command: `uv run pytest tests/runtime/test_agent_definition.py::test_legacy_adapter_rejects_unknown_compatibility_version -q`
- RED result: `1 failed in 0.24s`; the adapter accepted `legacy-v2`.
- GREEN command: `uv run pytest tests/runtime/test_agent_definition.py::test_legacy_adapter_rejects_unknown_compatibility_version -q`
- GREEN result: `1 passed in 0.08s`.

## Second Review Final Verification

- `uv run pytest tests/runtime/test_agent_definition.py -q` -> `48 passed in 0.13s`.
- `uv run pytest -q` -> `206 passed in 2.50s`.
- `uv run python -m compileall -q src tests/runtime/test_agent_definition.py` -> exit 0 with no output.
- `git diff --check` -> exit 0; Git emitted only expected LF-to-CRLF working-copy warnings.

## Second Review Changed Files

- `src/xihevideo_causal_qa/runtime/definitions.py`
- `src/xihevideo_causal_qa/runtime/__init__.py`
- `tests/runtime/test_agent_definition.py`
- `.superpowers/sdd/task-4A.1-report.md`

## Second Review Concern

- Sufficiency remains available to the Phase 0 controller contract, but is intentionally absent from every Agent-authorizable tool/role set and legacy adaptation result.
