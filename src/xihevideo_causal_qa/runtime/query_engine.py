"""Runtime adapter between the causal phase controller and tool executor.

The query engine is deliberately small.  It owns the boundary at which a
model-proposed action becomes a durable runtime step, while the causal
controller remains the authority for phase transitions and answer gates.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from typing import Any, Mapping

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.query.causal.contracts import (
    CausalPhase,
    CausalTransitionController,
    QuerySnapshot,
    TransitionState,
    validate_phase_transition,
)
from xihevideo_causal_qa.runtime.definitions import AgentDefinition
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.runtime.tool_executor import (
    ToolExecutionResult,
    ToolExecutor,
    _metadata_for,
)
from xihevideo_causal_qa.runtime.transcript import TranscriptStore
from xihevideo_causal_qa.services.revision_contracts import (
    ScopeContext,
    validate_revision_scope,
)


_CONTROLLER_ONLY_ACTIONS = frozenset(
    {
        "query_only_fallback",
        "sufficiency_decision",
        "sufficiency_decision_once",
        "answer_compose",
        "final_answer",
    }
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value.strip()


def _mapping(name: str, value: object) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a mapping",
            details={"field": name},
        )
    return value


@dataclass(frozen=True, slots=True)
class _StepBinding:
    """The immutable controller decision associated with one runtime step."""

    run_id: str
    state_id: str
    action: str
    tool_name: str
    phase: CausalPhase
    phase_id: str
    next_state_id: str


class QueryEngine:
    """Execute one externally proposed causal step under runtime policy."""

    def __init__(
        self,
        repository: Any,
        facade_invoker: Any | None = None,
        *,
        artifact_store: Any | None = None,
        controller: CausalTransitionController,
        definition: AgentDefinition,
        tool_executor: ToolExecutor | None = None,
        snapshot: QuerySnapshot | None = None,
        trace_id: str | None = None,
        clock: Any | None = None,
        max_retries: int = 1,
    ) -> None:
        if not isinstance(controller, CausalTransitionController):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "QueryEngine requires a CausalTransitionController",
            )
        if not isinstance(definition, AgentDefinition):
            raise ContractError(
                ErrorCode.DEFINITION_INVALID,
                "QueryEngine requires an approved AgentDefinition",
            )
        if snapshot is not None and not isinstance(snapshot, QuerySnapshot):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "QueryEngine snapshot must be a QuerySnapshot",
            )
        resolved_clock = clock or getattr(repository, "_clock", _utc_now)
        if tool_executor is None:
            if facade_invoker is None or artifact_store is None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "QueryEngine requires a FacadeInvoker and artifact store",
                )
            tool_executor = ToolExecutor(
                repository,
                facade_invoker,
                artifact_store=artifact_store,
                snapshot=snapshot,
                trace_id=trace_id,
                clock=resolved_clock,
                max_retries=max_retries,
            )
        elif not isinstance(tool_executor, ToolExecutor):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "tool_executor must be a ToolExecutor",
            )

        self.repository = repository
        self.controller = controller
        self.definition = definition
        self.tool_executor = tool_executor
        self.clock = resolved_clock
        self._snapshot_override = snapshot
        self._trace_id_override = trace_id
        self._bindings: dict[str, _StepBinding] = {}
        self._last_state: TransitionState | None = None

    @property
    def snapshot(self) -> QuerySnapshot:
        """Return the immutable snapshot owned by the controller."""

        snapshot = self._snapshot_override or getattr(self.controller, "_snapshot", None)
        if not isinstance(snapshot, QuerySnapshot):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "QueryEngine controller does not expose a QuerySnapshot",
            )
        return snapshot

    @property
    def last_state(self) -> TransitionState | None:
        return self._last_state

    def execute_step(
        self,
        *,
        run_id: str,
        state: TransitionState | None = None,
        action: str | None = None,
        tool_name: str,
        input_payload: Mapping[str, Any],
        trace_id: str | None = None,
        scope: ScopeContext | None = None,
        idempotency_key: str | None = None,
        phase_id: str | None = None,
        budget_ceiling: Mapping[str, int | float] | None = None,
        projection_budget: Mapping[str, Any] | None = None,
        cancellation_token: Any | None = None,
        resource_class: str | None = None,
        resource_id: str | None = None,
        lease_id: str | None = None,
    ) -> ToolExecutionResult:
        """Validate and execute exactly one model-proposed causal action.

        ``action`` is the controller transition requested by the model.  The
        actual facade call is bound to the transition's *next* phase.  The
        controller-owned actions are never sent to the facade.
        """
        resolved_run_id: str | None = None
        resolved_action: str | None = None
        payload: Mapping[str, Any] = (
            input_payload if isinstance(input_payload, Mapping) else {}
        )
        run: Any | None = None
        current_state: TransitionState | None = state
        phase_for_rejection = self._state_phase(state)
        phase_id_for_rejection = self._state_id(state)
        try:
            resolved_run_id = _text("run_id", run_id)
            resolved_action = _text("action", action)
            payload = _mapping("input_payload", input_payload)
            current_state = (
                state if state is not None else self.controller.initial_state()
            )
            phase_for_rejection = self._state_phase(current_state)
            phase_id_for_rejection = self._state_id(current_state)
            run = self._load_and_validate_run(resolved_run_id, trace_id, scope)
            snapshot = self.snapshot
            self._validate_state(
                current_state,
                run_id=resolved_run_id,
                snapshot=snapshot,
            )
            metadata = _metadata_for(tool_name)
            canonical_name = metadata.canonical_name
            static_decision = validate_phase_transition(
                current_state.current_phase,
                resolved_action,
            )
            target_phase = static_decision.next_phase
            phase_for_rejection = (
                target_phase or current_state.current_phase
            )
            phase_id_for_rejection = current_state.state_id

            # A terminal persisted step is restored before asking the mutable
            # controller to consume its state a second time.
            expected_next_state_id = (
                self._expected_next_state_id(
                    current_state,
                    resolved_action,
                    target_phase,
                )
                if target_phase is not None
                else None
            )
            replayed = self._restore_reentrant_step(
                run_id=resolved_run_id,
                state=current_state,
                action=resolved_action,
                canonical_name=canonical_name,
                target_phase=target_phase,
                expected_next_state_id=expected_next_state_id,
                input_payload=payload,
                idempotency_key=idempotency_key,
            )
            if replayed is not None:
                self._last_state = (
                    self._registered_state(expected_next_state_id) or current_state
                )
                return replayed

            if not static_decision.allowed or target_phase is None:
                decision = self.controller.apply_model_action(
                    current_state,
                    resolved_action,
                )
                error_code = decision.error_code or ErrorCode.INVALID_PHASE_TRANSITION
                raise ContractError(error_code, decision.reason)

            if canonical_name in self.definition.disallowed_tools:
                raise ContractError(
                    ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE,
                    "tool is explicitly disallowed by the AgentDefinition",
                    details={"tool_name": canonical_name},
                )
            if canonical_name not in self.definition.tools:
                raise ContractError(
                    ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE,
                    "tool is not granted by the AgentDefinition",
                    details={"tool_name": canonical_name},
                )
            if target_phase not in self.definition.allowed_phases:
                raise ContractError(
                    ErrorCode.INVALID_PHASE_TRANSITION,
                    "target phase is not granted by the AgentDefinition",
                    details={"phase": target_phase.value},
                )
            if target_phase not in metadata.allowed_phases:
                raise ContractError(
                    ErrorCode.INVALID_PHASE_TRANSITION,
                    "tool is not allowed in the controller target phase",
                    details={
                        "tool_name": canonical_name,
                        "phase": target_phase.value,
                    },
                )
            if resolved_action in _CONTROLLER_ONLY_ACTIONS:
                # Keep this explicit even if the phase matrix changes.  It is
                # a defense-in-depth boundary against facade shortcuts.
                raise ContractError(
                    ErrorCode.INVALID_PHASE_TRANSITION,
                    "controller-owned action cannot invoke a facade tool",
                )
            next_state = self._preview_controller_transition(
                current_state,
                resolved_action,
                target_phase,
            )
            resolved_phase_id = _text(
                "phase_id",
                phase_id or next_state.state_id,
            )
            if resolved_phase_id != next_state.state_id:
                raise ContractError(
                    ErrorCode.CAS_CONFLICT,
                    "phase_id must identify the controller-issued next state",
                )

            result = self.tool_executor.execute(
                run_id=resolved_run_id,
                phase=target_phase,
                phase_id=resolved_phase_id,
                tool_name=canonical_name,
                input_payload=payload,
                trace_id=run.trace_id,
                idempotency_key=idempotency_key,
                budget_ceiling=budget_ceiling,
                projection_budget=projection_budget,
                cancellation_token=cancellation_token,
                resource_class=resource_class,
                resource_id=resource_id,
                lease_id=lease_id,
            )

            # A provider retryable/terminal result is an observation of an
            # attempted action, not a committed controller transition.  Keep
            # the current state available so the same logical step can be
            # retried without consuming the one-shot controller state.
            if result.attempt.status is not ExecutionStatus.SUCCEEDED:
                self._last_state = current_state
                self._append_observation_reference(
                    run=run,
                    state=current_state,
                    next_state=next_state,
                    action=resolved_action,
                    result=result,
                    transition_committed=False,
                )
                return result

            decision = self.controller.apply_model_action(
                current_state,
                resolved_action,
            )
            if not decision.allowed or decision.next_state is None:
                raise ContractError(
                    decision.error_code or ErrorCode.INVALID_PHASE_TRANSITION,
                    decision.reason,
                )
            if decision.next_state.state_id != next_state.state_id:
                raise ContractError(
                    ErrorCode.CAS_CONFLICT,
                    "controller transition changed between preview and commit",
                )
            next_state = decision.next_state
            self._bindings[result.attempt.idempotency_key or result.attempt.attempt_id] = _StepBinding(
                run_id=resolved_run_id,
                state_id=current_state.state_id,
                action=resolved_action,
                tool_name=canonical_name,
                phase=target_phase,
                phase_id=resolved_phase_id,
                next_state_id=next_state.state_id,
            )
            self._last_state = next_state
            self._append_observation_reference(
                run=run,
                state=current_state,
                next_state=next_state,
                action=resolved_action,
                result=result,
                transition_committed=True,
            )
            return result
        except ContractError as exc:
            if run is None and resolved_run_id is not None:
                try:
                    run = self.repository.get_run(resolved_run_id)
                except ContractError:
                    run = None
            # ToolExecutor owns the attempt terminal when it has started an
            # external call.  This rejection path is only for checks performed
            # before that boundary, so it remains safe to record a rejection.
            if run is not None and resolved_run_id is not None:
                if not self._has_terminal_attempt_for_input(
                    resolved_run_id,
                    tool_name,
                    payload,
                    idempotency_key,
                ):
                    self._record_rejection(
                        run_id=resolved_run_id,
                        phase=phase_for_rejection,
                        phase_id=phase_id_for_rejection,
                        tool_name=tool_name,
                        input_payload=payload,
                        error_code=exc.code,
                        reason_code=exc.code.value,
                        trace_id=run.trace_id,
                        idempotency_key=idempotency_key,
                    )
            raise

    execute = execute_step

    def run_query(self, request=None, context=None, *, config=None, rollout_context=None, ports=None):
        """Run the unified code-gated workflow using this engine's executor/ledger."""
        from xihevideo_causal_qa.query.workflow import run_query
        return run_query(self, request, context, config=config, rollout_context=rollout_context, ports=ports)

    def replay_query_trace(self, trace_id, mode="read_only"):
        from xihevideo_causal_qa.runtime.supervisor import RuntimeSupervisor
        run = self.repository.get_run(self.snapshot.run_id)
        if trace_id != run.trace_id:
            raise ContractError(ErrorCode.CAS_CONFLICT, "trace does not belong to this query")
        return RuntimeSupervisor(self.repository, artifact_store=self.tool_executor.artifact_store).replay_run(run.run_id, mode)

    def _load_and_validate_run(
        self,
        run_id: str,
        trace_id: str | None,
        scope: ScopeContext | None,
    ) -> Any:
        run = self.repository.get_run(run_id)
        snapshot = self.snapshot
        if run.query_snapshot_id != snapshot.query_snapshot_id:
            raise ContractError(
                ErrorCode.REVISION_MISMATCH,
                "AgentRun and controller use different query snapshots",
            )
        if run.query_snapshot_digest != snapshot.digest():
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "persisted query snapshot digest does not match the controller",
            )
        if run.scope_digest != snapshot.scope.digest():
            raise ContractError(
                ErrorCode.REVISION_MISMATCH,
                "AgentRun scope does not match the controller snapshot",
            )
        controller_trace = getattr(self.controller, "_trace_id", run.trace_id)
        if controller_trace != run.trace_id:
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "controller trace_id does not match its AgentRun",
            )
        if trace_id is not None and trace_id != run.trace_id:
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "trace_id override does not match its AgentRun",
            )
        if self._trace_id_override is not None and self._trace_id_override != run.trace_id:
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "QueryEngine trace_id does not match its AgentRun",
            )
        self._validate_definition_binding(run)
        validate_revision_scope(snapshot.scope, self.definition.scope)
        if scope is not None:
            if not isinstance(scope, ScopeContext):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "scope must be a typed ScopeContext",
                )
            validate_revision_scope(snapshot.scope, scope)
        return run

    def _validate_definition_binding(self, run: Any) -> None:
        """Ensure an execution definition cannot exceed the persisted grant.

        A QueryEngine may run a narrower child/step definition than the one
        persisted on the run.  Requiring an identical hash would reject that
        legitimate case, while accepting any definition would permit a caller
        to smuggle in tools or resources that were never granted to the run.
        """

        if run.definition_hash == self.definition.definition_hash:
            return
        connection = getattr(self.repository, "connection", None)
        if connection is None:
            raise ContractError(
                ErrorCode.DEFINITION_INVALID,
                "AgentRun definition cannot be verified by this repository",
            )
        row = connection.execute(
            "SELECT definition_json FROM agent_definitions WHERE definition_hash = ?",
            (run.definition_hash,),
        ).fetchone()
        if row is None:
            raise ContractError(
                ErrorCode.DEFINITION_INVALID,
                "persisted AgentRun definition is missing",
                details={"definition_hash": run.definition_hash},
            )
        raw = row["definition_json"] if isinstance(row, Mapping) else row[0]
        try:
            persisted = AgentDefinition.from_mapping(json.loads(raw))
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ContractError(
                ErrorCode.DEFINITION_INVALID,
                "persisted AgentRun definition is invalid",
                details={"definition_hash": run.definition_hash},
            ) from exc

        if persisted.permission_policy_id != self.definition.permission_policy_id:
            raise ContractError(
                ErrorCode.DEFINITION_INVALID,
                "execution definition changes the persisted permission policy",
            )
        validate_revision_scope(persisted.scope, self.definition.scope)
        if not set(self.definition.tools).issubset(persisted.tools):
            raise ContractError(
                ErrorCode.DEFINITION_INVALID,
                "execution definition exceeds the persisted tool grant",
            )
        if not set(persisted.disallowed_tools).issubset(self.definition.disallowed_tools):
            raise ContractError(
                ErrorCode.DEFINITION_INVALID,
                "execution definition removes a persisted tool restriction",
            )
        if not set(self.definition.allowed_roles).issubset(persisted.allowed_roles):
            raise ContractError(
                ErrorCode.DEFINITION_INVALID,
                "execution definition exceeds the persisted role grant",
            )
        if not set(self.definition.allowed_phases).issubset(persisted.allowed_phases):
            raise ContractError(
                ErrorCode.DEFINITION_INVALID,
                "execution definition exceeds the persisted phase grant",
            )
        for resource, limit in self.definition.resource_budget.items():
            if limit > persisted.resource_budget.get(resource, 0):
                raise ContractError(
                    ErrorCode.DEFINITION_INVALID,
                    "execution definition exceeds the persisted resource budget",
                    details={"resource": resource},
                )
        for name in ("max_turns", "max_depth", "timeout_ms", "token_budget"):
            if getattr(self.definition, name) > getattr(persisted, name):
                raise ContractError(
                    ErrorCode.DEFINITION_INVALID,
                    "execution definition exceeds the persisted execution limit",
                    details={"field": name},
                )
        if self.definition.can_spawn_child and not persisted.can_spawn_child:
            raise ContractError(
                ErrorCode.DEFINITION_INVALID,
                "execution definition enables child spawning that the run forbids",
            )

    def _expected_next_state_id(
        self,
        state: TransitionState,
        action: str,
        target_phase: CausalPhase,
    ) -> str | None:
        """Calculate the controller-issued next-state identity without consuming state."""

        next_state = getattr(self.controller, "_next_state", None)
        if not callable(next_state):
            return None
        return next_state(state, action, target_phase).state_id

    def _preview_controller_transition(
        self,
        state: TransitionState,
        action: str,
        target_phase: CausalPhase,
    ) -> TransitionState:
        """Build the next state without consuming the current state."""

        state_rejection = getattr(self.controller, "_state_rejection", None)
        if callable(state_rejection):
            rejection = state_rejection(state, action)
            if rejection is not None:
                raise ContractError(
                    rejection.error_code or ErrorCode.INVALID_PHASE_TRANSITION,
                    rejection.reason,
                )
        next_state = getattr(self.controller, "_next_state", None)
        if not callable(next_state):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "controller cannot preview a transition state",
            )
        candidate = next_state(state, action, target_phase)
        if not isinstance(candidate, TransitionState):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "controller preview did not return a TransitionState",
            )
        return candidate

    def _registered_state(self, state_id: str | None) -> TransitionState | None:
        if state_id is None:
            return None
        states = getattr(self.controller, "_states", None)
        if not isinstance(states, Mapping):
            return None
        candidate = states.get(state_id)
        return candidate if isinstance(candidate, TransitionState) else None

    @staticmethod
    def _state_phase(state: object) -> CausalPhase:
        if isinstance(state, TransitionState):
            return state.current_phase
        return CausalPhase.INTENT_READY

    @staticmethod
    def _state_id(state: object) -> str:
        if isinstance(state, TransitionState):
            return state.state_id
        return f"rejected-state-{sha256_digest(repr(state)).split(':', 1)[1][:24]}"

    @staticmethod
    def _validate_state(
        state: object,
        *,
        run_id: str,
        snapshot: QuerySnapshot,
    ) -> None:
        if not isinstance(state, TransitionState):
            raise ContractError(
                ErrorCode.INVALID_PHASE_TRANSITION,
                "model action requires a controller-issued TransitionState",
            )
        if state.run_id != run_id or state.query_snapshot_id != snapshot.query_snapshot_id:
            raise ContractError(
                ErrorCode.REVISION_MISMATCH,
                "transition state is bound to another run or query snapshot",
            )
        if state.scope != snapshot.scope:
            raise ContractError(
                ErrorCode.REVISION_MISMATCH,
                "transition state scope does not match the query snapshot",
            )
        if (
            state.base_index_revision != snapshot.base_index_revision
            or state.index_generations != snapshot.index_generations
        ):
            raise ContractError(
                ErrorCode.REVISION_MISMATCH,
                "transition state index identity does not match the query snapshot",
            )

    def _restore_reentrant_step(
        self,
        *,
        run_id: str,
        state: TransitionState,
        action: str,
        canonical_name: str,
        target_phase: CausalPhase | None,
        expected_next_state_id: str | None,
        input_payload: Mapping[str, Any],
        idempotency_key: str | None,
    ) -> ToolExecutionResult | None:
        if target_phase is None or action in _CONTROLLER_ONLY_ACTIONS:
            return None
        digest = sha256_digest(input_payload)
        key = idempotency_key
        if key is None:
            key = self.tool_executor._derived_idempotency_key(
                run_id,
                canonical_name,
                target_phase,
                digest,
                self.snapshot,
            )
        attempts = [
            attempt
            for attempt in self.repository.list_attempts(run_id=run_id)
            if attempt.idempotency_key == key
        ]
        if not attempts:
            return None
        if any(
            attempt.tool_name != canonical_name or attempt.input_digest != digest
            for attempt in attempts
        ):
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "idempotency key aliases different immutable step input",
                details={"idempotency_key": key},
            )
        latest = max(attempts, key=lambda item: (item.retry_count, item.created_at))
        if latest.phase is not target_phase or (
            expected_next_state_id is not None
            and latest.phase_id != expected_next_state_id
        ):
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "idempotency key is bound to a different controller transition",
                details={"idempotency_key": key},
            )
        if not latest.is_terminal:
            return None
        return self.tool_executor.replay_if_complete(
            run_id=run_id,
            tool_name=canonical_name,
            input_payload=input_payload,
            idempotency_key=key,
        )

    def _has_terminal_attempt_for_input(
        self,
        run_id: str,
        tool_name: str,
        input_payload: Mapping[str, Any],
        idempotency_key: str | None,
    ) -> bool:
        if idempotency_key is None:
            return False
        try:
            canonical_name = _metadata_for(tool_name).canonical_name
        except ContractError:
            canonical_name = tool_name
        digest = sha256_digest(input_payload)
        return any(
            attempt.idempotency_key == idempotency_key
            and attempt.tool_name == canonical_name
            and attempt.input_digest == digest
            and attempt.is_terminal
            for attempt in self.repository.list_attempts(run_id=run_id)
        )

    def _record_rejection(
        self,
        *,
        run_id: str,
        phase: CausalPhase,
        phase_id: str,
        tool_name: str,
        input_payload: Mapping[str, Any],
        error_code: ErrorCode,
        reason_code: str,
        trace_id: str | None,
        idempotency_key: str | None,
    ) -> None:
        try:
            self.tool_executor.record_rejection(
                run_id=run_id,
                phase=phase,
                phase_id=phase_id,
                tool_name=tool_name,
                input_payload=input_payload,
                error_code=error_code,
                reason_code=reason_code,
                trace_id=trace_id,
                idempotency_key=idempotency_key,
            )
            self._append_rejection_reference(
                run_id=run_id,
                phase=phase,
                phase_id=phase_id,
                tool_name=tool_name,
                error_code=error_code,
                input_payload=input_payload,
            )
        except (ContractError, KeyError, TypeError, ValueError):
            # Preserve the original policy error.  The runtime cannot turn a
            # malformed rejection record into an apparent successful action.
            return

    def _append_observation_reference(
        self,
        *,
        run: Any,
        state: TransitionState,
        next_state: TransitionState,
        action: str,
        result: ToolExecutionResult,
        transition_committed: bool,
    ) -> None:
        next_state_id = next_state.state_id if transition_committed else None
        decision_id = next_state.state_id if transition_committed else state.state_id
        payload = {
            "action": action,
            "state_id": state.state_id,
            "next_state_id": next_state_id,
            "transition_committed": transition_committed,
            "tool_name": result.tool_call.tool_name,
            "attempt_id": result.attempt.attempt_id,
            "observation_status": result.model_observation.status.value,
            "projection_content_digest": result.model_observation.content_digest,
            "artifact_ref": result.artifact_ref.artifact_id,
        }
        TranscriptStore(self.repository, run_id=run.run_id, trace_id=run.trace_id).append_decision(
            run.trace_id,
            {
                "entry_kind": "observation_ref",
                "phase": result.tool_call.phase,
                "phase_id": result.tool_call.phase_id,
                "decision_id": decision_id,
                "tool_call_id": result.tool_call.tool_call_id,
                "attempt_id": result.attempt.attempt_id,
                "artifact_id": result.artifact_ref.artifact_id,
                "content_digest": result.model_observation.content_digest,
                "projection_version": result.model_observation.projection_version,
                "redaction_version": result.model_observation.redaction_version,
                "coverage_gaps": tuple(
                    result.model_observation.payload.get("coverage_gaps", ())
                    if isinstance(result.model_observation.payload, Mapping)
                    else ()
                ),
                "payload": payload,
                "provenance": (
                    f"runtime:query-engine:{action}",
                    f"transition_state:{decision_id}",
                ),
                "created_at": self.clock(),
            },
        )

    def _append_rejection_reference(
        self,
        *,
        run_id: str,
        phase: CausalPhase,
        phase_id: str,
        tool_name: str,
        error_code: ErrorCode,
        input_payload: Mapping[str, Any],
    ) -> None:
        run = self.repository.get_run(run_id)
        TranscriptStore(self.repository, run_id=run_id, trace_id=run.trace_id).append_decision(
            run.trace_id,
            {
                "entry_kind": "rejection",
                "phase": phase,
                "phase_id": phase_id,
                "content_digest": sha256_digest(
                    {
                        "tool_name": tool_name,
                        "input_digest": sha256_digest(input_payload),
                        "error_code": error_code.value,
                    }
                ),
                "payload": {
                    "tool_name": tool_name,
                    "input_digest": sha256_digest(input_payload),
                    "error_code": error_code.value,
                },
                "error_code": error_code,
                "provenance": ("runtime:query-engine:rejection",),
                "coverage_gaps": (),
                "created_at": self.clock(),
            },
        )


__all__ = ["QueryEngine"]
