"""Code-owned Phase 2 decisions over the existing one-shot controller."""
from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.query.causal.contracts import (
    AnswerEnvelope, AnswerStatus, CausalPhase, CausalTransitionController, SufficiencyReceipt,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


class CausalPhaseController(CausalTransitionController):
    def advance(self, state, action):
        decision = self.apply_model_action(state, action)
        if not decision.allowed:
            raise ContractError(decision.error_code, decision.reason)
        return decision.next_state

    def unresolved(self, state, *, reason, gaps, now, answer_text=None):
        from xihevideo_causal_qa.query.causal.answer_renderer import unresolved_text
        rejection = self._state_rejection(state, 'unresolved')
        if rejection:
            raise ContractError(rejection.error_code, rejection.reason)
        terminal = self._commit_transition(state, 'unresolved', CausalPhase.UNRESOLVED).next_state
        snapshot = self._snapshot
        receipt = SufficiencyReceipt._create(
            controller_id=self._controller_id, query_snapshot_id=snapshot.query_snapshot_id,
            run_id=snapshot.run_id, trace_id=self._trace_id, scope=snapshot.scope,
            base_index_revision=snapshot.base_index_revision, index_generations=snapshot.index_generations,
            transition_state_id=terminal.state_id, decision_phase=CausalPhase.SUFFICIENCY_DECISION,
            passed=False, reason_code=reason, evidence_refs=(), claim_audit_digest=sha256_digest(()),
            final_gate_digest=sha256_digest((reason, gaps)), decided_at=now, provenance=self._provenance,
        )
        self._receipts[receipt.receipt_id] = receipt
        answer = AnswerEnvelope._issue(
            controller_id=self._controller_id, query_snapshot_id=snapshot.query_snapshot_id,
            run_id=snapshot.run_id, trace_id=self._trace_id, transition_state_id=terminal.state_id,
            answer_status=AnswerStatus.UNRESOLVED, occurrences=(), scope=snapshot.scope,
            base_index_revision=snapshot.base_index_revision, index_generations=snapshot.index_generations,
            sufficiency_receipt=receipt, provenance=self._provenance, issued_at=now,
            event_absence_proof=None, gaps=tuple(dict.fromkeys(gaps)),
            answer_text=unresolved_text(snapshot, reason=reason) if answer_text is None else answer_text,
        )
        self._consumed_state_ids.add(terminal.state_id)
        self._answer_envelopes[answer.answer_envelope_id] = answer
        return answer
