from __future__ import annotations

from typing import Sequence

from xihevideo_causal_qa.events.evidence_families import DedupeResult
from xihevideo_causal_qa.events.observation import ActionObservation
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


class InMemoryOccurrenceRepository:
    """Append-only test repository for observations and dedupe lineage."""

    def __init__(self) -> None:
        self._observations: dict[str, ActionObservation] = {}
        self._duplicate_relations: set[tuple[str, str, str]] = set()

    def append_observations(
        self,
        observations: Sequence[ActionObservation],
    ) -> tuple[ActionObservation, ...]:
        resolved = tuple(observations)
        if any(not isinstance(item, ActionObservation) for item in resolved):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "occurrence repository requires typed action observations",
                details={"field": "observations"},
            )
        for observation in resolved:
            existing = self._observations.get(observation.observation_id)
            if existing is not None and existing.digest() != observation.digest():
                raise ContractError(
                    ErrorCode.CAS_CONFLICT,
                    "observation identity already refers to different immutable data",
                    details={
                        "observation_id": observation.observation_id,
                        "reason_code": "observation_idempotency_conflict",
                    },
                )
            self._observations.setdefault(observation.observation_id, observation)
        return resolved

    def get_observation(self, observation_id: str) -> ActionObservation:
        try:
            return self._observations[observation_id]
        except KeyError as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "action observation does not exist",
                details={"observation_id": observation_id},
            ) from exc

    def persist_duplicate_members(self, result: DedupeResult) -> None:
        if not isinstance(result, DedupeResult):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "duplicate member persistence requires a typed dedupe result",
                details={"field": "result"},
            )
        missing = tuple(
            observation_id
            for observation_id in result.preserved_observation_ids
            if observation_id not in self._observations
        )
        if missing:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "dedupe lineage references observations that were not appended",
                details={"missing_observation_ids": missing},
            )
        for group in result.duplicate_groups:
            for member_id in group.member_observation_ids:
                self._duplicate_relations.add(
                    (
                        result.dedupe_result_id,
                        group.canonical_observation_id,
                        member_id,
                    )
                )

    def list_duplicate_members(self, canonical_observation_id: str) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    member_id
                    for _, canonical_id, member_id in self._duplicate_relations
                    if canonical_id == canonical_observation_id
                }
            )
        )

    @property
    def observation_count(self) -> int:
        return len(self._observations)

    @property
    def duplicate_relation_count(self) -> int:
        return len(self._duplicate_relations)


__all__ = ["InMemoryOccurrenceRepository"]
