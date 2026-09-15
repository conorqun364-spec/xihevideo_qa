from __future__ import annotations

from dataclasses import replace

from xihevideo_causal_qa.events.observation import ActionPhase

from tests.events.test_observation_contracts import make_observation


def occurrence_observation(
    observation_id: str,
    *,
    start_ms: int = 10_000,
    end_ms: int = 11_000,
    subject_refs: tuple[str, ...] = ("vehicle-1",),
    track_refs: tuple[str, ...] = ("track-1",),
    object_refs: tuple[str, ...] = (),
    phase: ActionPhase = ActionPhase.ONGOING,
    provenance: tuple[str, ...] = (),
):
    base = make_observation()
    return replace(
        base,
        observation_id=observation_id,
        processing_shard_id=f"shard-{observation_id}",
        analysis_window_id=f"window-{observation_id}",
        local_start_ms=max(0, start_ms - 10_000),
        local_end_ms=max(1, end_ms - 10_000),
        global_start_ms=start_ms,
        global_end_ms=end_ms,
        subject_refs=subject_refs,
        track_refs=track_refs,
        object_refs=object_refs,
        action_phase=phase,
        idempotency_key=f"key-{observation_id}",
        provenance=tuple((*base.provenance, *provenance)),
    )
