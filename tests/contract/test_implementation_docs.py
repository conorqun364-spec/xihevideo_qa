from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PLANS = ROOT / "docs" / "superpowers" / "plans"
PHASES = PLANS / "phases"


MIGRATION_OWNERS = {
    "0001_contract_baseline.sql": "Phase 0",
    "0002_media_timeline.sql": "Phase 3A",
    "0003_agent_runtime.sql": "Phase 4A",
    "0004_preprocessing.sql": "Phase 3B",
    "0005_occurrences.sql": "Phase 3C",
    "0006_vector_index.sql": "Phase 3D",
    "0007_causal_query.sql": "Phase 2",
    "0008_scheduler.sql": "Phase 4B",
    "0009_rollout.sql": "Phase 5",
}


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _phase_file(marker: str) -> Path:
    matches = list(PHASES.glob(f"*-{marker}-*.md"))
    assert len(matches) == 1, (marker, matches)
    return matches[0]


def _write_paths(text: str) -> set[str]:
    paths: set[str] = set()
    for line in text.splitlines():
        match = re.match(r"\s*-\s*(?:Create|Modify):\s*(.+)", line)
        if match is None:
            continue
        for raw_path in re.findall(r"`([^`]+)`", match.group(1)):
            normalized = raw_path.replace("/", "\\").lower()
            marker = "\\src\\xihevideo_causal_qa\\"
            if marker in normalized:
                normalized = "src\\xihevideo_causal_qa\\" + normalized.split(marker, 1)[1]
            paths.add(normalized)
    return paths


def test_migration_ownership_is_complete_and_unique() -> None:
    text = _read(PLANS / "2026-09-05-xihevideo-causal-qa-migration-ownership.md")

    found = [
        (name, owner.strip())
        for name, owner in re.findall(
            r"`(000\d_[a-z0-9_]+\.sql)`\s*\|\s*(Phase [^|]+)",
            text,
        )
    ]

    assert dict(found) == MIGRATION_OWNERS
    assert len(found) == len({name for name, _ in found})


def test_batch_two_parallel_phases_have_disjoint_write_ownership() -> None:
    phase1 = _read(_phase_file("phase-1"))
    phase3a = _read(_phase_file("phase-3a"))
    phase4a = _read(_phase_file("phase-4a"))

    write_sets = {
        "phase1": _write_paths(phase1),
        "phase3a": _write_paths(phase3a),
        "phase4a": _write_paths(phase4a),
    }

    assert write_sets["phase1"]
    assert write_sets["phase3a"]
    assert write_sets["phase4a"]
    assert write_sets["phase1"].isdisjoint(write_sets["phase3a"])
    assert write_sets["phase1"].isdisjoint(write_sets["phase4a"])
    assert write_sets["phase3a"].isdisjoint(write_sets["phase4a"])

    assert not any("\\migrations\\" in path for path in write_sets["phase1"])
    assert (
        "src\\xihevideo_causal_qa\\migrations\\0002_media_timeline.sql"
        in write_sets["phase3a"]
    )
    assert (
        "src\\xihevideo_causal_qa\\migrations\\0003_agent_runtime.sql"
        in write_sets["phase4a"]
    )
    assert not any("0002_media_timeline.sql" in path for path in write_sets["phase4a"])


def test_batch_two_shared_interfaces_and_execution_ownership_are_frozen() -> None:
    ownership = _read(
        PLANS / "2026-09-05-xihevideo-causal-qa-batch2-interface-ownership.md"
    )
    phase1 = _read(_phase_file("phase-1"))
    phase3a = _read(_phase_file("phase-3a"))
    phase4a = _read(_phase_file("phase-4a"))
    phase0 = _read(_phase_file("phase-0"))

    assert "storage\\artifact_contracts.py" in ownership
    assert "tools\\causal\\invocation_contracts.py" in ownership
    assert "ArtifactRetentionReader" in ownership
    assert "Phase 1 facade invocation" in ownership
    assert "Phase 4A runtime lifecycle" in ownership
    assert "reserve_run_identity → QueryRequest → QuerySnapshot → AgentRun" in ownership
    assert "batch2-phase0-baseline-v1" in ownership
    assert "must never be moved" in ownership

    assert "tools\\causal\\invocation_contracts.py" in phase0
    assert "ArtifactRetentionReader" in phase0

    assert "tools\\causal\\facade_executor.py" in phase1
    assert "tools\\executor.py" not in phase1
    assert "search_temporal_evidence" in phase1
    assert "Create: `src\\xihevideo_causal_qa\\query\\intent_router.py`" in phase1

    assert "MediaRevisionRecord" in phase3a
    assert "immutable_status" not in phase3a
    assert "(tenant_id, organization_id, video_id, source_checksum)" in phase3a
    assert "ProcessingPolicySnapshot.freeze(" not in phase3a
    assert "Modify: `E:\\code\\my\\_code\\xihevideo_causal_qa\\src\\xihevideo_causal_qa\\media\\__init__.py`" in phase3a

    assert "runtime\\tool_executor.py" in phase4a
    assert "reserve_run_identity" in phase4a
    assert "RunRequestDraft" in phase4a
    assert "start_agent_run(request, definition, snapshot)" not in phase4a
    assert "must not reference tables owned by `0002_media_timeline.sql`" in phase4a
    assert "Branch migration gate" in phase4a
    assert "Post-merge migration gate" in phase4a
    assert "does not own artifact byte deletion or GC" in phase4a
    for plan in (phase1, phase3a, phase4a):
        assert "must not modify `runtime\\errors.py`" in plan


def test_phase_plans_do_not_target_reference_repository_for_writes() -> None:
    for path in PHASES.glob("*.md"):
        text = _read(path)
        assert not re.search(
            r"(?:Create|Modify):\s*`E:\\code\\my_code\\(?:XiheVideo|XiHeRAG)",
            text,
        ), path.name


def test_standalone_override_is_present_in_every_phase_plan() -> None:
    phase_plans = [
        path
        for path in PHASES.glob("*.md")
        if not path.name.endswith("phased-implementation-index.md")
    ]

    assert len(phase_plans) == 10
    for path in phase_plans:
        assert "Standalone implementation override" in _read(path), path.name
