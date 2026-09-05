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

    assert not re.search(r"000\d_[a-z0-9_]+\.sql", phase1)
    assert "storage\\media_repository.py" in phase3a
    assert "migrations\\0002_media_timeline.sql" in phase3a
    assert "runtime\\repository.py" in phase4a
    assert "migrations\\0003_agent_runtime.sql" in phase4a
    assert "storage\\media_repository.py`、`0002_media_timeline.sql`" in phase4a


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
