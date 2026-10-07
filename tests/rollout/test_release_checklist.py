from dataclasses import replace
from datetime import datetime, timezone

import pytest

from xihevideo_causal_qa.rollout.release import (
    ReleaseCandidate, ReleaseEvidence, Signoff, REQUIRED_CHECKS, REQUIRED_ROLES,
    validate_release_candidate,
)
from xihevideo_causal_qa.contracts import sha256_digest
from tests.media.test_revision_scope_contract import make_scope

NOW = datetime(2026, 10, 7, tzinfo=timezone.utc)


def candidate():
    evidence = tuple(ReleaseEvidence(name, True, "reports/" + name, sha256_digest(name),
                                     "commit-1", "staging", NOW) for name in REQUIRED_CHECKS)
    return ReleaseCandidate("release-1", "commit-1", "staging", evidence, (),
                            make_scope().digest(), "new")


def approved_candidate():
    c = candidate()
    return replace(c, signoffs=tuple(Signoff(role, role + "-owner", c.content_digest(), NOW)
                                     for role in REQUIRED_ROLES))


def test_missing_evidence_or_signoff_blocks_release():
    c = candidate()
    assert not validate_release_candidate(c, now=NOW).publishable
    approved = replace(c, signoffs=tuple(Signoff(role, role + "-owner", c.content_digest(), NOW)
                                        for role in REQUIRED_ROLES))
    assert validate_release_candidate(approved, now=NOW,
                                      artifact_verifier=lambda ref, digest: True).publishable
    assert not validate_release_candidate(replace(approved, evidence=approved.evidence[:-1]), now=NOW).publishable


def test_signoff_cannot_apply_to_different_code_or_local_only_evidence():
    c = candidate()
    c = replace(c, signoffs=tuple(Signoff(role, "owner", c.content_digest(), NOW) for role in REQUIRED_ROLES))
    assert not validate_release_candidate(replace(c, commit_sha="other"), now=NOW,
                                          artifact_verifier=lambda *args: True).publishable
    local = replace(c, evidence=tuple(replace(e, environment="local") for e in c.evidence))
    assert not validate_release_candidate(local, now=NOW, artifact_verifier=lambda *args: True).publishable


def test_failed_required_check_cannot_be_overridden_by_signoff():
    c = candidate()
    c = replace(c, evidence=(replace(c.evidence[0], passed=False), *c.evidence[1:]))
    c = replace(c, signoffs=tuple(Signoff(role, "owner", c.content_digest(), NOW) for role in REQUIRED_ROLES))
    decision = validate_release_candidate(c, now=NOW, artifact_verifier=lambda *args: True)
    assert not decision.publishable
    assert "failed_check:" + c.evidence[0].check in decision.reasons


@pytest.mark.parametrize("verifier", [None, lambda ref, digest: 1, lambda ref, digest: "verified"])
def test_artifact_verification_requires_explicit_true(verifier):
    decision = validate_release_candidate(approved_candidate(), now=NOW, artifact_verifier=verifier)
    assert not decision.publishable
    assert any("artifact_verif" in reason for reason in decision.reasons)


def test_artifact_verifier_outage_returns_blocked_decision():
    def unavailable(ref, digest):
        raise ConnectionError("private storage credentials")
    decision = validate_release_candidate(approved_candidate(), now=NOW, artifact_verifier=unavailable)
    assert not decision.publishable
    assert "credentials" not in str(decision)


@pytest.mark.parametrize("changes", [{"target_scope_digest": ""}, {"target_generation": ""}])
def test_unbound_candidate_is_blocked_even_when_resigned(changes):
    c = replace(candidate(), **changes)
    c = replace(c, signoffs=tuple(Signoff(role, "owner", c.content_digest(), NOW) for role in REQUIRED_ROLES))
    assert not validate_release_candidate(c, now=NOW, artifact_verifier=lambda *a: True).publishable


@pytest.mark.parametrize("changes", [
    {"target_scope_digest": sha256_digest("other-scope")}, {"target_generation": "other-generation"},
])
def test_signoffs_are_bound_to_scope_and_generation(changes):
    c = replace(approved_candidate(), **changes)
    assert not validate_release_candidate(c, now=NOW, artifact_verifier=lambda *a: True).publishable
