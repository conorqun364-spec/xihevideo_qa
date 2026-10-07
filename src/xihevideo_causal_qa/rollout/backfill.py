from itertools import islice

from xihevideo_causal_qa.rollout.dual_write import build_shadow_revision


def backfill_revisions(runner, revisions, policy_digest, builder, *, limit=100):
    """Bounded offline backfill; repeated build IDs reuse durable shadow outcomes."""
    if type(limit) is not int or limit < 1:
        raise ValueError("backfill limit must be a positive integer")
    return tuple(build_shadow_revision(runner, old, build_id, policy_digest,
                                      lambda workspace, old=old: builder(old, workspace))
                 for old, build_id in islice(revisions, limit))
