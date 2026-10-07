from __future__ import annotations

from dataclasses import replace

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.services.index_manifest_contracts import (
    BaseIndexRevision, BaseIndexStatus, IndexManifestAuthority, IndexManifestStatus, IndexPublishStatus,
)


def candidate_revision(generations, predecessor):
    first = generations[0]
    if len({g.generation_id for g in generations}) != len(generations) or len({g.contract.channel for g in generations}) != len(generations):
        raise ValueError('duplicate generation or channel')
    if any(g.scope != first.scope or g.base_index_revision != first.base_index_revision for g in generations):
        raise ValueError('generation revision mismatch')
    return BaseIndexRevision(first.base_index_revision, first.scope,
        tuple('manifest-' + g.generation_id for g in generations), tuple(g.generation_id for g in generations),
        sha256_digest(tuple(g.evidence_ids for g in generations)), sha256_digest(generations),
        BaseIndexStatus.STAGED, predecessor, ('phase3d:publisher',))


def issue_validated_authority(root, candidate, validated, current=None):
    """Use the existing Phase 0 manifest issuer, including its identity-bound receipts."""
    authority = IndexManifestAuthority(f'{root.root_id}:index:{candidate.base_index_revision}',
        active_revisions=(current,) if current else ())
    manifests, snapshots, receipts = {}, {}, []
    for manifest, snapshot, records, entries in validated:
        receipt = authority.validate_manifest_integrity(manifest, records, entries, snapshot)
        manifests[manifest.manifest_id] = manifest
        snapshots[manifest.manifest_id] = snapshot
        receipts.append(receipt)
    result = authority.compare_and_swap_active_index(current, current.base_index_revision if current else None,
        candidate, tuple(receipts), manifests=manifests, snapshots=snapshots)
    if not result.published:
        raise ValueError('authority rejected index publication')
    active_manifests = tuple(replace(m, status=IndexManifestStatus.READY,
        publish_status=IndexPublishStatus.ACTIVE, published_at=m.validated_at) for m in manifests.values())
    return authority, result.active_revision, active_manifests
