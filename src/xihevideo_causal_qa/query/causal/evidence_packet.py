"""Audit projection of the existing typed causal packet; no new fact authority."""
from xihevideo_causal_qa.contracts import freeze_value


def packet_audit(packet, anchor, plan, gaps=()):
    rows = tuple(row for direction in ('before', 'target', 'after') for row in getattr(packet, direction))
    edges = tuple({'evidence_ref': row['evidence_ref'], 'target_occurrence_id': anchor.occurrence_id,
        'direction': direction, 'relation': 'precedes' if direction == 'before' else 'follows' if direction == 'after' else 'overlaps'}
        for direction in ('before', 'target', 'after') for row in getattr(packet, direction)
        if row.get('evidence_ref') in packet.evidence_refs)
    # An alignment is recorded only when both modalities cite the same explicit
    # alignment identity. Temporal proximity alone does not assert alignment.
    aligned = {}
    for row in rows:
        key = row.get('alignment_ref')
        if key and row.get('modality') in ('audio', 'visual'):
            aligned.setdefault(key, {}).setdefault(row['modality'], []).append(row['evidence_ref'])
    return freeze_value({
        'packet': packet, 'target_occurrence': anchor,
        'candidate_causes': tuple(row for row in packet.before if row.get('relation') in ('mechanism', 'reported', 'explanation')),
        'temporal_edges': edges,
        'mechanism_evidence': tuple(row for row in rows if row.get('relation') == 'mechanism'),
        'audio_visual_alignment': tuple({'alignment_ref': key, **value} for key, value in aligned.items() if set(value) == {'audio', 'visual'}),
        'alternatives': tuple(row for row in rows if row.get('relation') == 'alternative'),
        'missing_evidence': tuple(dict.fromkeys((*packet.gaps, *gaps))),
        'search_order': tuple(step.direction for step in plan.steps),
        'modality_coverage': {direction: tuple(sorted({str(row['modality']) for row in getattr(packet, direction) if row.get('modality')})) for direction in ('before', 'target', 'after')},
    })
