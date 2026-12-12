"""Plan bounded, unverified candidates from immutable stored source intervals."""
from __future__ import annotations

from dataclasses import replace
import re

from xihevideo_causal_qa.app.query_providers import audio_question
from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.query.causal.candidate_ranking import QualifiedCandidateSet
from xihevideo_causal_qa.query.intent_router import QuestionKind, asks_first_occurrence, classify_question_kind
from xihevideo_causal_qa.retrieval.contracts import CandidateSpan
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan


def _span_key(value):
    return value.span.start_ms, value.span.end_ms


def _row_key(row):
    return row['start_ms'], row['end_ms']


def _overview(text, kind):
    return kind is QuestionKind.GENERAL and bool(re.search(
        r'\bsummari[sz]e\b|\bsummary\b|\boverview\b|\bwhat\s+is\s+(?:the\s+)?video\s+about\b|'
        r'概括|总结|视频(?:\s|的|主要|大概|总体|都)*(?:讲(?:述|解)?(?:了|的)?(?:是)?\s*什么|'
        r'主要内容|内容(?:是)?\s*什么)', text, re.I))


def _source_rows(evidence, context, *, audio):
    span = context.snapshot.search_span
    result = []
    for key, row in evidence.rows.items():
        usable = (row.get('modality') == 'asr' and key in evidence.verified_transcripts if audio else
                  key in evidence.images and row.get('modality') != 'asr')
        if not usable:
            continue
        if (row.get('id') != key or type(row.get('start_ms')) is not int or
                type(row.get('end_ms')) is not int or row['start_ms'] >= row['end_ms']):
            raise ContractError(ErrorCode.OBSERVATION_INVALID, 'planning source interval is invalid')
        for field, expected in (('video_id', context.scope.video_id),
                                ('source_checksum', context.scope.source_checksum),
                                ('revision_id', context.scope.revision_id),
                                ('timeline_version', context.scope.timeline_version)):
            if field in row and row[field] != expected:
                raise ContractError(ErrorCode.REVISION_MISMATCH, 'planning source belongs to another revision')
        if 'scope' in row and row['scope'] != context.scope:
            raise ContractError(ErrorCode.REVISION_MISMATCH, 'planning source scope mismatch')
        if span.start_ms <= row['start_ms'] < row['end_ms'] <= span.end_ms:
            result.append(row)
    return sorted(result, key=lambda row: (*_row_key(row), row['id']))


def _checkable(candidate, rows):
    if not rows or len(rows) > 8:
        return False
    cursor = candidate.span.start_ms
    for row in rows:
        if row['start_ms'] > cursor:
            return False
        cursor = max(cursor, row['end_ms'])
    return cursor >= candidate.span.end_ms


def _split_candidate(parent, row):
    identity = sha256_digest(dict(parent=parent.candidate_id, evidence_id=row['id'], span=_row_key(row)))
    return replace(parent, candidate_id=f'planned-source-{identity.removeprefix("sha256:")}',
        span=GlobalTimeSpan(*_row_key(row)), coverage_complete=False, truncation_status='partial',
        provenance=tuple(dict.fromkeys((*parent.provenance, 'application:source-candidate-split:v1',
                                      f'parent-candidate:{parent.candidate_id}', f'evidence:{row["id"]}'))))


def _overview_candidate(exemplar, row):
    branch = 'planning:overview'
    source = dict(scope=exemplar.scope, base_index_revision=exemplar.base_index_revision,
        index_generations=exemplar.index_generations, evidence_id=row['id'], artifact_id=row.get('artifact_id'),
        span=_row_key(row), policy='application:overview-selection:v1')
    identity = sha256_digest(source)
    return replace(exemplar, candidate_id=f'planned-overview-{identity.removeprefix("sha256:")}',
        span=GlobalTimeSpan(*_row_key(row)), branch_contract_digests={branch: identity},
        query_raw_scores={branch: 0.}, query_calibrated_scores={branch: 0.}, query_ranks={},
        seed_raw_scores={}, seed_calibrated_scores={}, seed_ranks={}, branch_best_scores={branch: 0.},
        branch_dynamic_thresholds={branch: 0.}, eligibility_refs=(), query_fusion_score=0.,
        seed_rank_vote=0., retrieval_score=0., qualified_count=0, truncation_status='partial',
        coverage_complete=False, provenance=('application:overview-selection:v1',
            'coverage:bounded-overview-sampling', f'evidence:{row["id"]}'))


def _representatives(rows, count, span):
    """Choose original timestamps near evenly spaced full-span targets."""
    if count >= len(rows):
        return rows
    if count <= 0:
        return []
    if count == 1:
        return [rows[0]]
    selected = [rows[0], rows[-1]]
    selected_ids = {rows[0]['id'], rows[-1]['id']}
    for index in range(1, count - 1):
        target = span.start_ms + (span.end_ms - span.start_ms) * index / (count - 1)
        remaining = [row for row in rows if row['id'] not in selected_ids]
        row = min(remaining, key=lambda row: (abs(row['start_ms'] - target), row['start_ms'], row['id']))
        selected.append(row)
        selected_ids.add(row['id'])
    return sorted(selected, key=lambda row: (*_row_key(row), row['id']))


def plan_candidates(candidates, context, evidence, *, limit=8) -> QualifiedCandidateSet:
    """Retain source identity, narrow impossible spans, and diversify overviews.

    Planning grants no inspection or confirmation authority. Derived overview
    entries have zero retrieval scores and no inherited eligibility receipts.
    """
    if type(limit) is not int or not 1 <= limit <= 8:
        raise ValueError('candidate planning limit must be an integer from 1 to 8')
    candidates = tuple(candidates)
    snapshot = context.snapshot
    for candidate in candidates:
        if not isinstance(candidate, CandidateSpan):
            raise ContractError(ErrorCode.CONTRACT_INVALID, 'planning requires typed candidates')
        if (context.scope != snapshot.scope or candidate.scope != context.scope or
                candidate.base_index_revision != snapshot.base_index_revision or
                candidate.index_generations != snapshot.index_generations):
            raise ContractError(ErrorCode.REVISION_MISMATCH, 'planning candidate scope or index mismatch')
        if not (snapshot.search_span.start_ms <= candidate.span.start_ms < candidate.span.end_ms <= snapshot.search_span.end_ms):
            raise ContractError(ErrorCode.TIMELINE_MISMATCH, 'planning candidate exceeds query span')
    if not candidates:
        return QualifiedCandidateSet((), (), 0, ())
    text = snapshot.original_user_query_text
    if asks_first_occurrence(text) or re.search(r'\ball\b|\bevery\b|所有|全部|每次|每一', text, re.I):
        return QualifiedCandidateSet(candidates, (), len(candidates), ())
    kind = classify_question_kind(snapshot)
    audio = audio_question(text)
    rows = _source_rows(evidence, context, audio=audio)
    planned, gaps = [], []
    for parent in candidates:
        available = [row for row in rows if parent.span.start_ms <= row['start_ms'] < row['end_ms'] <= parent.span.end_ms]
        if _checkable(parent, available):
            planned.append(parent)
            continue
        source_ids = {ref[len('evidence:'):] for ref in parent.provenance if ref.startswith('evidence:')}
        split_rows = [row for row in available if row['id'] in source_ids]
        if split_rows:
            planned.extend(_split_candidate(parent, row) for row in split_rows)
            gaps.append('source_candidate_split')
        else:
            gaps.append('unverified_candidates_omitted')
    # Exact original intervals retain their original IDs even if another broad
    # candidate also yields the same interval. Distinct source times stay distinct.
    originals = {_span_key(item): item for item in reversed(planned) if item in candidates}
    deduplicated = {}
    for item in planned:
        key = _span_key(item)
        deduplicated.setdefault(key, originals.get(key, item))
    planned = list(deduplicated.values())
    qualified_count = len(planned)
    if _overview(text, kind) and not audio:
        gaps.append('bounded_overview_sampling')
        unique_rows = {}
        for row in rows:
            unique_rows.setdefault(_row_key(row), row)
        visual_rows = list(unique_rows.values())
        selected = {}
        existing = {_span_key(item): item for item in planned}
        exemplar = candidates[0]
        def select(row):
            key = _row_key(row)
            if len(selected) < limit:
                selected.setdefault(key, existing.get(key) or _overview_candidate(exemplar, row))
        for row in _representatives(visual_rows, min(6, limit), snapshot.search_span):
            select(row)
        for item in sorted(planned, key=lambda item: (-item.retrieval_score, *_span_key(item), item.candidate_id)):
            if len(selected) >= limit:
                break
            selected.setdefault(_span_key(item), item)
        for row in _representatives(visual_rows, limit, snapshot.search_span):
            select(row)
        planned = list(selected.values())
        qualified_count = len(set(unique_rows) | set(existing))
    else:
        # Directly retrieved bounded intervals retain capacity before broad
        # parent-derived children, whose inherited score cannot establish that
        # a particular child matches the question. Preserve ranking within each
        # group, then sort selected temporal candidates for adjacent batching.
        exact = [item for item in planned if originals.get(_span_key(item)) is item]
        derived = [item for item in planned if originals.get(_span_key(item)) is not item]
        # A broad parent's relevance is not evidence that its image child is
        # relevant. Ordinary temporal queries already have a source-grounded
        # selection when exact checkable hits exist; split children remain a
        # fallback only when no such hit survived preparation.
        selected = exact if kind is QuestionKind.TEMPORAL_LOCALIZATION and exact else exact + derived
        planned = selected[:limit]
    if qualified_count > len(planned):
        gaps.append('unverified_candidates_omitted')
    if kind is QuestionKind.TEMPORAL_LOCALIZATION or _overview(text, kind):
        planned.sort(key=lambda item: (*_span_key(item), item.candidate_id))
    return QualifiedCandidateSet(tuple(planned), (), qualified_count, tuple(dict.fromkeys(gaps)))
