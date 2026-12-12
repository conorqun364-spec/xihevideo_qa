"""Immutable verification payloads and service-wide bounded network scheduling.

Only the remote structured call runs on workers. The query owner prepares source
lineage and parses/commits responses after run() returns in submission order.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextvars import copy_context
from dataclasses import dataclass
import json
from threading import BoundedSemaphore
from typing import Any, Mapping

from xihevideo_causal_qa.contracts import freeze_value
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


@dataclass(frozen=True)
class PreparedVerification:
    candidate_id: str
    start_ms: int
    end_ms: int
    payload_json: str
    instructions: str
    images: tuple[tuple[str, str], ...]
    available_count: int
    source_complete: bool


@dataclass(frozen=True)
class PreparedVerificationBatch:
    candidates: tuple[PreparedVerification, ...]
    payload: Mapping[str, Any]
    instructions: str
    images: tuple[tuple[str, str], ...]


class VerificationBatchRunner:
    """Share one instance across a service's queries to enforce its request cap."""

    def __init__(self, *, max_candidates=4, max_images=8, concurrency=2):
        for name, value in (('max_candidates', max_candidates), ('max_images', max_images),
                            ('concurrency', concurrency)):
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        self.max_candidates = max_candidates
        self.max_images = max_images
        self.concurrency = concurrency
        self._slots = BoundedSemaphore(concurrency)

    def pack(self, request_id, prepared):
        """Pack adjacent frozen candidates without crossing source-image limits."""
        groups, current, images = [], [], {}
        for candidate in prepared:
            own_images = dict(candidate.images)
            if len(own_images) > self.max_images:
                raise ContractError(ErrorCode.CONTRACT_INVALID, 'prepared verification exceeds image bounds')
            # Ten seconds is the same neighborhood used by StoredEvidence.
            neighboring = not current or max(
                candidate.start_ms - current[-1].end_ms,
                current[-1].start_ms - candidate.end_ms) <= 10000
            if current and (not neighboring or len(current) >= self.max_candidates or
                            len(images.keys() | own_images.keys()) > self.max_images):
                groups.append(tuple(current))
                current, images = [], {}
            for evidence_id, image in own_images.items():
                if evidence_id in images and images[evidence_id] != image:
                    raise ContractError(ErrorCode.REVISION_MISMATCH, 'verification image identity changed')
                images[evidence_id] = image
            current.append(candidate)
        if current:
            groups.append(tuple(current))
        result = []
        for candidates in groups:
            images = dict(pair for candidate in candidates for pair in candidate.images)
            payloads, schemas, instruction_groups = [], {}, {}
            for candidate in candidates:
                schema = schemas.setdefault(candidate.instructions, f'schema-{len(schemas) + 1}')
                instruction_groups.setdefault(schema, []).append(candidate.candidate_id)
                payload = json.loads(candidate.payload_json)
                payload['allowed_evidence_ids'] = [row['id'] for row in payload['evidence']]
                payload['instruction_group'] = schema
                payloads.append(payload)
            instructions = (
                'Independently verify each supplied candidate using its own instructions and target evidence. '
                'Return exactly {"results": [{"candidate_id": string, ...candidate verification fields}]}. '
                'Return each requested candidate_id exactly once; do not return unknown IDs. '
                'Apply the full batch item schema named by each candidate instruction_group. '
                'The instruction_groups mapping lists the candidates governed by each schema. '
                'All schema fields are required for confirmed, excluded and unresolved results. '
                'Use [] for empty reference/conflict lists; never omit fields or return only candidate_id. '
                'An image supplied for another candidate or as context cannot support this candidate unless '
                'its evidence ID is in this candidate allowed_evidence_ids. '
                'Limit each candidate description to at most one concise sentence; preserve every required field, '
                'source reference, conflict and uncertainty decision. '
            )
            # The original single-candidate schema omits candidate_id. Leaving
            # that later schema intact conflicts with the batch wrapper and has
            # caused otherwise valid singleton results to omit their identity.
            # Add the required batch field inside each schema without rewriting
            # any verification rule or filling in missing model output IDs.
            instructions += '\n'.join(
                f'Instruction group {schema}:\n' + original.replace(
                    'Schema: {"event_status":', 'Schema: {"candidate_id": string, "event_status":', 1)
                for original, schema in schemas.items())
            instructions += ('\nEvery results item must include candidate_id copied exactly from its input candidate, '
                             'even for a single candidate.')
            result.append(PreparedVerificationBatch(candidates, freeze_value(dict(
                task='verify_batch', request_id=request_id, candidates=payloads,
                instruction_groups=instruction_groups)), instructions, tuple(images.items())))
        return tuple(result)

    def run(self, batches, *, models, cancellation, structured):
        """Dispatch bounded calls; return raw responses/exceptions in frozen order.

        Running HTTP calls are allowed to unwind under their actual network
        timeout/cancellation scope. Future cancellation is never treated as
        cancellation of an already-running HTTP request.
        """
        batches = tuple(batches)
        if not batches:
            return ()
        output, active, next_index = {}, {}, 0
        pool = ThreadPoolExecutor(max_workers=self.concurrency, thread_name_prefix='query-verification')

        def network(batch):
            try:
                cancellation.guard_new_work()
                value = structured(models, batch.payload, batch.instructions,
                                   images=batch.images, parse_response=False)
                cancellation.guard_new_work()
                return value
            finally:
                self._slots.release()

        def collect(done):
            for future in done:
                index = active.pop(future)
                try:
                    output[index] = future.result()
                except ContractError as error:
                    if error.code in {ErrorCode.CANCELLED, ErrorCode.DEADLINE_EXCEEDED, ErrorCode.BUDGET_EXHAUSTED}:
                        raise
                    output[index] = error
                except Exception as error:
                    output[index] = error

        try:
            while next_index < len(batches) or active:
                cancellation.guard_new_work()
                collect(tuple(future for future in active if future.done()))
                while next_index < len(batches) and len(active) < self.concurrency:
                    cancellation.guard_new_work()
                    if not self._slots.acquire(timeout=.05):
                        collect(tuple(future for future in active if future.done()))
                        continue
                    try:
                        cancellation.guard_new_work()
                        collect(tuple(future for future in active if future.done()))
                        worker_context = copy_context()
                        future = pool.submit(worker_context.run, network, batches[next_index])
                    except BaseException:
                        self._slots.release()
                        raise
                    active[future] = next_index
                    next_index += 1
                if active:
                    done, _ = wait(tuple(active), timeout=.05, return_when=FIRST_COMPLETED)
                    collect(done)
            cancellation.guard_new_work()
            return tuple(output[index] for index in range(len(batches)))
        finally:
            # Wait for real, timeout-bounded network completion before releasing
            # query-owned contexts. No queued task is admitted after cancellation.
            pool.shutdown(wait=True)
