"""Bounded operational timings, separate from query results and audit evidence."""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from time import monotonic
from weakref import WeakValueDictionary


CURRENT_TELEMETRY: ContextVar[QueryTelemetry | None] = ContextVar("query_telemetry", default=None)
_CONTEXT_STACK: ContextVar[tuple] = ContextVar("query_telemetry_scopes", default=())
_CODE = re.compile(r"[a-z][a-z0-9]*(?:[._-][a-z0-9]+)*", re.ASCII)
_QUERY_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", re.ASCII)
_DEVICE = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", re.IGNORECASE)
_MAX_STAGES = 64
_MAX_BYTES = 16384
_MAX_CALLS = 512
_MAX_CALL_BYTES = 256 * 1024
MODEL_CALL_TASKS = frozenset({'localize', 'verify', 'verify_batch', 'compose_answer', 'directional',
                            'proposal', 'refine_frames', 'chat', 'embedding', 'transcribe', 'health', 'other'})
MODEL_CALL_ERRORS = frozenset({'cancelled', 'timeout', 'http_error', 'transport_error', 'not_configured',
    'invalid_configuration', 'response_too_large', 'invalid_response', 'audio_unreadable',
    'invalid_audio_size', 'no_audio', 'invalid_audio_duration', 'duration_limit', 'audio_size_limit',
    'dependency_unavailable', 'remote_error', 'process_timeout', 'unexpected_error'})
_MAX_NUMBER = 1_000_000_000_000
_ACTIVE: WeakValueDictionary = WeakValueDictionary()
_ACTIVE_LOCK = RLock()


def _valid_code(value) -> bool:
    return isinstance(value, str) and len(value) <= 64 and _CODE.fullmatch(value) is not None


def _valid_id(value) -> bool:
    return (isinstance(value, str) and _QUERY_ID.fullmatch(value) is not None
            and _DEVICE.fullmatch(value) is None)


def _finite_number(value) -> bool:
    return type(value) in (int, float) and 0 <= value <= _MAX_NUMBER and math.isfinite(value)


def _safe_summary(value) -> dict | None:
    if (not isinstance(value, dict) or set(value) != {"stage", "elapsed_ms", "stages", "complete"}
            or not _valid_code(value["stage"]) or not _finite_number(value["elapsed_ms"])
            or type(value["complete"]) is not bool or not isinstance(value["stages"], list)
            or len(value["stages"]) > _MAX_STAGES):
        return None
    records, seen = [], set()
    for record in value["stages"]:
        if (not isinstance(record, dict) or set(record) != {"name", "total_ms", "count"}
                or not _valid_code(record["name"]) or record["name"] in seen
                or not _finite_number(record["total_ms"]) or type(record["count"]) is not int
                or not 1 <= record["count"] <= _MAX_NUMBER):
            return None
        seen.add(record["name"])
        records.append(dict(record))
    return {"stage": value["stage"], "elapsed_ms": value["elapsed_ms"],
            "stages": records, "complete": value["complete"]}


def _admission_start(admitted_at, now: float) -> float:
    if type(admitted_at) in (int, float) and math.isfinite(admitted_at):
        return min(now, max(now - _MAX_NUMBER / 1000, admitted_at))
    if isinstance(admitted_at, str):
        with suppress(ValueError, OverflowError):
            admitted_at = datetime.fromisoformat(admitted_at)
    if isinstance(admitted_at, datetime) and admitted_at.tzinfo is not None:
        delay = (datetime.now(timezone.utc) - admitted_at).total_seconds()
        return now - min(_MAX_NUMBER / 1000, max(0, delay))
    return now


class QueryTelemetry:
    """Collect only code labels and durations; never supply prompts or secrets.

    directory is the diagnostics directory itself. admitted_at accepts monotonic
    seconds or a timezone-aware datetime/ISO timestamp (for persisted admission).
    Wall-clock admission delay is converted once; all subsequent timing is
    monotonic. Nested measurements overlap and need not sum to elapsed_ms.
    Pass this object explicitly to workers; ContextVar does not cross threads.
    """

    def __init__(self, query_id: str, directory: Path, admitted_at=None):
        if not _valid_id(query_id):
            raise ValueError("Invalid telemetry query ID")
        self.query_id = query_id
        self.directory = Path(directory)
        self._start = _admission_start(admitted_at, monotonic())
        self._end: float | None = None
        self._stage = "admitted"
        self._stages: dict[str, dict] = {}
        self._calls: list[dict] = []
        self._call_validation_keys: dict[int, set[str]] = {}
        self._lock = RLock()
        self._registry_key = None
        with suppress(Exception):
            self.directory = self.directory.resolve()
            self._registry_key = (os.path.normcase(str(self.directory)), query_id)
            with _ACTIVE_LOCK:
                _ACTIVE[self._registry_key] = self

    def __enter__(self) -> QueryTelemetry:
        stack = _CONTEXT_STACK.get()
        token = CURRENT_TELEMETRY.set(self)
        frame = [self, token]
        frame.append(_CONTEXT_STACK.set((*stack, frame)))
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        stack = _CONTEXT_STACK.get()
        _, token, stack_token = stack[-1]
        try:
            if not any(frame[0] is self for frame in stack[:-1]):
                self.finish()
        finally:
            _CONTEXT_STACK.reset(stack_token)
            CURRENT_TELEMETRY.reset(token)
        return False

    @contextmanager
    def activate(self):
        """Bind this query in the current thread without finishing on exit.

        JobManager retains ownership across publication retries and calls finish
        only after the authoritative terminal transaction has committed.
        """
        token = CURRENT_TELEMETRY.set(self)
        try:
            yield self
        finally:
            CURRENT_TELEMETRY.reset(token)

    def stage(self, name: str) -> None:
        """Set the live stage; invalid labels are ignored without echoing them."""
        if _valid_code(name):
            with self._lock:
                if self._end is None:
                    self._stage = name

    @contextmanager
    def measure(self, name: str):
        """Accumulate a bounded code's duration, including when its body raises."""
        record = None
        if _valid_code(name):
            with self._lock:
                if self._end is None and (name in self._stages or len(self._stages) < _MAX_STAGES):
                    record = self._stages.setdefault(name, {"name": name, "total_ms": 0.0, "count": 0})
        start = monotonic()
        try:
            yield
        finally:
            if record is not None:
                with self._lock:
                    if self._end is None:
                        record["total_ms"] = min(_MAX_NUMBER, record["total_ms"] + max(0, monotonic() - start) * 1000)
                        record["count"] = min(_MAX_NUMBER, record["count"] + 1)

    def snapshot(self) -> dict:
        with self._lock:
            elapsed = (monotonic() if self._end is None else self._end) - self._start
            return {"stage": self._stage, "elapsed_ms": round(min(_MAX_NUMBER, max(0, elapsed) * 1000), 3),
                    "stages": [{**record, "total_ms": round(record["total_ms"], 3)}
                               for record in self._stages.values() if record["count"]],
                    "complete": self._end is not None}

    def record_model_call(self, record: dict) -> int | None:
        """Retain only bounded operational fields; public summary stays unchanged."""
        keys = {'task', 'service', 'elapsed_ms', 'candidate_count', 'image_count',
                'retry_count', 'error_code', 'http_status'}
        if (not isinstance(record, dict) or set(record) != keys
                or not isinstance(record['task'], str) or record['task'] not in MODEL_CALL_TASKS
                or not isinstance(record['service'], str) or record['service'] not in {'vlm', 'agent', 'embedding', 'asr'}
                or not _finite_number(record['elapsed_ms'])
                or any(type(record[name]) is not int or not 0 <= record[name] <= 1_000_000
                       for name in ('candidate_count', 'image_count', 'retry_count'))
                or (record['error_code'] is not None and
                    (not isinstance(record['error_code'], str) or record['error_code'] not in MODEL_CALL_ERRORS))
                or (record['http_status'] is not None and
                    (type(record['http_status']) is not int or not 100 <= record['http_status'] <= 599))):
            return
        with self._lock:
            if self._end is None and len(self._calls) < _MAX_CALLS:
                index = len(self._calls)
                self._calls.append(dict(record))
                return index
        return None

    def annotate_model_validation(self, index: int, *, key: str = 'response') -> None:
        """Attach content-free owner validation to its exact completed network call.

        Keys deduplicate repeated handling of the same response/candidate error;
        they remain in memory and are never written to diagnostic files.
        """
        if type(index) is not int or not isinstance(key, str):
            return
        with self._lock:
            if self._end is not None or not 0 <= index < len(self._calls):
                return
            keys = self._call_validation_keys.setdefault(index, set())
            if key in keys or len(keys) >= 512:
                return
            keys.add(key)
            record = self._calls[index]
            record['validation_error_code'] = 'observation_invalid'
            record['validation_error_count'] = len(keys)

    def _publish_calls(self, records: list[dict]) -> None:
        if not records:
            return
        temporary = None
        try:
            payload = ''.join(json.dumps(record, ensure_ascii=True, allow_nan=False,
                                        separators=(',', ':')) + '\n' for record in records).encode('ascii')
            if len(payload) > _MAX_CALL_BYTES:
                return
            self.directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.directory, prefix='.query-calls-', suffix='.tmp', delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(payload)
            os.replace(temporary, self.directory / f'{self.query_id}.calls.jsonl')
        except Exception:
            pass
        finally:
            if temporary is not None:
                with suppress(OSError):
                    temporary.unlink(missing_ok=True)

    def finish(self) -> None:
        """Freeze once and atomically publish a summary; persistence is best effort."""
        with self._lock:
            if self._end is not None:
                return
            self._end = monotonic()
            summary = self.snapshot()
            calls = list(self._calls)
        temporary = None
        try:
            payload = json.dumps(summary, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii")
            if len(payload) > _MAX_BYTES:
                return
            self.directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.directory, prefix=".query-metrics-", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(payload)
            os.replace(temporary, self.directory / f"{self.query_id}.json")
        except Exception:
            pass
        finally:
            self._publish_calls(calls)
            if temporary is not None:
                with suppress(OSError):
                    temporary.unlink(missing_ok=True)
            with _ACTIVE_LOCK:
                if _ACTIVE.get(self._registry_key) is self:
                    del _ACTIVE[self._registry_key]


def read_telemetry(directory: Path, query_id: str) -> dict | None:
    """Return an in-process live snapshot or a validated, bounded disk summary."""
    if not _valid_id(query_id):
        return None
    try:
        directory = Path(directory).resolve()
        with _ACTIVE_LOCK:
            active = _ACTIVE.get((os.path.normcase(str(directory)), query_id))
        if active is not None:
            return active.snapshot()
        path = directory / f"{query_id}.json"
        if path.is_symlink() or not path.is_file():
            return None
        with path.open("rb") as handle:
            payload = handle.read(_MAX_BYTES + 1)
        if len(payload) <= _MAX_BYTES:
            return _safe_summary(json.loads(payload))
    except Exception:
        pass
    return None
