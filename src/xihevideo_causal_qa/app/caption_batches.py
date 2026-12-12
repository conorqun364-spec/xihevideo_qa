"""Service-wide bounded requests; cache and ordered publication stay with callers."""
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import suppress
from contextvars import copy_context
from threading import BoundedSemaphore, Event

from .preprocessing_adapter import check_cancel


class CaptionBatches:
    def __init__(self, concurrency):
        self.concurrency = concurrency
        self._slots = BoundedSemaphore(concurrency)

    def ordered(self, items, *, load, request, save, cancel):
        """Yield in input order, holding each slot through owner publication.

        Only request runs off-thread. A failed attempt drains and caches valid
        siblings so the scheduler's existing retry budget retries only misses.
        Callers must close this iterator if publication itself raises.
        """
        pending, stopped = deque(), Event()
        items, exhausted = iter(items), False
        pool = ThreadPoolExecutor(max_workers=self.concurrency, thread_name_prefix="caption")

        def invoke(item):
            try:
                check_cancel(cancel)
                return request(item)
            except BaseException:
                stopped.set()
                raise

        try:
            while not exhausted or pending:
                check_cancel(cancel)
                while not exhausted and not stopped.is_set() and len(pending) < self.concurrency:
                    # Do not wait for another slot while retaining a result:
                    # another analysis may own every remaining slot.
                    if not self._slots.acquire(blocking=False):
                        if pending:
                            break
                        if not self._slots.acquire(timeout=.05):
                            check_cancel(cancel)
                            continue
                    try:
                        check_cancel(cancel)
                        if stopped.is_set():
                            self._slots.release()
                            break
                        try:
                            item = next(items)
                        except StopIteration:
                            exhausted = True
                            self._slots.release()
                            break
                        result = load(item)
                        cached = result is not None
                        if cached:
                            future = Future()
                            future.set_result(result)
                        else:
                            future = pool.submit(copy_context().run, invoke, item)
                        pending.append((item, future, cached))
                    except BaseException:
                        self._slots.release()
                        raise
                if not pending:
                    break
                item, future, cached = pending[0]
                while not future.done():
                    check_cancel(cancel)
                    wait((future,), timeout=.05)
                check_cancel(cancel)
                result = future.result()
                if not cached:
                    save(item, result)
                pending.popleft()
                try:
                    yield item, result
                finally:
                    self._slots.release()
        finally:
            stopped.set()
            # Reservation release must follow physical worker termination.
            pool.shutdown(wait=True, cancel_futures=True)
            for item, future, cached in pending:
                try:
                    if not cached and not future.cancelled():
                        with suppress(Exception):
                            check_cancel(cancel)
                            save(item, future.result())
                finally:
                    self._slots.release()
