"""A tiny background evaluation worker.

In production you don't want to block the user's response on an eval call, so
you enqueue sampled requests and evaluate them on a separate thread. This is a
deliberately small, in-process version of that pattern -- a queue, a worker
thread, a callback on results -- enough to show the shape without dragging in
Celery or a broker.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable

from evalforge.core.models import EvalTestCase
from evalforge.core.runner import EvalRunner

log = logging.getLogger(__name__)


class AsyncEvaluator:
    def __init__(self, metrics: list[str], on_result: Callable | None = None):
        self.runner = EvalRunner(metrics=metrics)
        self.on_result = on_result
        self._q: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, tc: EvalTestCase):
        self._q.put(tc)

    def _loop(self):
        while not self._stop.is_set():
            try:
                tc = self._q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                result = self.runner.evaluate_single(tc, run_id="online", config_name="prod")
                if self.on_result:
                    self.on_result(result)
            except Exception:
                # one bad case (or a judge outage) must not stop all monitoring
                log.exception("online evaluation failed for case %s", tc.id)
            finally:
                self._q.task_done()

    def join(self):
        """Block until the queue drains. Call it before stop() to avoid losing cases."""
        self._q.join()

    def stop(self):
        """Stop the worker. Cases still queued are not evaluated."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
