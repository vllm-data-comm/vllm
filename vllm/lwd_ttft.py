# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Process-local diagnostics for the LWD TTFT debug branch. No device sync."""

import atexit
import logging
import os
import threading
import time
from collections import Counter, OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

from vllm.lwd_logger import init_lwd_logger

logger = init_lwd_logger("lwd.ttft", level=logging.INFO)
http_start = ContextVar("lwd_http_start", default=None)


class _TTFT:
    def __init__(self):
        self.lock = threading.RLock()
        self.active = OrderedDict()
        self.stats = {}
        self.example = None
        self.started = False
        self.enabled = os.getenv("LWD_TTFT", "1") != "0"
        self.local = threading.local()
        self.role = "frontend/other"

    def _record(self, name, value, detail):
        # Count, sum, max and a single witness at the maximum.
        row = self.stats.get(name)
        if row is None:
            self.stats[name] = [1, value, value, detail]
        else:
            row[0] += 1
            row[1] += value
            if value >= row[2]:
                row[2:] = value, detail
        if not self.started:
            self.started = True
            threading.Thread(target=self._run, name="ttft", daemon=True).start()

    def metric(self, name, value=1, detail=""):
        if self.enabled:
            with self.lock:
                self._record(name, value, detail)

    def ms(self, name, start, detail="", end=None):
        stop = time.monotonic() if end is None else end
        self.metric(name + "_ms", (stop - start) * 1000, detail)

    def begin(self, key, stage, detail=""):
        if not self.enabled:
            return
        with self.lock:
            now = time.monotonic()
            if len(self.active) >= 32768:
                self.active.popitem(last=False)
                self._record("evicted", 1, "")
            self.active[key] = (now, now, stage, detail, {stage: 0})
            self._record(stage, 1, detail)

    def mark(self, key, stage, detail="", *, done=False, once=False):
        if not self.enabled:
            return
        with self.lock:
            item = self.active.get(key)
            if item is None:
                return
            start, last, prev, context, path = item
            if once and stage in path:
                return
            now = time.monotonic()
            elapsed = (now - start) * 1000
            path[stage] = round(elapsed, 1)
            if not done or len(path) > 2:
                self._record(prev + ">" + stage + "_ms", (now - last) * 1000, key)
            if done:
                del self.active[key]
                if stage in ("edge_first", "cloud_c2e") and isinstance(key, str):
                    # Match an edge request and its namespaced cloud copy without
                    # ever comparing clocks across machines.
                    rank = key[-8:]
                    if self.example is None or rank < self.example[0]:
                        self.example = (rank, key, path, detail)
                witness = (key, context, path, detail) if len(path) > 2 else (key, context)
                self._record(stage + "_total_ms", elapsed, witness)
            else:
                self.active[key] = (start, now, stage, context, path)

    def notify(self, msg, stage, *, done=False):
        if not self.enabled or not self.active:
            return
        for i, rid in enumerate(msg.req_ids):
            if i < len(msg.num_accepted_tokens or ()) and msg.num_accepted_tokens[i] > 0:
                self.mark(rid, stage, msg.down_seqno, once=True, done=done)
            elif done and i < len(msg.finish_reasons or ()) and msg.finish_reasons[i] != -1:
                self.mark(rid, "cloud_empty", done=True)

    @contextmanager
    def span(self, name, detail="", *, enabled=True):
        if not enabled or not self.enabled:
            yield
            return
        key = (threading.get_ident(), name)
        with self.lock:
            now = time.monotonic()
            self.active[key] = (now, now, name, detail, {})
            if not self.started:
                self._record("worker_start", 1, "")
        try:
            yield
        except BaseException:
            self.metric(name + "_error", 1, detail)
            raise
        finally:
            with self.lock:
                self.active.pop(key, None)
            self.ms(name, now, detail)

    def timed(self, name):
        def decorate(fn):
            @wraps(fn)
            def call(*args, **kwargs):
                if getattr(self.local, "mute", False) or not self.enabled:
                    return fn(*args, **kwargs)
                start = time.monotonic()
                try:
                    return fn(*args, **kwargs)
                finally:
                    self.ms(name, start)
            return call
        return decorate

    def _run(self):
        while True:
            time.sleep(2)
            self.flush()

    def flush(self):
        with self.lock:
            if not self.stats and not self.active:
                return
            stats, self.stats = self.stats, {}
            example, self.example = self.example, None
            live = list(self.active.items())
        now = time.monotonic()
        waits = Counter()
        oldest = {}
        for key, (start, last, stage, detail, _) in live:
            waits[stage] += 1
            if stage not in oldest or last < oldest[stage][0]:
                oldest[stage] = (last, key, detail)
        fields = []
        if example is not None:
            fields.append("path_ms=" + repr(example[1:])[:560])
        for stage, (last, key, detail) in oldest.items():
            fields.append(f"wait.{stage}={waits[stage]}@{(now-last)*1000:.0f}ms:{key!r}:{detail!r}"[:240])
        for name, (n, total, peak, detail) in stats.items():
            sample = ("@" + repr(detail)[:560]) if detail != "" else ""
            fields.append(f"{name}={n}/{total/n:.2f}/{peak:.2f}{sample}")
        logger.info(
            "[LWD][TTFT] %s pid=%d unix_ms=%d live=%d (n/avg/max@sample) %s",
            self.role, os.getpid(), int(time.time() * 1000), len(live), " ".join(fields),
        )


ttft = _TTFT()
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=ttft.__init__)
atexit.register(ttft.flush)


class TTFTMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        start = time.monotonic()
        token = http_start.set(start)
        first = True
        status = 0

        async def observe(message):
            nonlocal first, status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)
            if first and message["type"] == "http.response.body" and message.get("body"):
                first = False
                ttft.ms("http_first_body", start, status)

        try:
            await self.app(scope, receive, observe)
        finally:
            http_start.reset(token)
            if first:
                ttft.ms("http_no_body", start, status)
