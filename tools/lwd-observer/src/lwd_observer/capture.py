"""Engine-local callbacks. Only the background thread touches files/serializes."""

import functools
import json
import os
import queue
import re
import socket
import threading
import time
from pathlib import Path

SESSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf8")
    tmp.replace(path)


class Buffer:
    def __init__(self):
        self.q = queue.Queue(8192)
        self.lost = 0
        self.errors = 0
        self.pending = set()
        self.ready = set()
        self.dispatched = set()
        self.wait = {}
        self.candidates = set()
        self.watermarks = {}

    def put(self, event):
        try:
            self.q.put_nowait(event)
        except queue.Full:
            self.lost += 1


def add(buf, engine, notify, extra):
    buf.put(
        ("add", time.perf_counter_ns(), notify.request_id, notify.num_prompt_tokens)
    )

    for waiting in list(buf.wait):
        close_wait(buf, waiting, time.perf_counter_ns())
    buf.pending.add(notify.request_id)


def arrivals(buf, engine, result):
    # Record only changes to the scheduler-visible cumulative high watermark.
    if not buf.pending:
        return
    now = time.perf_counter_ns()
    for rid in buf.pending:
        rows = engine.scheduler.lwd_recv_rows.get(rid, 0)
        if rows > buf.watermarks.get(rid, 0):
            buf.watermarks[rid] = rows
            buf.put(("water", now, rid, rows))
            for waiting in list(buf.wait):
                close_wait(buf, waiting, now)


def close_wait(buf, rid, now):
    start = buf.wait.pop(rid, None)
    if start is not None:
        buf.put(("idle_wait", now, rid, start))


def windows(buf, s, result):
    buf.candidates = {w.request.request_id for w in result}
    for w in result:
        rid = w.request.request_id
        if rid in buf.pending and rid not in buf.ready:
            end = w.start + w.num_rows
            need = end + (
                s._lwd_prefill_lookahead_tokens
                if end < w.request.num_prompt_tokens
                else 0
            )
            buf.put(
                ("window", time.perf_counter_ns(), rid, need, s._lwd_prefix_enabled)
            )
            buf.ready.add(rid)


def execute(buf, executor, scheduler_output, *args, **kwargs):
    if not buf.candidates:
        return
    now = time.perf_counter_ns()
    for rid in buf.candidates:
        if (
            rid in buf.pending
            and rid not in buf.dispatched
            and scheduler_output.num_scheduled_tokens.get(rid, 0) > 0
        ):
            buf.put(("dispatch", now, rid))
            buf.dispatched.add(rid)
    buf.candidates = set()


def idle(buf, engine, result):
    # Only count a local empty selection with no queued work and every
    # candidate short of data. Other DP activity remains unobservable here.
    if not buf.pending:
        return
    s = engine.scheduler
    now = time.perf_counter_ns()
    blocked = set()
    if (
        not s._lwd_prefix_enabled
        and not result.total_num_scheduled_tokens
        and not engine.batch_queue
        and not buf.candidates
        and not s.deferred_waiting
        and not s.kv_holding_waiting
        and s.pause_state.name == "UNPAUSED"
    ):
        for rid, req in s.requests.items():
            done, total = req.num_computed_tokens, req.num_prompt_tokens
            end = min(done + s.max_num_scheduled_tokens, total)
            need = end + (s._lwd_prefill_lookahead_tokens if end < total else 0)
            if (
                rid not in buf.pending
                or done >= end
                or req.num_preemptions
                or req.status.name not in ("RUNNING", "WAITING")
                or rid in s._lwd_dropped
                or s.lwd_recv_rows.get(rid, 0) >= need
            ):
                blocked.clear()
                break
            blocked.add(rid)
    for rid in buf.wait.keys() - blocked:
        close_wait(buf, rid, now)
    for rid in blocked:
        buf.wait.setdefault(rid, now)


def returned(buf, scheduler, scheduler_output, model_runner_output):
    # Only count batches returned by the executor. The schedule snapshot keeps
    # the original position even when the async scheduler has advanced again.
    so = scheduler_output
    cached = so.scheduled_cached_reqs
    starts = dict(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
    starts.update((r.req_id, r.num_computed_tokens) for r in so.scheduled_new_reqs)
    spans = []
    for rid, size in so.num_scheduled_tokens.items():
        if size <= 0:
            continue
        start = starts[rid]
        base = size - len(so.scheduled_spec_decode_tokens.get(rid, ()))
        spans.append((rid, start, start + base))
    if spans:
        buf.put(("returned", time.perf_counter_ns(), spans))


def output(buf, engine, engine_core_outputs):
    records = engine.scheduler.lwd_finished_records
    if not engine_core_outputs and not records:
        return
    now = time.perf_counter_ns()
    # Snapshot scalar metadata before the original method consumes the ledger.
    rows = [
        (
            o.request_id,
            len(o.new_token_ids),
            None if o.finish_reason is None else int(o.finish_reason),
        )
        for group in (engine_core_outputs or {}).values()
        for o in group.outputs
    ]
    if rows or records:
        for rid, n, reason in rows:
            if n or reason is not None:
                close_wait(buf, rid, now)
                buf.pending.discard(rid)
        buf.put(("out", now, rows, [(rid, r[1]) for rid, r in records.items()]))


def schedule(buf, engine, result):
    scheduler = engine.scheduler
    idle(buf, engine, result)
    if result.preempted_req_ids:
        buf.put(("preempt", time.perf_counter_ns(), list(result.preempted_req_ids)))
    if result.total_num_scheduled_tokens:
        buf.put(
            (
                "batch",
                time.perf_counter_ns(),
                len(scheduler.running),
                len(scheduler.waiting),
                len(result.num_scheduled_tokens),
                result.total_num_scheduled_tokens,
            )
        )


class Observer:
    def __init__(self, root, dp):
        self.root, self.dp = root, dp
        self.active = None
        self.tag = f"{socket.gethostname()}-{os.getpid()}-dp{dp}"

    def wrap(self, obj, name, observe, after=False, context=None):
        original = getattr(obj, name)

        @functools.wraps(original)
        def call(*args, **kwargs):
            buf = self.active
            if buf is None:
                return original(*args, **kwargs)
            if after:
                result = original(*args, **kwargs)
            try:
                if after:
                    observe(buf, obj if context is None else context, result)
                else:
                    observe(buf, obj, *args, **kwargs)
            except Exception:  # noqa: BLE001 - observation must never break inference
                buf.errors += 1
            return result if after else original(*args, **kwargs)

        setattr(obj, name, call)

    def capture(self, folder):
        path = folder / (self.tag + ".jsonl")
        buf = Buffer()
        with path.open("x", encoding="utf8") as f:

            def write(row):
                f.write(json.dumps(row, separators=(",", ":")) + "\n")

            t0 = time.perf_counter_ns()
            write(("begin", t0, time.time_ns(), self.dp, folder.name, 2))
            count = 0
            self.active = buf
            try:
                while not (folder / "STOP").exists():
                    save(
                        self.status,
                        {
                            "dp": self.dp,
                            "session": folder.name,
                            "lost": buf.lost,
                            "errors": buf.errors,
                        },
                    )
                    until = time.monotonic() + 0.25
                    while time.monotonic() < until:
                        try:
                            event = buf.q.get(timeout=0.05)
                        except queue.Empty:
                            continue
                        write(event)
                        count += 1
                    f.flush()
            finally:
                self.active = None
            while not buf.q.empty():
                write(buf.q.get_nowait())
                count += 1
            write(
                (
                    "end",
                    time.perf_counter_ns(),
                    time.time_ns(),
                    count,
                    buf.lost,
                    buf.errors,
                )
            )
        path.with_suffix(".done").touch()

    def run(self):
        try:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.status = self.root / (self.tag + ".status")
            while True:
                try:
                    name = (self.root / "active").read_text(encoding="ascii").strip()
                except FileNotFoundError:
                    name = ""
                if SESSION.fullmatch(name) and not (self.root / name / "STOP").exists():
                    self.capture(self.root / name)
                save(self.status, {"dp": self.dp, "session": None})
                time.sleep(0.25)
        except Exception as exc:  # noqa: BLE001 - stop this writer only
            self.active = None
            import logging

            logging.getLogger(__name__).error("LWD observer writer disabled: %s", exc)


def install(cls):
    original = cls.run_busy_loop
    if getattr(original, "_lwd_observer", False):
        return

    @functools.wraps(original)
    def loop(engine, *args, **kwargs):
        try:
            if not hasattr(engine, "_observer_v1"):
                obs = Observer(
                    Path(os.environ["LWD_OBSERVER_DIR"]), engine._lwd_engine_index
                )
                obs.wrap(engine, "_lwd_handle_request_notify", add)
                obs.wrap(engine, "_lwd_publish_finished_usage", output)
                obs.wrap(engine, "_lwd_note_arrived", arrivals, after=True)
                obs.wrap(
                    engine.scheduler,
                    "_lwd_collect_prefill_windows",
                    windows,
                    after=True,
                )
                obs.wrap(
                    engine.scheduler, "schedule", schedule, after=True, context=engine
                )
                obs.wrap(engine.model_executor, "execute_model", execute)
                obs.wrap(engine.scheduler, "update_from_output", returned)
                engine._observer_v1 = obs
                threading.Thread(
                    target=obs.run, daemon=True, name="lwd-observer"
                ).start()
        except Exception:
            import logging

            logging.getLogger(__name__).exception("LWD observer setup failed")
        return original(engine, *args, **kwargs)

    loop._lwd_observer = True
    cls.run_busy_loop = loop
