# SPDX-License-Identifier: Apache-2.0
"""Opt-in single-connection EngineCore trace. No device or token reads."""

import json
import logging
import os
import time
from pathlib import Path


class LwdStepTrace:
    def __init__(self, directory: str):
        self.directory = Path(directory)
        self.pending: dict[int, dict] = {}
        self.notifications: dict[int, tuple[int, int]] = {}
        self.stream = None
        self.index = 0
        self.failed = False

    def __bool__(self):
        return not self.failed

    def _fail(self):
        self.failed = True
        logging.getLogger(__name__).exception("LWD_STEP_TRACE failed; discard capture")

    def notify(self, seq, depth):
        self.notifications[seq] = (time.monotonic_ns(), depth)

    def schedule(self, start, batch, scheduler):
        try:
            end = time.monotonic_ns()
            edge = getattr(batch, "lwd_batch", None)
            if edge is not None:
                if edge.batch_type.value != "lwd_unembed":
                    return
                seq = batch.lwd_c2e_notify[0].down_seqno
                arrival, depth = self.notifications.pop(seq, (0, -1))
                row = dict(role="edge", seq=seq, notify=arrival, depth=depth)
            elif batch.total_num_scheduled_tokens:
                cached = batch.scheduled_cached_reqs
                positions = dict(
                    zip(cached.req_ids, cached.num_computed_tokens, strict=True)
                )
                positions.update(
                    (r.req_id, r.num_computed_tokens) for r in batch.scheduled_new_reqs
                )
                prompt = context = 0
                for rid, count in batch.num_scheduled_tokens.items():
                    pos = positions[rid]
                    context += pos
                    prompt += min(
                        count, max(0, scheduler.requests[rid].num_prompt_tokens - pos)
                    )
                row = dict(
                    role="cloud" if hasattr(scheduler, "pending_c2e") else "central",
                    batch=len(batch.num_scheduled_tokens),
                    rows=batch.total_num_scheduled_tokens,
                    prompt=prompt,
                    context=context,
                    draft=sum(map(len, batch.scheduled_spec_decode_tokens.values())),
                )
            else:
                return
            self.index += 1
            self.pending[id(batch)] = dict(row, i=self.index, start=start, submit=end)
        except Exception:
            self._fail()

    def complete(self, batch, model, outputs, harvest):
        try:
            end = time.monotonic_ns()
            row = self.pending.pop(id(batch), None)
            if row is None:
                return
            if row["role"] == "cloud":
                carriers = getattr(model, "lwd_down_carriers", None) or ()
                if len(carriers) > 1:
                    raise ValueError("requires a single DOWN connection")
                row["seq"] = carriers[0][3] if carriers else None
            tokens = producers = finished = 0
            for group in outputs.values():
                for out in group.outputs:
                    tokens += len(out.new_token_ids)
                    producers += bool(out.new_token_ids)
                    finished += out.finish_reason is not None
            row.update(
                v=1,
                harvest=harvest,
                end=end,
                tokens=tokens,
                producers=producers,
                finished=finished,
            )
            if self.stream is None:
                self.directory.mkdir(parents=True, exist_ok=True)
                path = self.directory / f"{row['role']}-{os.getpid()}-{end}.jsonl"
                self.stream = path.open("x", encoding="ascii", buffering=1)
            self.stream.write(json.dumps(row) + "\n")
        except Exception:
            self._fail()


_directory = os.getenv("LWD_STEP_TRACE_DIR")
step_trace = LwdStepTrace(_directory) if _directory else None
