"""Offline only. Monotonic request durations, wall-aligned overlap across DPs."""

import csv
import json
import math
import re
import statistics as st
from collections import Counter, defaultdict
from dataclasses import dataclass, field


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def short_id(rid):
    if rid.startswith("n["):
        return json.loads(rid[1:])[1]
    return re.sub(r"^e\d+-", "", rid)


@dataclass
class Request:
    rid: str
    dp: int
    prompt: int
    start: int
    ticks: list = field(default_factory=list)
    tokens: int = 0
    reason: int | None = None
    end: int | None = None
    e2e: float | None = None
    water: list = field(default_factory=list)
    window: int | None = None
    ready: int | None = None
    dispatch: int | None = None
    idle_ns: int = 0
    preemptions: int = 0
    preemptions_before_first: int = 0
    covered: list = field(default_factory=list)
    replay_prompt: int = 0
    replay_output: int = 0
    replay_before_first: int = 0
    repeat_batches: int = 0
    apc: bool = False

    def returned(self, start, end):
        require(0 <= start <= end, "invalid non-draft interval")
        if start == end:
            return
        # Union of actual returned non-draft spans, not a high-water mark:
        # gaps from KV hits must never count as prior execution.
        left, right = start, end
        merged, repeated = [], 0
        for a, b in self.covered:
            if b < start or end < a:
                merged.append((a, b))
                continue
            lo, hi = max(start, a), min(end, b)
            repeated += hi - lo
            self.replay_prompt += max(0, min(hi, self.prompt) - lo)
            self.replay_output += max(0, hi - max(self.prompt, lo))
            left, right = min(left, a), max(right, b)
        self.covered = merged + [(left, right)]
        if repeated:
            self.repeat_batches += 1
            if not self.ticks:
                self.replay_before_first += repeated

    @property
    def replay(self):
        return self.replay_prompt + self.replay_output

    @property
    def variants(self):
        first = self.ticks[0]
        return {
            "a_request_ms": self.ttft,
            "b_from_dispatch_ms": (first - self.dispatch) / 1e6
            if self.dispatch is not None
            else None,
            "c_from_ready_ms": (first - self.ready) / 1e6
            if self.ready is not None
            else None,
            "d_adjusted_est_ms": self.ttft - self.idle_ns / 1e6
            if not self.apc and self.window is not None
            else None,
            "idle_supply_est_ms": self.idle_ns / 1e6
            if not self.apc and self.window is not None
            else None,
        }

    @property
    def ttft(self):
        return (self.ticks[0] - self.start) / 1e6

    @property
    def tpot(self):
        if self.tokens > 1:
            return (self.ticks[-1] - self.ticks[0]) / 1e6 / (self.tokens - 1)


def load(path):
    require(path.with_suffix(".done").exists(), f"not finalized: {path}")
    requests, batches = {}, []
    with path.open(encoding="utf8") as f:
        tag, mono, wall, dp, name, version = json.loads(next(f, ""))
        require(tag == "begin" and version == 2, "unknown capture")
        offset = wall - mono
        for index, line in enumerate(f):
            kind, ns, *data = json.loads(line)
            t = ns + offset
            if kind == "end":
                end_wall, count, lost, errors = data
                require(
                    not f.read() and count == index and not lost and not errors,
                    f"{path}: count/loss/error={index}/{count}/{lost}/{errors}",
                )
                require(abs(end_wall - t) < 50_000_000, "clock drift/jump >=50ms")
                break
            if kind == "batch":
                batches.append(data)
            elif kind == "add":
                rid, prompt = data
                require(rid not in requests, "reused ID or retry; split capture")
                requests[rid] = Request(short_id(rid), dp, prompt, t)
            elif kind == "water":
                rid, n = data
                requests[rid].water.append((t, n))
            elif kind == "window":
                rid, need, apc = data
                r = requests[rid]
                r.window, r.apc = t, apc
                if not apc:
                    r.ready = next((ts for ts, n in r.water if n >= need), None)
            elif kind == "dispatch":
                requests[data[0]].dispatch = t
            elif kind == "idle_wait":
                rid, since = data
                r = requests[rid]
                require(
                    r.start <= since + offset <= t and not r.ticks,
                    "bad supply interval",
                )
                r.idle_ns += ns - since
            elif kind == "preempt":
                for rid in data[0]:
                    r = requests[rid]
                    r.preemptions += 1
                    r.preemptions_before_first += int(not r.ticks)
            elif kind == "returned":
                for rid, start, stop in data[0]:
                    requests[rid].returned(start, stop)
            elif kind == "out":
                rows, finished = data
                for rid, n, reason in rows:
                    r = requests[rid]
                    require(n >= 0 and r.end is None, "late or invalid output")
                    if n:
                        r.ticks.append(t)
                        r.tokens += n
                    if reason is not None:
                        r.reason = reason
                for rid, total in finished:
                    r = requests[rid]
                    require(
                        r.end is None and (total or 0) == r.tokens,
                        "duplicate finish or committed token count != usage",
                    )
                    r.end = t
            else:
                raise ValueError(f"unknown event {kind}")
        else:
            raise ValueError("missing end record")
    for r in requests.values():
        require(r.end is not None and r.start <= r.end, "unfinished request")
        require(
            not r.ticks or r.start <= r.ticks[0] <= r.ticks[-1] <= r.end,
            "request time ordering error",
        )
        if r.ticks and r.reason in (0, 1):
            require(r.covered, "no returned non-draft position data")
            require(r.idle_ns <= r.ticks[0] - r.start, "supply estimate exceeds TTFT")
            if r.dispatch is not None:
                require(
                    r.window is not None
                    and r.start <= r.window <= r.dispatch <= r.ticks[0],
                    "bad prefill sequence",
                )
            if r.ready is not None:
                require(
                    r.start <= r.ready <= r.window <= r.ticks[0], "bad watermark time"
                )
    return dp, name, list(requests.values()), batches, wall, t


def breakdown(rows):
    result = {}
    for key in (
        "a_request_ms",
        "b_from_dispatch_ms",
        "c_from_ready_ms",
        "d_adjusted_est_ms",
        "idle_supply_est_ms",
    ):
        values = sorted(v for r in rows if (v := r.variants[key]) is not None)
        result[key] = {
            "n": len(values),
            "mean": st.mean(values) if values else None,
            "p90": values[math.ceil(0.9 * len(values)) - 1] if values else None,
        }
    return result


def metrics(rows, seconds):
    tt = sorted(r.ttft for r in rows)
    tp = [r.tpot for r in rows if r.tpot is not None]
    gaps = [(y - x) / 1e6 for r in rows for x, y in zip(r.ticks, r.ticks[1:])]
    tokens = sum(r.tokens for r in rows)
    return {
        "ttft_variants": breakdown(rows),
        "recompute": {
            "observed": any(r.replay for r in rows),
            "requests": sum(r.replay > 0 for r in rows),
            "preempted_requests": sum(r.preemptions > 0 for r in rows),
            "preemptions": sum(r.preemptions for r in rows),
            "preemptions_before_first": sum(r.preemptions_before_first for r in rows),
            "prompt_positions": sum(r.replay_prompt for r in rows),
            "output_positions": sum(r.replay_output for r in rows),
            "positions_before_first": sum(r.replay_before_first for r in rows),
            "positions_after_first": sum(
                r.replay - r.replay_before_first for r in rows
            ),
        },
        "requests": len(rows),
        "prompt": sum(r.prompt for r in rows),
        "output": tokens,
        "ttft_ms": st.mean(tt) if tt else None,
        "ttft_p90_ms": tt[math.ceil(0.9 * len(tt)) - 1] if tt else None,
        "tpot_ms": st.mean(tp) if tp else None,
        "output_gap_p50_ms": st.median(gaps) if gaps else None,
        "output_tok_s": tokens / seconds,
        "avg_inflight": sum(r.end - r.start for r in rows) / 1e9 / seconds,
    }


def balance(rows, n, target):
    changes = defaultdict(Counter)
    for r in rows:
        changes[r.start][r.dp] += 1
        changes[r.end][r.dp] -= 1
    state = [0] * n
    durations = Counter()
    prev = min(changes)
    timeline = []
    for t, diff in sorted(changes.items()):
        durations[tuple(state)] += t - prev
        for dp, delta in diff.items():
            state[dp] += delta
        timeline.append([t, *state])
        prev = t
    out = {}
    for title, level in [("active", None), ("at_target", target)]:
        bins = {
            k: v
            for k, v in durations.items()
            if sum(k) and v and (level is None or sum(k) == level)
        }
        total = sum(bins.values())
        if not total:
            out[title] = None
            continue
        out[title] = {
            "seconds": total / 1e9,
            "mean_range_over_total_pct": 100
            * sum(v * (max(k) - min(k)) / sum(k) for k, v in bins.items())
            / total,
            "any_empty_seconds": sum(v for k, v in bins.items() if not min(k)) / 1e9,
            "split_pct": {
                ":".join(map(str, k)): 100 * v / total for k, v in bins.items()
            },
        }
    return out, timeline


def pair(rows, args, summary):
    if args.e2e:
        by_id = {r.rid: r for r in rows}
        require(len(by_id) == len(rows), "ambiguous unwrapped IDs")
        with args.e2e.open(encoding="utf-8-sig", newline="") as f:
            for item in csv.DictReader(f):
                r = by_id[item["request_id"]]
                val = float(item["ttft_ms"])
                require(
                    r.e2e is None and math.isfinite(val) and val >= 0,
                    "duplicate ID or invalid E2E",
                )
                r.e2e = val
        matched = [r for r in rows if r.e2e is not None]
        require(matched, "empty E2E cohort")
        vals = [r.e2e - r.ttft for r in matched]
        summary["paired_only"] = {
            "ttft_variants": breakdown(matched),
            "n": len(vals),
            "cloud_ms": st.mean(r.ttft for r in matched),
            "e2e_ms": st.mean(r.e2e for r in matched),
            "delta_ms": st.mean(vals),
            "median_delta_ms": st.median(vals),
            "negative": sum(x < 0 for x in vals),
        }
    elif args.mean_ms is not None:
        require(
            args.same_set and math.isfinite(args.mean_ms) and args.mean_ms >= 0,
            "mean requires --same-set (explicit identical full cohort)",
        )
        summary["asserted_full_delta_ms"] = args.mean_ms - summary["all"]["ttft_ms"]


def report(args):
    require(args.dp >= 1 and args.expected > 0 and args.target > 0, "invalid sizes")
    require(not args.same_set or args.mean_ms is not None, "--same-set needs --mean-ms")
    rows, batches, windows, sessions = [], {}, [], set()
    for folder in args.folders:
        for path in folder.glob("*.jsonl"):
            dp, name, requests, samples, start, end = load(path)
            require(dp not in batches, f"duplicate DP {dp}")
            sessions.add(name)
            rows.extend(requests)
            batches[dp] = samples
            windows.append((start, end))
    require(
        len(sessions) == 1 and set(batches) == set(range(args.dp)),
        f"expected one session and DPs 0..{args.dp - 1}, got {sessions}, {list(batches)}",
    )
    failures = Counter(
        str(r.reason) for r in rows if r.reason not in (0, 1) or not r.ticks
    )
    require(
        not failures and len(rows) == args.expected,
        f"expected {args.expected}, observed {len(rows)}, failed/empty/unknown={failures}",
    )
    require(
        len({r.rid for r in rows}) == len(rows),
        "duplicate request IDs in single-edge capture",
    )
    rows.sort(key=lambda r: r.start)
    begin, end = rows[0].start, max(r.end for r in rows)
    require(
        max(x for x, y in windows) <= begin < end <= min(y for x, y in windows),
        "capture windows do not cover full run; check clocks and start/stop",
    )
    seconds = (end - begin) / 1e9
    summary = {
        "session": sessions.pop(),
        "seconds": seconds,
        "all": metrics(rows, seconds),
    }
    for dp, samples in sorted(batches.items()):
        part = [r for r in rows if r.dp == dp]
        require(not part or samples, f"DP{dp}: missing schedule samples")
        m = summary[f"dp{dp}"] = metrics(part, seconds)
        if samples:
            for key, col in zip(
                ("running", "waiting", "scheduled_reqs", "scheduled_tokens"),
                zip(*samples),
            ):
                m["mean_per_nonempty_schedule_" + key] = st.mean(col)
            m["scheduled_tokens_total"] = sum(x[3] for x in samples)
    summary["inflight_balance"], series = balance(rows, args.dp, args.target)
    pair(rows, args, summary)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    with (out / "requests.csv").open("x", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "request_id",
                "dp",
                "arrival_ns",
                "finish_ns",
                "prompt",
                "output",
                "ttft_ms",
                "tpot_ms",
                "e2e_ms",
                "delta_ms",
                *rows[0].variants,
                "recompute_observed",
                "preemptions",
                "preemptions_before_first",
                "repeat_batches",
                "repeat_prompt",
                "repeat_output",
                "repeat_before_first",
                "repeat_after_first",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r.rid,
                    r.dp,
                    r.start,
                    r.end,
                    r.prompt,
                    r.tokens,
                    r.ttft,
                    r.tpot,
                    r.e2e,
                    None if r.e2e is None else r.e2e - r.ttft,
                    *r.variants.values(),
                    bool(r.replay),
                    r.preemptions,
                    r.preemptions_before_first,
                    r.repeat_batches,
                    r.replay_prompt,
                    r.replay_output,
                    r.replay_before_first,
                    r.replay - r.replay_before_first,
                ]
            )
    with (out / "inflight.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["wall_ns", *[f"dp{i}" for i in range(args.dp)]])
        w.writerows(series)
    text = json.dumps(summary, indent=2)
    (out / "summary.json").write_text(text, encoding="utf8")
    print(text)
