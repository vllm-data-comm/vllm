# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only DOWN analysis. See docs/design/lwd_down_replay.md."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple


class Packet(NamedTuple):
    notify: int
    post: int
    ready: int
    end: int
    rows: int
    accepted: int


def load(paths: list[Path]) -> tuple[list[Packet], Counter]:
    events: dict[tuple[int, ...], dict[str, list[int]]] = defaultdict(dict)
    issues: Counter = Counter()
    for path in paths:
        with path.open(encoding="utf-8", errors="replace") as log:
            for line in log:
                if "[down-v1] " not in line:
                    continue
                text = line.partition("[down-v1] ")[2]
                kind, *fields = re.sub(r"\x1b\[[0-9;]*m", "", text).split()
                if len(fields) != {"notify": 5, "done": 9}.get(kind):
                    issues["malformed"] += 1
                    continue
                try:
                    values = list(map(int, fields))
                except ValueError:
                    issues["malformed"] += 1
                    continue
                if values[3] < 0:
                    continue
                entry = events[tuple(values[:4])]
                if kind in entry:
                    issues["duplicate"] += 1
                entry[kind] = values[4:]
    packets = []
    previous = {}
    for key, pair in sorted(events.items()):
        link, seq = key[:3], key[3]
        if link in previous:
            issues["missing_seq"] += seq - previous[link] - 1
        previous[link] = seq
        if len(pair) != 2:
            issues["unpaired"] += 1
            continue
        p = Packet(*pair["notify"], *pair["done"])
        if not (
            0 <= p.notify <= p.post <= p.ready < p.end and 0 <= p.accepted <= p.rows
        ):
            issues["invalid"] += 1
        elif p.rows:
            packets.append(p)
        else:
            issues["empty_frame"] += 1
    packets.sort()
    if not packets:
        raise ValueError(f"no valid DOWN packets; check edge DEBUG logs: {issues}")
    if any(a.end > b.post for a, b in zip(packets, packets[1:])):
        issues["not_single_fifo"] += 1
    return packets, +issues


def stats(times: list[int]) -> dict[str, int]:
    times = sorted(times)
    return {
        f"p{q}_ns": times[math.ceil(q * len(times) / 100) - 1] for q in (50, 95, 99)
    }


def replay(
    packets: list[Packet], costs: dict[int, int], cap: int, wait_us: int, source: str
) -> dict:
    """One FIFO server. Never split a packet or predict an unseen shape."""
    arrivals = [getattr(p, source) for p in packets]
    now = arrivals[0]
    delays = []
    i = busy = batches = merged = 0
    while i < len(packets):
        now = max(now, arrivals[i])
        deadline = max(now, arrivals[i] + wait_us * 1000)
        j = i + 1
        rows = packets[i].rows
        while j < len(packets) and rows < cap:
            if arrivals[j] > deadline:
                now = deadline
                break
            now = max(now, arrivals[j])
            if rows + packets[j].rows > cap:
                break
            rows += packets[j].rows
            j += 1
        if j == len(packets) and rows < cap:
            now = deadline
        if rows not in costs:
            return {"status": "unsupported", "first_missing_rows": rows}
        now += costs[rows]
        busy += costs[rows]
        batches += 1
        merged += j - i > 1
        delays.extend(now - t for t in arrivals[i:j])
        i = j
    return dict(
        status="modeled",
        batches=batches,
        merged_batches=merged,
        busy_ns=busy,
        span_ns=now - arrivals[0],
        **stats(delays),
    )


def report(args: argparse.Namespace) -> list[dict]:
    packets, issues = load(args.logs)
    groups = defaultdict(list)
    for p in packets:
        groups[p.rows].append(p.end - p.ready)
    profile = [
        dict(kind="cost", rows=r, n=len(v), **stats(v))
        for r, v in sorted(groups.items())
    ]
    result = [
        dict(
            kind="quality",
            packets=len(packets),
            issues=dict(issues),
            rows=sum(p.rows for p in packets),
            accepted=sum(p.accepted for p in packets),
        )
    ]
    for name, start, end in [
        ("dispatch", "notify", "post"),
        ("recv", "post", "ready"),
        ("service", "ready", "end"),
        ("edge_tail", "notify", "end"),
    ]:
        durations = [getattr(p, end) - getattr(p, start) for p in packets]
        result.append(dict(kind="observed", phase=name, **stats(durations)))
    if args.bench:
        bench = json.loads(args.bench.read_text(encoding="utf-8"))
        fields = (
            "completed",
            "failed",
            "request_throughput",
            "output_throughput",
            "mean_ttft_ms",
            "median_ttft_ms",
            "p99_ttft_ms",
            "mean_tpot_ms",
            "p99_tpot_ms",
            "p99_itl_ms",
        )
        metrics = {k: bench[k] for k in fields if type(bench.get(k)) in (int, float)}
        if not metrics:
            raise ValueError("no recognized vllm bench serve metrics")
        result.append(dict(kind="bench", **metrics))
    if issues:
        return result + [dict(kind="blocked", reason="trace_quality")]
    if args.mode == "profile":
        return profile
    if args.profile:
        lines = args.profile.read_text(encoding="utf-8").splitlines()
        header, *profile = [json.loads(line) for line in lines]
        if (
            header["schema"] != "down-v1"
            or header["config"] != args.config
            or header["mode"] != "profile"
            or header["pages"] != 1
            or header["sha256"] != digest(lines[1:])
        ):
            raise ValueError("incomplete or incompatible profile")
        result.append(dict(kind="profile_source", run=header["run"]))
    costs = {
        p["rows"]: p["p50_ns"]
        for p in profile
        if p["kind"] == "cost" and p["n"] >= args.min_samples
    }
    if not all(type(v) is int and v > 0 for v in costs.values()):
        raise ValueError("invalid service cost")
    result.append(
        dict(
            kind="coverage",
            measured_shapes=len(groups),
            usable_shapes=len(costs),
            min_samples=args.min_samples,
        )
    )
    for source in ("ready", "notify"):
        for cap, wait in [
            (0, 0),
            *((cap, wait) for cap in args.rows for wait in args.wait_us),
        ]:
            result.append(
                dict(
                    kind="simulation",
                    arrival=source,
                    cap=cap,
                    wait_us=wait,
                    **replay(packets, costs, cap, wait, source),
                )
            )
    return result


def digest(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["summary", "profile"])
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument(
        "--config", required=True, help="public model/hardware/config alias"
    )
    parser.add_argument("--run", required=True, help="public experiment alias")
    parser.add_argument("--bench", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--rows", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--wait-us", type=int, nargs="+", default=[0])
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--page", type=int, default=1)
    parser.add_argument(
        "--limit", type=int, choices=range(2, 401), metavar="2..400", default=350
    )
    args = parser.parse_args()
    if any(
        not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", s) for s in (args.config, args.run)
    ):
        parser.error("use short public aliases")
    if min(args.rows + [args.min_samples]) < 1 or min(args.wait_us) < 0:
        parser.error("invalid row cap, sample count or wait")
    try:
        records = report(args)
        lines = [json.dumps(r, allow_nan=False) for r in records]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    size = args.limit - 1
    pages = math.ceil(len(lines) / size)
    if not 1 <= args.page <= pages:
        parser.error(f"page must be in 1..{pages}")
    print(
        json.dumps(
            dict(
                schema="down-v1",
                run=args.run,
                config=args.config,
                mode=args.mode,
                page=args.page,
                pages=pages,
                records=len(lines),
                sha256=digest(lines),
            )
        )
    )
    print(*lines[(args.page - 1) * size : args.page * size], sep="\n")
    if records[-1]["kind"] == "blocked":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
