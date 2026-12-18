# SPDX-License-Identifier: Apache-2.0
"""Compare three single-engine traces locally; stdout is the bounded report."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def load(path, role):
    rows = []
    with path.open(encoding="ascii") as f:
        for i, line in enumerate(f, 1):
            r = json.loads(line)
            if (
                r["v"] != 1
                or r["role"] != role
                or r["i"] != i
                or not (0 < r["start"] <= r["submit"] <= r["harvest"] <= r["end"])
                or (rows and r["end"] <= rows[-1]["end"])
            ):
                raise ValueError(f"{role}: invalid order or schema at {i}")
            if role == "edge" and not 0 < r["notify"] <= r["submit"]:
                raise ValueError(f"edge: missing notification at {i}")
            if rows:
                r["gap"] = (r["end"] - rows[-1]["end"]) / 1e6
            rows.append(r)
    if len(rows) < 20:
        raise ValueError(f"{role}: need >=20 completions")
    return rows


def dist(xs):
    x = sorted(xs)
    return " ".join(
        f"{v:.4f}"
        for v in (mean(x), *(x[round(q * (len(x) - 1))] for q in (0.5, 0.95, 0.99, 1)))
    )


def metrics(rows):
    n = len(rows)
    seconds = sum(r["gap"] for r in rows) / 1000
    tokens = sum(r["tokens"] for r in rows)
    producers = sum(r["producers"] for r in rows)
    return dict(
        events_s=n / seconds,
        tok_event=tokens / n,
        tok_s=tokens / seconds,
        producers_event=producers / n,
        tok_producer=tokens / producers if producers else 0,
    )


def phase(r):
    if not r["prompt"]:
        return "decode"
    return "prefill" if r["prompt"] == r["rows"] else "mixed"


def describe(all_rows, trim):
    role = all_rows[0]["role"]
    lo = int(len(all_rows) * trim)
    rows = all_rows[lo + 1 : len(all_rows) - lo]
    print(
        role,
        "full events",
        len(all_rows),
        "tokens",
        sum(r["tokens"] for r in all_rows),
        "finished",
        sum(r["finished"] for r in all_rows),
    )
    print(
        role,
        "window (start,end]",
        lo + 1,
        len(all_rows) - lo,
        "seconds",
        round(sum(r["gap"] for r in rows) / 1000, 3),
    )
    stats = metrics(rows)
    print(role, *(f"{k}={v:.5f}" for k, v in stats.items()))
    for key in ("gap", "tokens", "producers"):
        print(role, key, dist(r[key] for r in rows))
    for name, a, b in [
        ("schedule", "start", "submit"),
        ("inflight", "submit", "harvest"),
        ("update", "harvest", "end"),
    ]:
        print(role, name, dist((r[b] - r[a]) / 1e6 for r in rows))
    if role == "edge":
        print(role, "queue_before_enqueue", dist(r["depth"] for r in rows))
        for key in ("submit", "end"):
            print(
                role,
                "notify_to_" + key,
                dist((r[key] - r["notify"]) / 1e6 for r in rows),
            )
    else:
        for p in ("decode", "mixed", "prefill"):
            group = [r for r in rows if phase(r) == p]
            if group:
                print(
                    role,
                    p,
                    len(group),
                    "completion_gap_ms",
                    dist(r["gap"] for r in group),
                )
                for k in ("batch", "rows", "prompt", "draft", "producers", "tokens"):
                    print(role, p, k, dist(r[k] for r in group))
    for j in range(5):
        part = rows[len(rows) * j // 5 : len(rows) * (j + 1) // 5]
        print(
            role, "segment", j + 1, *(f"{k}={v:.4f}" for k, v in metrics(part).items())
        )
        if role == "edge":
            print(
                "edge segment",
                j + 1,
                "notify_to_end_ms",
                dist((r["end"] - r["notify"]) / 1e6 for r in part),
            )
    return stats, rows


def shapes(rows):
    groups = defaultdict(list)
    for r in rows:
        if phase(r) == "decode":
            key = (r["batch"], r["rows"], r["draft"], r["context"] // r["batch"] // 512)
            groups[key].append(r)
    return groups


def packets(rows):
    data = {}
    for r in rows:
        seq = r["seq"]
        if seq is None and not r["tokens"]:
            continue
        if not isinstance(seq, int) or seq in data:
            raise ValueError("missing or duplicate DOWN seq")
        data[seq] = r["tokens"]
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("central", "cloud", "edge"):
        parser.add_argument("--" + role, type=Path, required=True)
    parser.add_argument(
        "--trim", type=float, default=0.15, help="fraction of completion count per end"
    )
    args = parser.parse_args()
    if not 0 <= args.trim <= 0.35:
        parser.error("trim must be in [0,.35]")
    central, cloud, edge = [
        load(getattr(args, k), k) for k in ("central", "cloud", "edge")
    ]
    print(
        "step-v1 trim_each_end",
        args.trim,
        "time_ms; distributions: mean p50 p95 p99 max",
    )
    c, cr = describe(central, args.trim)
    g, gr = describe(cloud, args.trim)
    describe(edge, args.trim)
    a, b = packets(cloud), packets(edge)
    missing = len(a.keys() - b.keys())
    extra = len(b.keys() - a.keys())
    changed = sum(a[k] != b[k] for k in a.keys() & b.keys())
    print("DOWN missing extra token_mismatch", missing, extra, changed)
    if missing or extra or changed or not a:
        raise ValueError("DOWN reconciliation failed; check full captures")
    if not c["tok_s"] or not g["tok_s"]:
        raise ValueError("no window tokens")
    for key in c:
        print("cloud/central", key, round(g[key] / c[key], 6))
    # Symmetric decomposition of delta in the product rate * yield.
    for k, j in [("events_s", "tok_event"), ("tok_event", "events_s")]:
        print(
            "central_minus_cloud_tok_s_from",
            k,
            round((c[k] - g[k]) * (c[j] + g[j]) / 2, 4),
        )
    x, y = shapes(cr), shapes(gr)
    common = [k for k in x.keys() & y.keys() if min(len(x[k]), len(y[k])) >= 10]
    print(
        "matched_decode_events central cloud",
        sum(len(x[k]) for k in common),
        sum(len(y[k]) for k in common),
        "of",
        sum(map(len, x.values())),
        sum(map(len, y.values())),
    )
    print(
        "decode batch rows draft ctx512 | central/cloud: n gap_ms tokens"
    )
    for k in sorted(common, key=lambda k: (-len(y[k]), k))[:30]:
        print(
            *k,
            *(
                f"{len(d[k])} {mean(r['gap'] for r in d[k]):.4f} "
                f"{mean(r['tokens'] for r in d[k]):.4f}"
                for d in (x, y)
            ),
        )
    print("END step-v1")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as e:
        raise SystemExit(f"INVALID: {e}") from e
