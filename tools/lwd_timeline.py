# SPDX-License-Identifier: Apache-2.0
"""Compare worker traces; only join explicit flow endpoints on a common clock."""

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from lwd_runtime_trace import kind, origin, resolve

RULES = [
    ("流依赖", r"streamwait|wait_?event|wait_?stream"),
    ("记录事件", r"record_?event|eventrecord"),
    ("查询", r"(stream|event)query|query(event|stream)"),
    ("同步接口", r"synchroniz(e|ation)|streamsync|eventsync"),
    ("异步拷贝", r"memcpy.*async|memset.*async"),
    ("拷贝", r"memcpy|memset|aten::copy_"),
    ("提交", r"launchkernel|kernellaunch|execut(e|ion)async|graphreplay|graphlaunch"),
    ("通信", r"hccl|nccl|all_?reduce|all_?gather|reduce_?scatter|isend|irecv"),
    ("主机等待候选", r"\b(wait|join|acquire|synchronize|result|poll|recv)\b"),
    ("回读候选", r"tolist|aten::(item|_local_scalar_dense|nonzero|is_nonzero)"),
]
MATCH = [(label, re.compile(pattern, re.I)) for label, pattern in RULES]


def classify(name):
    for label, regex in MATCH:
        if regex.search(name):
            return label
    return kind(name)


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else data["traceEvents"]


def clean(x):
    return re.sub(r"0x[0-9a-fA-F]+", "*", " ".join(str(x).split()))[:145]


class Window:
    def __init__(self, events, steps=None):
        self.values = defaultdict(list)
        self.lines = defaultdict(Counter)
        self.cover = Counter()
        threads = defaultdict(list)
        flows = defaultdict(list)
        markers = set()
        pending = defaultdict(list)
        for e in events:
            ph = e.get("ph")
            lane = (e.get("pid"), e.get("tid"))
            if ph == "B":
                pending[lane].append(e)
                continue
            if ph == "E":
                if not pending[lane]:
                    self.cover["孤立结束"] += 1
                    continue
                begin = pending[lane].pop()
                e = dict(begin, ph="X", dur=float(e["ts"]) - float(begin["ts"]))
                ph = "X"
            if ph not in ("X", "s", "t", "f") or "ts" not in e:
                continue
            if ph == "X" and re.match(r"^(ProfilerStep|Step)#\d+", e.get("name", "")):
                markers.add(e["name"])
            threads[lane].append(e)
        self.cover["未结束"] = sum(map(len, pending.values()))
        self.steps = steps if steps is not None else len(markers)
        self.markers = len(markers)
        for lane, group in threads.items():
            self.scan(lane, group, flows)
        for chain in flows.values():
            chain.sort(key=lambda x: (x[0], "stf".index(x[1])))
            if (
                [x[1] for x in chain].count("s") != 1
                or [x[1] for x in chain].count("f") != 1
                or chain[0][1] != "s"
                or chain[-1][1] != "f"
            ):
                self.cover["残缺或重复flow"] += 1
                continue
            for left, right in zip(chain, chain[1:]):
                if left[2] == right[2]:
                    self.cover["同线程flow"] += 1
                    continue
                self.cover["跨线程flow"] += 1
                a, b = left[3], right[3]
                if not a or not b:
                    self.cover["缺端点范围"] += 1
                    continue
                loc = a[1] or ("未关联", "?")
                key = ("跨线程端点间隔", a[3] + " → " + b[3], loc[0])
                self.add(key, right[0] - left[0], loc[1])

    def add(self, key, value, line):
        self.values[key].append(value)
        self.lines[key][line] += 1
        self.cover[key[0]] += 1

    def scan(self, lane, group, flows):
        active = []
        for e in sorted(
            group,
            key=lambda x: (float(x["ts"]), x["ph"] != "X", -float(x.get("dur") or 0)),
        ):
            start = float(e["ts"])
            dur = float(e.get("dur") or 0)
            if dur < 0:
                self.cover["负时长"] += 1
                continue
            end = start + dur
            while active and active[-1][0] < start:
                active.pop()
            parent = next(
                (
                    p
                    for p in reversed(active)
                    if p[0] >= end and (p[0] > start or e["ph"] != "X")
                ),
                None,
            )
            if e["ph"] != "X":
                ids = e.get("id2") or {}
                ident = ids.get("global", ids.get("local", e.get("id")))
                if ident is None:
                    self.cover["无flow ID"] += 1
                    continue
                scope = lane[0] if "local" in ids else None
                key = (e.get("cat"), e.get("scope"), scope, str(ident))
                flows[key].append((start, e["ph"], lane, parent))
                continue
            name = clean(e.get("name", ""))
            loc = origin(str(e.get("name", "")), e.get("args") or {}, parent)
            label = classify(name)
            if dur:
                active.append((end, loc, "", name))
            if not label:
                continue
            fn, line = loc or ("未关联", "?")
            if not loc:
                self.cover["无栈"] += 1
            self.add((label, name, fn), dur, line)

    def stats(self, key):
        vals = sorted(self.values.get(key, ()))
        if not vals:
            return 0, 0, 0, "-"
        return (
            len(vals) / self.steps,
            sum(vals) / self.steps,
            vals[(95 * len(vals) - 1) // 100],
            self.lines[key].most_common(1)[0][0],
        )


def compare(a, b):
    groups = defaultdict(list)
    for key in a.values.keys() | b.values.keys():
        x, u, p, l1 = a.stats(key)
        y, v, q, l2 = b.stats(key)
        delta = v - u
        if (
            abs(x - y) < 1e-8
            and abs(delta) < max(1, 0.1 * max(u, v))
            and abs(p - q) < max(1, 0.1 * max(p, q))
        ):
            continue
        label, name, fn = key
        evidence = (
            "单侧" if not x or not y else ("频次" if abs(x - y) > 1e-8 else "等频耗时")
        )
        text = (
            f"{evidence} {x:.3g}→{y:.3g} | {u:.2f}→{v:.2f} ({delta:+.2f}) | "
            f"{p:.2f}→{q:.2f} | {fn} {l1}→{l2} {name}"
        )
        groups[label].append((abs(delta), text))
    for label, rows in sorted(groups.items()):
        print(f"[{label}] {len(rows)} 项")
        for _, text in sorted(rows, reverse=True)[:7]:
            print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--steps", nargs="+", type=int)
    args = parser.parse_args()
    if (
        len(args.files) not in (1, 2, 3)
        or args.steps
        and len(args.steps) != len(args.files)
    ):
        parser.error("A [B [C]] [--steps nA nB nC]")
    runs = []
    for path, n in zip(args.files, args.steps or [None] * len(args.files)):
        path = resolve(path)
        run = Window(load(path), n)
        print(path.name, "steps", run.steps, "标记数", run.markers, dict(run.cover))
        if not run.cover["跨线程端点间隔"]:
            print("没有可关联跨线程 flow；不能判定无异步依赖。")
        if not run.cover["同步接口"]:
            print("同步接口无覆盖，不能判定无同步。")
        runs.append(run)
    if len(runs) == 1:
        return
    if min(t.steps for t in runs) <= 0:
        parser.error("缺少步数，请用 --steps 给出真实采集步数")
    print("次数/步 | 区间 us/步 (变化) | 单次 P95 us | 函数 行号 事件")
    print("单侧需核对覆盖。frame@ 仅外围帧。含嵌套，不累加。")
    print("flow 为时间戳差，非阻塞损失；流依赖不代表 CPU 等待。")
    for i, (a, b) in enumerate(zip(runs, runs[1:])):
        print(("集中式 → 云侧", "云侧 → 优化后")[i])
        compare(a, b)


if __name__ == "__main__":
    main()
