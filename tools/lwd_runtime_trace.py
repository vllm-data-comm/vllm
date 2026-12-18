# SPDX-License-Identifier: Apache-2.0
"""Compare single-worker PyTorch / Ascend Chrome traces, one file per run.

Enable vLLM torch profiler with stack collection. Use capture URL SECONDS
while requests are running. Compare matching worker traces with diff A B [C].
Times are inclusive host microseconds, not throughput loss. Chrome X spans
only. Nested spans must never be summed. Source from stack args or enclosing
Python call on the same thread. No inference from neighboring threads.
"""

import argparse
import gzip
import json
import re
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

SYNC = re.compile(
    r"^(?:aclrt|rt|cuda)(?:Synchronize(?:Stream|Device|Event)|(?:Stream|Device|Event)Synchronize)(?:WithTimeout|WithTimeOut|V2)?$",
    re.I,
)
COPY = re.compile(r"^(?:aclrt|rt|cuda)Memcpy", re.I)
SOURCE = re.compile(
    r"((?:vllm_ascend|vllm)/[^;\n():]*?\.py)(?:\(|:)(\d+)\)?\s*:?\s*([\w.<>]*)"
)


def source(text):
    found = SOURCE.search(text.replace("\\", "/"))
    if found:
        path, line, fn = found.groups()
        return path + ":" + (fn or "?"), line
    return None


def kind(name):
    api = name.split("(")[0].strip()
    if SYNC.fullmatch(api):
        return "同步API"
    if COPY.match(api):
        return "拷贝API"
    if name.startswith(("aten::", "npu::", "aclnn")):
        return "算子调用"
    if any(
        x in name.lower()
        for x in ("tolist", ".item", "__int__", "__bool__", "_tensorbase' objects>")
    ):
        return "Python调用"
    return ""


class Trace:
    def __init__(self, path, steps):
        self.count = Counter()
        self.us = Counter()
        self.lines = defaultdict(Counter)
        self.order = Counter()
        self.nsteps = 0
        self.coverage = Counter()
        self.path = path
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf8") as file:
            data = json.load(file)
        events = data if isinstance(data, list) else data["traceEvents"]
        threads = defaultdict(list)
        for e in events:
            if e.get("ph") == "X" and e.get("dur") is not None:
                threads[e.get("pid"), e.get("tid")].append(e)
        for group in threads.values():
            self.consume(group)
        if steps is not None:
            self.nsteps = steps
        if not self.count:
            raise SystemExit(f"{path}: 没有可识别的 X 事件，检查导出格式")

    def consume(self, events):
        active = []
        prev = None
        for e in sorted(events, key=lambda e: (float(e["ts"]), -float(e["dur"]))):
            start = float(e["ts"])
            dur = float(e["dur"])
            end = start + dur
            name = e.get("name", "").strip()
            while active and active[-1][0] <= start:
                active.pop()
            parent = next((p for p in reversed(active) if p[0] >= end), None)
            if name.startswith("ProfilerStep#"):
                self.nsteps += 1
                prev = None
            args = e.get("args") or {}
            loc = source(name) or source(
                str(
                    args.get("Call stack")
                    or args.get("Call Stack")
                    or args.get("call_stack")
                    or ""
                )
            )
            if not loc and parent:
                loc = parent[1]
            op = parent[2] if parent else ""
            category = kind(name)
            if category == "算子调用":
                op = name
            if dur > 0:
                active.append((end, loc, op))
            if not category:
                continue
            self.coverage[category] += 1
            if loc:
                self.coverage["有栈"] += 1
            fn, line = loc or ("未关联", "?")
            if category == "Python调用":
                name = re.sub(r"0x[0-9a-fA-F]+", "*", name)
            owner = op if category in ("同步API", "拷贝API") else ""
            key = (category, name, owner, fn)
            self.count[key] += 1
            self.us[key] += dur
            self.lines[key][line] += 1
            if category in ("同步API", "拷贝API"):
                label = (name, fn)
                if prev:
                    self.order[prev, label] += 1
                prev = label


def report(traces):
    for t in traces:
        print(t.path.name, "steps=", t.nsteps, dict(t.coverage))
        if not t.coverage["同步API"]:
            print("未见已识别同步 API；可能缺少 CANN Runtime 轨迹，不能判无同步。")
        if not t.coverage["有栈"]:
            print("未找到框架调用栈；请启用 with_stack，未关联项不能定位到源码。")
    if not all(t.nsteps > 0 for t in traces):
        raise SystemExit("缺少 ProfilerStep#，请用 --steps 逐份提供实际采集步数")
    print("次数/步 | Host 含子调用 us/步 | 热点行；相同次数公共项不列。")
    print("算子、Python 调用不能证明同步；未关联项及单侧缺失需复核覆盖。")
    for a, b in zip(traces, traces[1:]):
        print(a.path.name, "→", b.path.name)
        rows = defaultdict(list)
        for key in a.count.keys() | b.count.keys():
            x, y = [t.count[key] / t.nsteps for t in (a, b)]
            if abs(y - x) < 1e-8:
                continue
            u, v = [t.us[key] / t.nsteps for t in (a, b)]
            rows[key[0]].append((abs(v - u), key, x, y, u, v))
        for cat in ["同步API", "拷贝API", "算子调用", "Python调用"]:
            print(cat, len(rows[cat]), "项变化")
            for _, key, x, y, u, v in sorted(rows[cat], reverse=True)[:20]:
                _, name, op, fn = key
                lines = [
                    next(iter(dict(t.lines[key].most_common(1))), "-") for t in (a, b)
                ]
                print(
                    f"{x:.4g}→{y:.4g} | {u:.2f}→{v:.2f} | "
                    f"{fn} L{lines[0]}→{lines[1]} {name} {op}"
                )
        print("同线程同步/拷贝相邻顺序变化（时间顺序，非因果）")
        changes = []
        for pair in a.order.keys() | b.order.keys():
            delta = b.order[pair] / b.nsteps - a.order[pair] / a.nsteps
            if abs(delta) > 1e-8:
                changes.append((abs(delta), delta, pair))
        for _, delta, (left, right) in sorted(changes, reverse=True)[:12]:
            print(f"{delta:+.4g}/步", *left, "→", *right)


def capture(url, seconds):
    if not 0 < seconds <= 30:
        raise SystemExit("seconds must be in (0,30]")

    def post(action):
        req = urllib.request.Request(
            url.rstrip("/") + "/" + action, data=b"", method="POST"
        )
        with urllib.request.urlopen(req, timeout=300) as response:
            print(action, response.status)

    post("start_profile")
    try:
        time.sleep(seconds)
    finally:
        post("stop_profile")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("url")
    cap.add_argument("seconds", type=float)
    diff = sub.add_parser("diff")
    diff.add_argument("files", nargs="+", type=Path)
    diff.add_argument("--steps", type=int, nargs="+")
    args = parser.parse_args()
    if hasattr(args, "url"):
        capture(args.url, args.seconds)
    else:
        if len(args.files) not in (2, 3) or (
            args.steps and len(args.steps) != len(args.files)
        ):
            parser.error("diff A B [C] [--steps nA nB [nC]]")
        report(
            [
                Trace(p, n)
                for p, n in zip(args.files, args.steps or [None] * len(args.files))
            ]
        )


if __name__ == "__main__":
    main()
