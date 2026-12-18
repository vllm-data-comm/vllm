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


def origin(name, args, parent):
    call = str(args.get("CallFrom", "")).replace(chr(92), "/")
    # Python function events carry the caller's line, not the callee's body.
    # Only a directly invoked builtin can attribute that line to an op.
    if name.startswith(("<built-in", "<method", "<slot wrapper")):
        match = re.search(r"([^/]+[.]py):(\d+)$", call)
        if match:
            file, line = match.groups()
            direct = source(call)
            if direct or "/" not in call:
                path = direct[0].rsplit(":", 1)[0] if direct else file
                fn = "?"
                if parent and parent[1]:
                    caller = parent[1][0].rsplit(":", 1)
                    if caller[0].split("/")[-1] == file:
                        path, fn = caller
                return path + ":" + fn, line
    for key in ("Call stack", "Call Stack", "call_stack", "Python stack", "Stack"):
        loc = source(str(args.get(key, "")))
        if loc:
            return loc
    local = source(name)
    short = re.fullmatch(r"([^/\\]+[.]py)\((\d+)\): (.+)", name)
    if short and not local:
        file, line, fn = short.groups()
        local = file + ":" + fn, line
    if local:
        return local[0], "frame@" + local[1]
    return parent[1] if parent else None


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
        self.step_ids = set()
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
            if re.match(r"^(?:ProfilerStep|Step)#\d+", name):
                self.step_ids.add(name)
                self.nsteps = len(self.step_ids)
                prev = None
            args = e.get("args") or {}
            loc = origin(name, args, parent)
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
    print("L数字=调用栈行；frame@=外围帧，不能确定触发行。短文件名可能重名。")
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
        for cat in ["同步API", "拷贝API"]:
            if bool(a.coverage[cat]) != bool(b.coverage[cat]):
                print(cat, "仅单侧可见，先核实采集级别；差值不代表已消除")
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


def selfcheck():
    import tempfile

    import torch
    from torch.profiler import ProfilerActivity, profile, record_function

    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for extra in (False, True, False):
            path = Path(tmp) / f"{len(paths)}.json"
            paths.append(path)
            with profile(activities=[ProfilerActivity.CPU], with_stack=True) as prof:
                for idx in range(3):
                    with record_function(f"ProfilerStep#{idx}"):
                        values = torch.arange(4)
                        int(values[0])
                        if extra:
                            values.nonzero().flatten().tolist()
                            int(values[1])
            prof.export_chrome_trace(str(path))
        traces = [Trace(p, None) for p in paths]
        for op, want in [("aten::nonzero", [0, 3, 0]), ("aten::item", [3, 6, 3])]:
            got = [sum(v for k, v in t.count.items() if k[1] == op) for t in traces]
            if got != want:
                raise SystemExit(f"{op}: {got} != {want}")
        import inspect

        lines, first = inspect.getsourcelines(selfcheck)
        expected = str(
            first
            + next(
                i
                for i, line in enumerate(lines)
                if line.strip().startswith("values.nonzero(")
            )
        )
        for label in ("aten::nonzero", "tolist"):
            hits = sum(
                counter[expected]
                for k, counter in traces[1].lines.items()
                if label in k[1]
            )
            if hits != 3:
                raise SystemExit(f"{label}: 直接代码行不完整 {hits}/3；检查栈支持")
        report(traces)
        print("PASS CPU Tensor 差分；不代表 NPU 同步已验证")


def npucheck(directory):
    import torch
    import torch_npu

    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    api = torch_npu.profiler
    data = torch.arange(16, device="npu")
    torch.npu.synchronize()
    config = api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level1)
    with api.profile(
        activities=[api.ProfilerActivity.CPU, api.ProfilerActivity.NPU],
        with_stack=True,
        experimental_config=config,
        on_trace_ready=api.tensorboard_trace_handler(str(directory)),
    ) as prof:
        for i in range(3):
            data.nonzero().flatten().tolist()
            int(data[0])
            torch.npu.synchronize()
            prof.step()
    files = list(directory.rglob("trace_view.json"))
    if len(files) != 1:
        raise SystemExit(
            f"未找到唯一 trace_view.json，等待导出完成后运行 inspect {directory}"
        )
    inspect_trace(files[0], True)


def resolve(path):
    if path.is_file():
        return path
    files = sorted(
        p
        for p in path.rglob("*")
        if p.is_file()
        and p.name.endswith(
            (
                "trace_view.json",
                "trace_view.json.gz",
                ".pt.trace.json",
                ".pt.trace.json.gz",
            )
        )
    )
    if len(files) != 1:
        for idx, file in enumerate(files[:40]):
            print(idx, file)
        raise SystemExit(
            f"{path}: {len(files)} 份轨迹。请指定相同角色和 rank 的单个文件"
        )
    return files[0]


def inspect_trace(path, strict=False):
    t = Trace(resolve(path), None)
    print(t.path, "steps=", t.nsteps, dict(t.coverage))
    sync = linked = 0
    for key, num in t.count.items():
        if key[0] == "同步API":
            sync += num
            if key[3] != "未关联":
                linked += num
    print(f"同步 API {sync}，同线程或自带栈关联 {linked}")
    for key, n in sorted(
        t.count.items(), key=lambda item: (item[0][0] != "同步API", -item[1])
    )[:20]:
        print(n, *key, t.lines[key].most_common(2))
    if not sync or not linked:
        print("同步定位覆盖不足；不能据此判断业务无同步。")
        if strict:
            raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    sub.add_parser("selfcheck").set_defaults(check=True)
    for command in ("npucheck", "inspect"):
        mode = sub.add_parser(command)
        mode.add_argument("path", type=Path)
        mode.set_defaults(action=command)
    cap = sub.add_parser("capture")
    cap.add_argument("url")
    cap.add_argument("seconds", type=float)
    diff = sub.add_parser("diff")
    diff.add_argument("files", nargs="+", type=Path)
    diff.add_argument("--steps", type=int, nargs="+")
    args = parser.parse_args()
    if getattr(args, "action", None) == "npucheck":
        npucheck(args.path)
    elif getattr(args, "action", None) == "inspect":
        inspect_trace(args.path)
    elif hasattr(args, "check"):
        selfcheck()
    elif hasattr(args, "url"):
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
