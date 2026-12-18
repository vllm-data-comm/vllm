# SPDX-License-Identifier: Apache-2.0
"""LWD runtime comparison. Python 3.10+; no pip dependencies.

Run: uv run --no-project python lwd_prof.py run DIR -- bash serve.sh
After warmup: ... window DIR 30 (during steady load); repeat with fresh
DIR for each variant. Optional: ... window DIR 3 --detail (Python 3.12+).
Report: ... report A B [C] [--edge E [F]] [--bench a.json b.json c.json]
Use vllm bench serve --save-result without profiling for --bench.
A=central B=cloud C=optimized cloud E=edge F=optimized edge.
Use separate, fresh directories per host/role/run. Merge node subdirs
under the corresponding role before reporting. Only compare like workloads.
"""

import argparse
import json
import os
import random
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path


def location(code):
    path = code.co_filename.replace("\\", "/")
    for package in ("vllm_ascend", "vllm"):
        marker = "/" + package + "/"
        if marker in path:
            rest = path.rsplit(marker, 1)[1]
            if rest.endswith(".py") and not rest.startswith(
                ("tools/", "tests/", ".venv/")
            ):
                return (
                    package
                    + "/"
                    + rest
                    + ":"
                    + getattr(code, "co_qualname", code.co_name)
                )
    return ""


def context(frame):
    # Only host metadata. Never read tensor values or materialize device data.
    while frame:
        if frame.f_code.co_name in (
            "execute_model",
            "_execute_model",
            "sample_tokens",
            "prepare_inputs",
            "_prepare_inputs",
            "update_from_output",
        ):
            out = frame.f_locals.get("scheduler_output")
            counts = getattr(out, "num_scheduled_tokens", None)
            if (
                isinstance(counts, dict)
                and counts
                and all(type(x) is int for x in counts.values())
            ):
                n = len(counts)
                total = sum(counts.values())
                phase = (
                    "admit"
                    if getattr(out, "scheduled_new_reqs", None)
                    else ("single" if total == n else "multi")
                )
                return f"{phase}/n{n}/t{total}"
        frame = frame.f_back
    return "other"


def sample(seconds):
    samples = Counter()
    cache = {}
    ticks = 0
    me = threading.get_ident()
    rng = random.Random()
    start = time.monotonic()
    while time.monotonic() - start < seconds:
        ticks += 1
        for tid, frame in sys._current_frames().items():
            if tid == me:
                continue
            trace = []
            cursor = frame
            while cursor:
                code = cursor.f_code
                if code not in cache:
                    cache[code] = location(code)
                if cache[code]:
                    trace.append((cache[code], cursor.f_lineno))
                cursor = cursor.f_back
            if trace:
                leaf = frame.f_code.co_name
                samples[context(frame), tuple(trace), leaf, tid] += 1
            del frame
        time.sleep(rng.uniform(0.002, 0.006))
    return dict(
        ticks=ticks,
        elapsed=time.monotonic() - start,
        samples=[[*key, v] for key, v in samples.items()],
    )


def detail(seconds):
    if not hasattr(threading, "setprofile_all_threads"):
        raise RuntimeError("detail requires CPython >=3.12")
    if sys.getprofile() or threading.getprofile():
        raise RuntimeError("another profile hook active")
    me = threading.get_ident()
    stacks = defaultdict(list)
    stats = defaultdict(lambda: [0, 0, 0, 0])
    cache = {}
    errors = []

    def hook(f, event, arg):
        tid = threading.get_ident()
        if tid == me or errors:
            return
        try:
            code = f.f_code
            if code not in cache:
                cache[code] = location(code)
            name = cache[code]
            if not name:
                return
            stack = stacks[tid]
            c = event.startswith("c_")
            token = (id(f), c)
            if event in ("call", "c_call"):
                caller = f if c else f.f_back
                while caller and not location(caller.f_code):
                    caller = caller.f_back
                site = (
                    (location(caller.f_code), caller.f_lineno)
                    if caller
                    else ("root", 0)
                )
                target = (
                    name + " -> " + getattr(arg, "__qualname__", "builtin")
                    if c
                    else name
                )
                stack.append(
                    (
                        token,
                        target,
                        site,
                        time.perf_counter_ns(),
                        time.thread_time_ns(),
                        [0],
                    )
                )
            elif stack and stack[-1][0] == token:
                _, target, site, start, cpu, child = stack.pop()
                dt = time.perf_counter_ns() - start
                row = stats[target, site]
                row[0] += 1
                row[1] += dt - child[0]
                row[2] += dt
                row[3] += time.thread_time_ns() - cpu
                if stack:
                    stack[-1][-1][0] += dt
        except Exception as exc:
            errors.append(str(exc))

    start = time.monotonic()
    try:
        threading.setprofile_all_threads(hook)
        time.sleep(seconds)
    finally:
        threading.setprofile_all_threads(None)
    if errors:
        raise RuntimeError(errors[0])
    return dict(
        elapsed=time.monotonic() - start, calls=[[*k, *v] for k, v in stats.items()]
    )


def listen(root):
    seen = None
    pid = os.getpid()
    tag = f"{socket.gethostname()}-{pid}-{uuid.uuid4().hex[:8]}"
    while True:
        try:
            cmd = json.loads((root / "control").read_text(encoding="utf8"))
            if cmd["id"] != seen and time.time() < cmd["until"]:
                seen = cmd["id"]
                output = root / (tag + "-" + seen + ".profile")
                try:
                    result = (detail if cmd["detail"] else sample)(cmd["seconds"])
                    result.update(
                        rank=os.getenv("RANK", os.getenv("LOCAL_RANK", "?")),
                        window=seen,
                        seconds=cmd["seconds"],
                    )
                except Exception as exc:
                    result = dict(error=repr(exc))
                tmp = output.with_suffix(".tmp")
                tmp.write_text(json.dumps(result), encoding="utf8")
                tmp.replace(output)
        except (OSError, ValueError):
            pass
        time.sleep(0.2)


def install():
    root = Path(os.environ["LWD_PROF_ROOT"])

    def spawn():
        threading.Thread(target=listen, args=(root,), daemon=True).start()

    spawn()
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=spawn)


def launch(args):
    root = args.dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="lwd-observe-") as folder:
        # Chain any sitecustomize already installed in the serving environment.
        bootstrap = f"""import sys, runpy
sys.path.remove({folder!r})
original = sys.modules.pop('sitecustomize')
try:
    import sitecustomize
except ModuleNotFoundError as e:
    if e.name != 'sitecustomize':
        raise
    sys.modules['sitecustomize'] = original
finally:
    sys.path.insert(0, {folder!r})
runpy.run_path({str(Path(__file__).resolve())!r})['install']()
"""
        Path(folder, "sitecustomize.py").write_text(bootstrap, encoding="utf8")
        env = dict(
            os.environ,
            LWD_PROF_ROOT=str(root),
            PYTHONPATH=os.pathsep.join(filter(None, [folder, os.getenv("PYTHONPATH")])),
        )
        cmd = args.cmd
        if cmd[:1] == ["--"]:
            cmd = cmd[1:]
        if not cmd:
            raise SystemExit("missing service command")
        raise SystemExit(subprocess.call(cmd, env=env))


def window(args):
    if not 0 < args.seconds <= 300:
        raise SystemExit("window: 1..300 seconds")
    uid = uuid.uuid4().hex[:10]
    temp = args.dir / uid
    temp.write_text(
        json.dumps(
            dict(
                id=uid, seconds=args.seconds, until=time.time() + 1, detail=args.detail
            )
        ),
        encoding="utf8",
    )
    temp.replace(args.dir / "control")
    time.sleep(args.seconds + 2)
    files = list(args.dir.glob("*-" + uid + ".profile"))
    active = 0
    for p in files:
        data = json.loads(p.read_bytes())
        if "error" in data:
            print(p.name, data["error"])
        if data.get("samples") or data.get("calls"):
            active += 1
    print(f"{uid}: {active}/{len(files)} processes with framework activity")
    if not active:
        raise SystemExit("No active frames: check load, PYTHONPATH and Python version.")


class Run:
    def __init__(self, path):
        self.path = path
        self.cost = Counter()
        self.phases = Counter()
        self.ticks = Counter()
        self.sites = defaultdict(Counter)
        self.flows = Counter()
        self.calls = Counter()
        self.duration = 0
        self.proc = 0
        self.errors = 0
        self.detail_windows = {}
        self.windows = {}
        for p in path.rglob("*.profile"):
            d = json.loads(p.read_bytes())
            if "error" in d:
                self.errors += 1
                continue
            if d.get("calls"):
                self.detail_windows[d["window"]] = d["seconds"]
                for name, (caller, line), num, own, wall, cpu in d["calls"]:
                    self.calls[name] += num
                    self.sites["call", name][f"{caller}:{line}"] += num
                    for metric, value in [("self", own), ("wall", wall), ("cpu", cpu)]:
                        self.calls[metric, name] += value / 1e6
            if not d.get("samples"):
                continue
            self.proc += 1
            self.windows[d["window"]] = d["seconds"]
            ms = d["elapsed"] * 1000 / d["ticks"]
            for phase, trace, leaf, tid, count in d["samples"]:
                name, line = trace[0]
                self.phases[phase] += count * ms
                self.cost[phase, name] += count * ms
                self.ticks[phase, name] += count
                caller = (
                    " < " + trace[1][0].split(":")[-1] + ":" + str(trace[1][1])
                    if len(trace) > 1
                    else ""
                )
                self.sites[phase, name][
                    f"L{line} [{leaf}]" + caller + f" rank={d['rank']}"
                ] += count
                for fn in set(x[0] for x in trace):
                    self.flows[fn] += count * ms
        self.duration = sum(self.windows.values())
        if not self.duration:
            raise SystemExit(f"{path}: no active sampling window")

    def rate(self, name):
        return sum(v for (_, fn), v in self.cost.items() if fn == name) / self.duration

    def site(self, name):
        return max(
            (
                (v, phase, s)
                for (phase, fn), sites in self.sites.items()
                if fn == name and phase != "call"
                for s, v in sites.items()
            ),
            default=(0, "", "-"),
        )[1:]


def normalized(a, b):
    def steps(r):
        return sum(
            v
            for k, v in r.calls.items()
            if isinstance(k, str)
            and k.endswith((".execute_model", ":execute_model"))
            and " -> " not in k
            and "model_runner" in k
        )

    def fallback(r):
        return sum(
            v
            for k, v in r.calls.items()
            if isinstance(k, str)
            and k.endswith((".execute_model", ":execute_model"))
            and " -> " not in k
        )

    den = [steps(r) for r in (a, b)]
    if not all(den):
        den = [fallback(r) for r in (a, b)]
    if min(den) < 5:
        print("execute_model 样本不足，跳过归一化")
        return
    print(f"\n优先排查：按 execute_model 调用归一（{den[0]} → {den[1]}，含包装层）")
    print("调用次数/次 | 自身 ms/次 | 差值 | 函数；过滤次数和单次成本均接近的公共项")
    changes = []
    for n in a.calls.keys() | b.calls.keys():
        if not isinstance(n, str):
            continue
        x, y = [r.calls[n] / d for r, d in zip((a, b), den)]
        u, v = [r.calls["self", n] / d for r, d in zip((a, b), den)]
        if abs(x - y) < 0.1 * max(x, y) and abs(u - v) < 0.15 * max(u, v):
            continue
        if abs(v - u) >= 0.001:
            changes.append((abs(v - u), n, x, y, u, v))
    for _, n, x, y, u, v in sorted(changes, reverse=True)[:10]:
        print(f"{x:.2f}→{y:.2f} | {u:.4f}→{v:.4f} | {v - u:+.4f} | {n}")
        print(
            "  "
            + " → ".join(
                next(iter(dict(r.sites["call", n].most_common(1))), "-") for r in (a, b)
            )
        )


def compare(a, b, title):
    print("\n## " + title)
    for r in (a, b):
        print(
            f"{r.path.name}: {r.duration}s, 活跃进程窗口={r.proc}, "
            f"框架栈样本={r.ticks.total()}, 错误={r.errors}"
        )
    print("单位：所有线程合计 host ms/s；含等待，非端到端损失。* 为单侧采到。")
    if a.calls and b.calls:
        normalized(a, b)
    print("\n以下为每秒采样变化，受吞吐与线程数影响，不作为每步劣化判据。")
    names = set(a.flows) | set(b.flows)

    def rows(label, left, right, limit):
        print("\n" + label + " | 前 → 后 (差值)")
        ranked = sorted(((right(n) - left(n), n) for n in names), reverse=True)
        for sign in (1, -1):
            selected = [
                (delta, n)
                for delta, n in (ranked if sign == 1 else reversed(ranked))
                if delta * sign > 0
                and abs(delta) >= 0.5
                and abs(delta) >= 0.05 * max(left(n), right(n))
            ]
            for delta, n in selected[:limit]:
                mark = "*" if min(left(n), right(n)) == 0 else ""
                print(f"{left(n):.2f} → {right(n):.2f} ({delta:+.2f}) {mark}{n}")
                if label.startswith("函数"):
                    print("  " + " → ".join(" ".join(r.site(n)) for r in (a, b)))

    rows("函数（最内层框架帧）", a.rate, b.rate, 8)
    rows(
        "流程（包含子调用，不可相加）",
        lambda n: a.flows[n] / a.duration,
        lambda n: b.flows[n] / b.duration,
        6,
    )
    shared = (a.phases.keys() & b.phases.keys()) - {"other"}
    print(
        f"\n同形 batch：共同桶 {len(shared)}，"
        f"仅前/后 {len(a.phases.keys() - b.phases.keys())}/"
        f"{len(b.phases.keys() - a.phases.keys())}。"
        "admit=有新请求，single=每请求1 token，multi=其余。"
    )
    print("相同桶内框架栈时间占比变化（百分点，非每步耗时）")
    diffs = []
    for phase, n in a.cost.keys() | b.cost.keys():
        if phase not in shared:
            continue
        x, y = [100 * r.cost[phase, n] / r.phases[phase] for r in (a, b)]
        if abs(x - y) >= 1 and max(a.ticks[phase, n], b.ticks[phase, n]) >= 5:
            diffs.append((abs(y - x), phase, n, x, y))
    for _, phase, n, x, y in sorted(diffs, reverse=True)[:10]:
        print(f"{phase} {x:.1f}% → {y:.1f}% ({y - x:+.1f}pp) {n}")
    if a.calls and b.calls:
        print(
            "\n短追踪：次数/s | 自身ms/s | 含子调用ms/s | 含子调用CPU ms/s；"
            "仅完整调用，含追踪扰动"
        )

        def values(r, n):
            return [
                r.calls[k] / sum(r.detail_windows.values())
                for k in (n, ("self", n), ("wall", n), ("cpu", n))
            ]

        changes = []
        for n in a.calls.keys() | b.calls.keys():
            if isinstance(n, str):
                x, y = values(a, n), values(b, n)
                changes.append((abs(y[1] - x[1]), n, x, y))
        for delta, n, x, y in sorted(changes, reverse=True)[:8]:
            if delta < 0.05:
                continue
            print(" | ".join(f"{i:.2f}→{j:.2f}" for i, j in zip(x, y)) + " " + n)
            print(
                "  调用点 "
                + " → ".join(
                    next(iter(dict(r.sites["call", n].most_common(1))), "-")
                    for r in (a, b)
                )
            )


def bench(paths):
    results = [json.loads(p.read_bytes()) for p in paths]
    for k in (
        "completed",
        "total_input_tokens",
        "total_output_tokens",
        "max_concurrency",
        "request_rate",
        "num_prompts",
    ):
        values = [r.get(k) for r in results]
        if len(set(values)) != 1:
            raise SystemExit(f"压测不可比: {k} {values}")
    if any(r.get("failed") or not r.get("completed") for r in results):
        raise SystemExit("压测有失败或缺少 completed")
    print("## 独立压测：集中式 → 边云 → 优化后（正百分比为提升）")
    for key in (
        "output_throughput",
        "request_throughput",
        "mean_ttft_ms",
        "p99_ttft_ms",
        "mean_tpot_ms",
        "p99_tpot_ms",
        "mean_e2el_ms",
        "p99_e2el_ms",
    ):
        vals = [r.get(key) for r in results]
        if all(isinstance(x, (int, float)) and x > 0 for x in vals):

            def gain(i, j, vals=vals, key=key):
                return (vals[i] / vals[j] - 1) * (100 if "throughput" in key else -100)

            text = (
                " → ".join(f"{v:.3f}" for v in vals)
                + f"  边云相对集中式 {gain(1, 0):+.2f}%"
            )
            if len(vals) == 3:
                text += f"  优化收益 {gain(2, 1):+.2f}%"
                text += f"  优化后相对集中式 {gain(2, 0):+.2f}%"
            print(key, text)


def report(args):
    if len(args.runs) not in (2, 3):
        raise SystemExit("report A B [C]")
    if args.bench:
        if len(args.bench) != len(args.runs):
            raise SystemExit("one benchmark per run required")
        bench(args.bench)
    runs = list(map(Run, args.runs))
    compare(*runs[:2], "集中式 → 云侧")
    if len(runs) == 3:
        compare(*runs[1:], "云侧优化前 → 优化后")
    if args.edge:
        edges = list(map(Run, args.edge))
        if len(edges) == 2:
            compare(*edges, "边侧优化前 → 优化后")
        elif len(edges) == 1:
            e = edges[0]
            print("\n## 边侧独立热点 host ms/s")
            for n in sorted(e.flows, key=e.rate, reverse=True)[:12]:
                print(f"{e.rate(n):.2f}", n, *e.site(n))
        else:
            raise SystemExit("--edge E [F]")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subs = parser.add_subparsers(required=True)
    run = subs.add_parser("run")
    run.add_argument("dir", type=Path)
    run.add_argument("cmd", nargs=argparse.REMAINDER)
    run.set_defaults(func=launch)
    win = subs.add_parser("window")
    win.add_argument("dir", type=Path)
    win.add_argument("seconds", type=int)
    win.add_argument("--detail", action="store_true")
    win.set_defaults(func=window)
    rep = subs.add_parser("report")
    rep.add_argument("runs", type=Path, nargs="+")
    rep.add_argument("--edge", type=Path, nargs="+")
    rep.add_argument("--bench", type=Path, nargs="+")
    rep.set_defaults(func=report)
    args = parser.parse_args()
    if args.func is report:
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            report(args)
        lines = buf.getvalue().splitlines()
        print("\n".join(lines[:349]))
        if len(lines) > 349:
            print("摘要已截断，请分两次对比。")
    else:
        args.func(args)


if __name__ == "__main__":
    main()
