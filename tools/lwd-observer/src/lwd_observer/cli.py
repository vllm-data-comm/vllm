import argparse
import json
import os
import sys
import time
from pathlib import Path

from .capture import SESSION
from .report import report, require


def control(a):
    root = a.root
    marker = root / "active"
    if a.action == "status":
        for f in sorted(root.glob("*.status")):
            print(f.name, f"age={time.time() - f.stat().st_mtime:.1f}s", f.read_text())
        return
    require(
        SESSION.fullmatch(a.session) and a.session != "active", "invalid session name"
    )
    folder = root / a.session
    if a.action == "start":
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        require(not marker.exists(), "already active; stop it first")
        folder.mkdir(mode=0o700)
        with marker.open("x", encoding="ascii") as f:
            f.write(a.session)
    else:
        require(marker.read_text().strip() == a.session, "session mismatch")
        (folder / "STOP").touch()
    until = time.monotonic() + 10
    expected = sorted(a.ranks)
    while time.monotonic() < until:
        states = {
            p.stem: json.loads(p.read_text())
            for p in root.glob("*.status")
            if time.time() - p.stat().st_mtime < 2
        }
        if a.action == "start":
            ready = sorted(
                s["dp"] for s in states.values() if s["session"] == a.session
            )
        else:
            ready = sorted(
                s["dp"]
                for tag, s in states.items()
                if (folder / (tag + ".done")).exists()
            )
        if ready == expected:
            if a.action == "stop":
                marker.unlink()
            print(a.action, folder, "DPs", ready)
            return
        time.sleep(0.1)
    raise ValueError(
        f"{a.action} not acknowledged: expected={expected} ready={ready}; check status, path and local ranks; session marker retained"
    )


def main():
    p = argparse.ArgumentParser(prog="lwd-observer")
    sub = p.add_subparsers(dest="action", required=True)
    for cmd in ("start", "stop", "status"):
        c = sub.add_parser(cmd)
        c.add_argument("--root", type=Path, default=os.getenv("LWD_OBSERVER_DIR"))
        if cmd != "status":
            c.add_argument("session")
            c.add_argument("--ranks", nargs="+", type=int, required=True)
    c = sub.add_parser("report")
    c.add_argument("folders", nargs="+", type=Path)
    c.add_argument("--dp", type=int, default=2)
    c.add_argument("--target", type=int, default=6)
    c.add_argument("--expected", type=int, required=True)
    c.add_argument("--out", type=Path, required=True)
    m = c.add_mutually_exclusive_group()
    m.add_argument("--e2e", type=Path)
    m.add_argument("--mean-ms", type=float)
    c.add_argument("--same-set", action="store_true")
    a = p.parse_args()
    try:
        if a.action == "report":
            report(a)
        else:
            require(a.root is not None, "set LWD_OBSERVER_DIR or --root")
            control(a)
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        sys.exit(f"Observer refused: {exc}")


if __name__ == "__main__":
    main()
