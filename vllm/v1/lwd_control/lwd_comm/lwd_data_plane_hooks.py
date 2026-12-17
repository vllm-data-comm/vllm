# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Data-plane link-add and link-retire hook registries (elastic
scale-out / kill-first scale-in).

The vllm repo owns the DECISION and the ORDER: the edge engine's topology
reload applies the control-plane half first, then asks the data plane to
build the connection's UCX links (or, on a shrink verdict, to retire them
permanently). The ASSEMBLY belongs to the NPU side (vllm-ascend), which
registers hooks at host-channel init; the layering rule is the pair's:
the vllm repo never imports the plugin. Add failures are refusals. Remove
 failures are reported after every hook for the current connection runs, so
 the topology baseline stays retryable. The caller owns any remaining steps
 and later connections after such a failure."""

from __future__ import annotations

import threading
from collections.abc import Callable

from vllm.config.lwd.topology import LwdDPConnection
from vllm.lwd_logger import lwd_logger

LwdDataPlaneAddHook = Callable[[LwdDPConnection], bool]
"""(connection) -> True when the connection's UCX links were built."""

LwdDataPlaneRemoveHook = Callable[[LwdDPConnection], bool | None]
"""(connection) -> permanent retirement; bool reports local IO ownership."""


_hooks: list[LwdDataPlaneAddHook] = []
_lock = threading.Lock()

_remove_hooks: list[LwdDataPlaneRemoveHook] = []
_remove_lock = threading.Lock()


def register_data_plane_add_hook(hook: LwdDataPlaneAddHook) -> None:
    """Register the data-plane link assembler (idempotent per process)."""
    with _lock:
        if hook not in _hooks:
            _hooks.append(hook)


def notify_data_plane_added(connection: LwdDPConnection) -> bool:
    """Fire every registered hook; True when one built the links."""
    with _lock:
        hooks = list(_hooks)
    built = False
    for hook in hooks:
        try:
            built = hook(connection) or built
        except Exception:
            lwd_logger.exception(
                "[LWD] data-plane add hook failed for %s",
                connection.connection_id,
            )
    return built


def register_data_plane_remove_hook(hook: LwdDataPlaneRemoveHook) -> None:
    """Register the data-plane link retirer (idempotent per process)."""
    with _remove_lock:
        if hook not in _remove_hooks:
            _remove_hooks.append(hook)


def notify_data_plane_removed(connection: LwdDPConnection) -> None:
    """Run every remove hook, then surface any failure for a later retry."""
    with _remove_lock:
        hooks = list(_remove_hooks)
    errors: list[Exception] = []
    for hook in hooks:
        try:
            hook(connection)
        except Exception as exc:
            errors.append(exc)
            lwd_logger.exception(
                "[LWD] data-plane retire hook failed for %s",
                connection.connection_id,
            )
    if errors:
        raise RuntimeError(
            f"data-plane retirement failed for {connection.connection_id}: "
            f"{len(errors)} hook(s) failed"
        ) from errors[-1]
