# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Process-local data-plane assembly and HIXL notice routing hooks."""

from __future__ import annotations

import threading
from collections.abc import Callable

from vllm.config.lwd.topology import LwdConnectionId, LwdDPConnection
from vllm.lwd_logger import lwd_logger
from vllm.v1.lwd_control.lwd_dynamic_membership.lwd_hixl_protocol import (
    LwdHixlTransferNotice,
)

LwdDataPlaneAddHook = Callable[[LwdDPConnection], bool]
"""(connection) -> True when the connection's UCX links were built."""


_hooks: list[LwdDataPlaneAddHook] = []
_lock = threading.Lock()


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


LwdHixlNoticeHook = Callable[[LwdHixlTransferNotice], None]
_hixl_receivers: dict[LwdConnectionId, LwdHixlNoticeHook] = {}
_hixl_senders: dict[LwdConnectionId, LwdHixlNoticeHook] = {}


def register_hixl_notice_receiver(
    connection: LwdConnectionId, hook: LwdHixlNoticeHook
) -> None:
    with _lock:
        _hixl_receivers[connection] = hook


def register_hixl_notice_sender(
    connection: LwdConnectionId, hook: LwdHixlNoticeHook
) -> None:
    with _lock:
        _hixl_senders[connection] = hook


def lwd_dispatch_hixl_notice(
    connection: LwdConnectionId, notice: LwdHixlTransferNotice
) -> bool:
    with _lock:
        hook = _hixl_receivers.get(connection)
    if hook is None:
        return False
    hook(notice)
    return True


def lwd_send_hixl_notice(
    connection: LwdConnectionId, notice: LwdHixlTransferNotice
) -> None:
    with _lock:
        hook = _hixl_senders.get(connection)
    if hook is None:
        raise RuntimeError(f"[LWD] no HIXL notice sender for {connection}")
    hook(notice)


def lwd_clear_hixl_notice_hooks(connection: LwdConnectionId) -> None:
    with _lock:
        _hixl_receivers.pop(connection, None)
        _hixl_senders.pop(connection, None)
