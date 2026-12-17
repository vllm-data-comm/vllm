# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capacity, sticky endpoint assignment and bounded notices for HIXL."""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config.lwd import LwdTopology

from .lwd_hixl_protocol import (
    LwdHixlDP,
    LwdHixlPlane,
    LwdHixlTransferNotice,
    LwdHixlWindow,
)


class LwdHixlCapacityError(RuntimeError):
    pass


class LwdHixlSessionDrainingError(RuntimeError):
    pass


class LwdHixlEndpointNotReadyError(RuntimeError):
    pass


@dataclass(frozen=True)
class LwdHixlAllocation:
    up: LwdHixlWindow
    down: LwdHixlWindow


class LwdHixlArenaLedger:
    def __init__(
        self,
        *,
        arena_size: int,
        up_window_size: int,
        down_window_size: int,
        up_window_count: int,
        down_window_count: int,
        max_peers: int,
    ) -> None:
        if (
            min(
                arena_size,
                up_window_size,
                down_window_size,
                up_window_count,
                down_window_count,
                max_peers,
            )
            < 1
        ):
            raise ValueError("[LWD] HIXL arena geometry must be positive")
        self._up_window_size = up_window_size
        self._down_window_size = down_window_size
        self._up_window_count = up_window_count
        self._down_window_count = down_window_count
        self._connection_bytes = (
            up_window_size * up_window_count + down_window_size * down_window_count
        )
        if arena_size < max_peers * self._connection_bytes:
            raise ValueError("[LWD] HIXL arena cannot hold its configured peers")
        self._max_peers = max_peers
        self._free_slots = list(range(max_peers))
        self._allocations: dict[str, tuple[int, LwdHixlAllocation]] = {}
        self._quarantined: set[str] = set()
        self._lock = threading.Lock()

    def allocate(self, session: str) -> LwdHixlAllocation:
        with self._lock:
            existing = self._allocations.get(session)
            if existing is not None:
                return existing[1]
            if not self._free_slots:
                raise LwdHixlCapacityError("[LWD] HIXL arena has no free peer lease")
            slot = self._free_slots.pop(0)
            base = slot * self._connection_bytes
            up_size = self._up_window_size * self._up_window_count
            allocation = LwdHixlAllocation(
                LwdHixlWindow(base, self._up_window_count, self._up_window_size),
                LwdHixlWindow(
                    base + up_size,
                    self._down_window_count,
                    self._down_window_size,
                ),
            )
            self._allocations[session] = (slot, allocation)
            return allocation

    def quarantine(self, session: str) -> None:
        with self._lock:
            if session not in self._allocations:
                raise ValueError("[LWD] cannot quarantine an unknown HIXL lease")
            self._quarantined.add(session)

    def release(self, session: str) -> None:
        with self._lock:
            existing = self._allocations.get(session)
            if existing is None:
                return
            if session in self._quarantined:
                return
            slot, _ = existing
            del self._allocations[session]
            self._free_slots.append(slot)
            self._free_slots.sort()

    @property
    def used(self) -> int:
        with self._lock:
            return len(self._allocations)

    @property
    def available(self) -> bool:
        with self._lock:
            return bool(self._free_slots)

    def contains(self, session: str) -> bool:
        with self._lock:
            return session in self._allocations


@dataclass(frozen=True)
class LwdHixlLease:
    edge_name: str
    edge_boot_id: str
    tp_rank: int
    allocation: LwdHixlAllocation


class LwdHixlEndpointAllocator:
    """Allocate each new edge incarnation to the least loaded ready TP rank."""

    def __init__(
        self,
        dp: LwdHixlDP,
        plane: LwdHixlPlane,
        *,
        max_peers_per_endpoint: int,
    ) -> None:
        self._dp = dp
        self._ledgers = {
            endpoint.tp_rank: LwdHixlArenaLedger(
                arena_size=max_peers_per_endpoint
                * (plane.up_window_size * 2 + plane.down_window_size * 4),
                up_window_size=plane.up_window_size,
                down_window_size=plane.down_window_size,
                up_window_count=2,
                down_window_count=4,
                max_peers=max_peers_per_endpoint,
            )
            for endpoint in dp.endpoints
        }
        self._ready = {endpoint.tp_rank: True for endpoint in dp.endpoints}
        self._leases: dict[tuple[str, str], LwdHixlLease] = {}
        self._edges: dict[str, tuple[str, str]] = {}
        self._lock = threading.Lock()

    def prepare(self, edge_name: str, edge_boot_id: str, session: str) -> LwdHixlLease:
        with self._lock:
            incarnation = (edge_name, edge_boot_id)
            existing = self._leases.get(incarnation)
            if existing is not None:
                return existing
            if edge_name in self._edges:
                raise LwdHixlSessionDrainingError(
                    f"[LWD] previous HIXL incarnation is not released: {edge_name}"
                )
            candidates = [
                rank
                for rank, ledger in self._ledgers.items()
                if self._ready[rank] and ledger.available
            ]
            if not candidates:
                if any(self._ready.values()):
                    raise LwdHixlCapacityError(
                        "[LWD] every ready HIXL endpoint is at peer capacity"
                    )
                raise LwdHixlEndpointNotReadyError(
                    "[LWD] no HIXL endpoint is READY for a new allocation"
                )
            tp_rank = min(candidates, key=lambda rank: (self._ledgers[rank].used, rank))
            allocation = self._ledgers[tp_rank].allocate(edge_boot_id)
            lease = LwdHixlLease(edge_name, edge_boot_id, tp_rank, allocation)
            self._leases[incarnation] = lease
            self._edges[edge_name] = incarnation
            return lease

    def set_ready(self, tp_rank: int, ready: bool) -> None:
        with self._lock:
            if tp_rank not in self._ready:
                raise ValueError("[LWD] unknown HIXL TP endpoint")
            self._ready[tp_rank] = ready

    def quarantine(self, edge_name: str, edge_boot_id: str) -> None:
        with self._lock:
            lease = self._require(edge_name, edge_boot_id)
            self._ledgers[lease.tp_rank].quarantine(lease.edge_boot_id)

    def release(self, edge_name: str, edge_boot_id: str) -> None:
        with self._lock:
            lease = self._require(edge_name, edge_boot_id)
            self._ledgers[lease.tp_rank].release(edge_boot_id)
            if not self._ledgers[lease.tp_rank].contains(edge_boot_id):
                self._leases.pop((edge_name, edge_boot_id), None)
                self._edges.pop(edge_name, None)

    def _require(self, edge_name: str, edge_boot_id: str) -> LwdHixlLease:
        lease = self._leases.get((edge_name, edge_boot_id))
        if lease is None:
            raise ValueError("[LWD] unknown HIXL endpoint lease")
        return lease

    @property
    def loads(self) -> dict[int, int]:
        with self._lock:
            return {rank: ledger.used for rank, ledger in self._ledgers.items()}


class LwdHixlNoticeQueue:
    def __init__(self, *, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("[LWD] HIXL notice capacity must be positive")
        self._queue: queue.Queue[LwdHixlTransferNotice] = queue.Queue(capacity)

    def put(self, notice: LwdHixlTransferNotice) -> None:
        try:
            self._queue.put_nowait(notice)
        except queue.Full as exc:
            raise LwdHixlCapacityError("[LWD] HIXL notice queue is full") from exc

    def get_nowait(self) -> LwdHixlTransferNotice:
        try:
            return self._queue.get_nowait()
        except queue.Empty as exc:
            raise LookupError("[LWD] HIXL notice queue is empty") from exc


def lwd_hixl_plane_from_config(
    max_num_batched_tokens: int | None = None,
) -> LwdHixlPlane:
    from vllm.distributed.lwd.host.lwd_host_channels import (
        _host_plane,
        _resolve_up_block_mb,
    )

    if max_num_batched_tokens is None:
        from vllm.config import get_current_vllm_config

        max_num_batched_tokens = (
            get_current_vllm_config().scheduler_config.max_num_batched_tokens
        )
    aux_bytes = max_num_batched_tokens * 3 * 8
    return LwdHixlPlane(
        "hixl",
        _resolve_up_block_mb() * 1024 * 1024 + aux_bytes,
        _host_plane().down_buffer_size * 1024 * 1024,
    )


def lwd_hixl_dp_from_topology(
    topology: LwdTopology, dp_idx: int, arena_md_digests: tuple[str, ...] | None = None
) -> LwdHixlDP:
    from .lwd_hixl_protocol import LwdHixlEndpoint

    dp = topology.dp
    if dp is None:
        raise ValueError("[LWD] HIXL topology requires local DP endpoints")
    endpoint = dp[dp_idx]
    if endpoint.ctrl_port is None:
        raise ValueError("[LWD] HIXL cloud DP requires a control port")
    if arena_md_digests is None:
        arena_md_digests = tuple("0" * 64 for _ in range(endpoint.worker_count))
    if len(arena_md_digests) != endpoint.worker_count:
        raise ValueError("[LWD] every HIXL TP endpoint needs an arena MD digest")
    return LwdHixlDP(
        dp_idx=endpoint.dp_idx,
        addr=endpoint.addr,
        ctrl_port=endpoint.ctrl_port,
        endpoints=tuple(
            LwdHixlEndpoint(
                tp_rank,
                endpoint.addr,
                topology.hixl_data_port(endpoint, tp_rank),
                arena_md_digests[tp_rank],
            )
            for tp_rank in range(endpoint.worker_count)
        ),
    )
