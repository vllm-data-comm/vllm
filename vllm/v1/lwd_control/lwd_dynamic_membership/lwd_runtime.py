# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cloud startup and local-DP selection for dynamic membership."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from .lwd_hixl_protocol import LwdHixlDescriptor
from .lwd_sessions import LwdLocalCloud

if TYPE_CHECKING:
    from vllm.config.lwd.topology import LwdDP


def lwd_local_dps(
    cloud_dps: Sequence[LwdDP], data_parallel_rank: int, data_parallel_size_local: int
) -> tuple[LwdDP, ...]:
    """Select this process's DP slice without inferring identity from an IP."""
    end = data_parallel_rank + data_parallel_size_local
    if data_parallel_rank < 0 or data_parallel_size_local < 0 or end > len(cloud_dps):
        raise ValueError("[LWD] local DP range is outside the cloud descriptor")
    return tuple(cloud_dps[data_parallel_rank:end])


class LwdCloudStartup:
    """Release DP0 discovery only after every cloud DP reports initialized."""

    def __init__(self, cloud: LwdLocalCloud, dp_indices: Sequence[int]) -> None:
        self._cloud = cloud
        self._expected = frozenset(dp_indices)
        self._ready: set[int] = set()
        self._materials: dict[int, tuple[str, ...]] = {}
        self._lock = threading.Lock()

    def mark_dp_ready(
        self, dp_idx: int, *, arena_md_digests: tuple[str, ...] | None = None
    ) -> None:
        with self._lock:
            if dp_idx not in self._expected:
                raise ValueError(f"[LWD] unknown DP in startup report: {dp_idx}")
            if isinstance(self._cloud.descriptor, LwdHixlDescriptor):
                if arena_md_digests is None:
                    raise ValueError("[LWD] HIXL startup requires arena MD digests")
                previous = self._materials.get(dp_idx)
                if previous is not None and previous != arena_md_digests:
                    raise ValueError("[LWD] HIXL endpoint material cannot change")
                dp = self._cloud.descriptor.dp[dp_idx]
                if len(arena_md_digests) != len(dp.endpoints):
                    raise ValueError("[LWD] HIXL startup is missing a TP endpoint")
                endpoints = tuple(
                    replace(endpoint, arena_md_digest=digest)
                    for endpoint, digest in zip(
                        dp.endpoints, arena_md_digests, strict=True
                    )
                )
                dps = list(self._cloud.descriptor.dp)
                dps[dp_idx] = replace(dp, endpoints=endpoints)
                self._cloud.descriptor = replace(self._cloud.descriptor, dp=tuple(dps))
                self._materials[dp_idx] = arena_md_digests
            elif arena_md_digests is not None:
                raise ValueError("[LWD] v1 startup has no HIXL endpoint material")
            self._ready.add(dp_idx)
            if self._ready == self._expected:
                self._cloud.set_self_ready()
