# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Plan-driven dynamic edge_share runtime for the shared edge engine."""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .lwd_discovery import (
    LwdCloudScanner,
    LwdEdgeDiscovery,
    LwdEdgeDiscoveryService,
    lwd_get_json,
)
from .lwd_edge_driver import (
    LwdEdgeCommand,
    LwdEdgeConnectionDriver,
    LwdEdgeRuntimeConnector,
)
from .lwd_edge_runtime import LwdEdgeRuntimeAdapter
from .lwd_protocol import LwdCloudDescriptor
from .lwd_sessions import LwdEdgeMembership

if TYPE_CHECKING:
    from vllm.config.lwd.topology import (
        LwdEdgeSharePlan,
        LwdEdgeSharePlanUpdate,
        LwdTopology,
    )
    from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_engine import (
        LwdEdgeEngineCore,
    )

_LOG = logging.getLogger(__name__)
_PLAN_POLL_INTERVAL_S = 1.0


@dataclass(frozen=True)
class LwdEdgeSharePlanReloadTick:
    """WAKEUP payload: the engine thread re-reads the edge plan file."""


class _LwdSharedCloudScanner(LwdCloudScanner):
    """Share one plan-wide discovery scan across every edge link."""

    def __init__(self, discovery: Any) -> None:
        super().__init__(discovery, lwd_get_json)
        self._scan_interval_s = discovery.scan_interval_s
        self._scan_lock = threading.Lock()
        self._last_scan_at = float("-inf")
        self._last_result: tuple[LwdCloudDescriptor, ...] = ()

    def scan_once(self) -> tuple[LwdCloudDescriptor, ...]:
        with self._scan_lock:
            now = time.monotonic()
            if now - self._last_scan_at < self._scan_interval_s:
                return self._last_result
            result = super().scan_once()
            self._last_result = result
            self._last_scan_at = time.monotonic()
            return result


@dataclass
class _LwdEdgeShareLinkRuntime:
    edge_id: int
    cloud_name: str
    edge_name: str
    membership: LwdEdgeMembership
    discovery: LwdEdgeDiscovery
    service: LwdEdgeDiscoveryService


class LwdEdgeSharePlanRuntime:
    """Owns the shared engine's per-link discovery and plan updates."""

    def __init__(self, engine: LwdEdgeEngineCore) -> None:
        topology = engine.lwd_config.topology
        plan = topology.edge_share_plan
        assert plan is not None
        assert topology.discovery is not None
        self._engine = engine
        self._topology = topology
        self._plan = plan
        self._discovery = topology.discovery
        self._scanner = _LwdSharedCloudScanner(self._discovery)
        self._command_timeout_s = min(60.0, topology.control_plane.handshake_timeout_s)
        self._boot_id = uuid.uuid4().hex
        self._links: dict[int, _LwdEdgeShareLinkRuntime] = {}
        self._next_edge_id = max(plan.edge_ids) + 1
        self._runtime = LwdEdgeRuntimeAdapter(engine, edge_names=())
        self._connector = LwdEdgeRuntimeConnector(
            self._runtime,
            timeout_s=topology.control_plane.handshake_timeout_s,
        )
        self._watch_stop = threading.Event()
        self._watch_thread: threading.Thread | None = None
        self._closed = False

    @property
    def connector(self) -> LwdEdgeRuntimeConnector:
        return self._connector

    @property
    def plan(self) -> LwdEdgeSharePlan:
        return self._plan

    def start(self) -> None:
        for link in self._plan.links:
            self._create_link(link.edge, link.cloud)
        self._start_plan_watcher()
        _LOG.info(
            "[LWD] dynamic edge_share plan runtime started: edges=%s",
            list(self._plan.edge_ids),
        )

    def stop(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._watch_stop.set()
        watcher = self._watch_thread
        if watcher is not None and watcher.is_alive():
            watcher.join(timeout=5.0)
        for link in tuple(self._links.values()):
            link.service.stop()
        self._links.clear()

    def _submit(self, command: LwdEdgeCommand) -> None:
        from vllm.v1.engine import EngineCoreRequestType

        self._engine.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, command))

    def _create_link(self, edge_id: int, cloud_name: str) -> None:
        from vllm.v1.lwd_control.lwd_comm.lwd_id_adapter import (
            lwd_edge_share_instance_name,
        )

        edge_name = lwd_edge_share_instance_name(edge_id)
        if edge_id in self._links:
            raise RuntimeError(
                f"[LWD] edge_share link edge instance_id={edge_id} already exists"
            )
        membership = LwdEdgeMembership(edge_name, self._boot_id)
        driver = LwdEdgeConnectionDriver(
            self._submit,
            timeout_s=self._discovery.connect_timeout,
            command_timeout_s=self._command_timeout_s,
        )
        discovery = LwdEdgeDiscovery(
            self._scanner,
            membership,
            driver,
            remove_missing_after_s=self._discovery.remove_missing_after_s,
            release_executor=ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix=f"lwd-edge-release-{edge_id}",
            ),
            retry_max_s=self._discovery.missing_retry_max_seconds,
            cloud_names=frozenset({cloud_name}),
        )
        service = LwdEdgeDiscoveryService(
            discovery,
            scan_interval_s=self._discovery.scan_interval_s,
            missing_retry_max_seconds=self._discovery.missing_retry_max_seconds,
        )
        self._runtime.register_edge_name(edge_name)
        self._links[edge_id] = _LwdEdgeShareLinkRuntime(
            edge_id=edge_id,
            cloud_name=cloud_name,
            edge_name=edge_name,
            membership=membership,
            discovery=discovery,
            service=service,
        )
        service.start()

    def _start_plan_watcher(self) -> None:
        try:
            self._plan_mtime_ns: int | None = os.stat(
                self._engine.lwd_config.path
            ).st_mtime_ns
        except OSError:
            self._plan_mtime_ns = None
        self._watch_thread = threading.Thread(
            target=self._watch_plan_file,
            name="lwd-edge-share-plan-watch",
            daemon=True,
        )
        self._watch_thread.start()

    def _watch_plan_file(self) -> None:
        path = self._engine.lwd_config.path
        while not self._watch_stop.wait(_PLAN_POLL_INTERVAL_S):
            try:
                mtime_ns = os.stat(path).st_mtime_ns
            except OSError:
                continue
            if mtime_ns == self._plan_mtime_ns:
                continue
            self._plan_mtime_ns = mtime_ns
            from vllm.v1.engine import EngineCoreRequestType

            self._engine.input_queue.put_nowait(
                (
                    EngineCoreRequestType.WAKEUP,
                    LwdEdgeSharePlanReloadTick(),
                )
            )

    def handle_plan_reload(self) -> None:
        """Engine thread: apply one newly submitted plan file version."""
        if self._closed:
            return
        from vllm.config.lwd.topology import (
            LwdTopology,
            validate_edge_share_plan_update,
        )

        try:
            candidate = LwdTopology.from_file(self._engine.lwd_config.path)
        except ValueError as exc:
            _LOG.error("[LWD] edge_share plan rejected: invalid file: %s", exc)
            return
        except OSError as exc:
            _LOG.error("[LWD] edge_share plan rejected: unreadable file: %s", exc)
            return
        if candidate.digest == self._topology.digest:
            _LOG.info("[LWD] edge_share plan file changed with no semantic change")
            return
        try:
            update = validate_edge_share_plan_update(
                self._topology,
                candidate,
                next_edge_id=self._next_edge_id,
            )
        except ValueError as exc:
            _LOG.error("[LWD] edge_share plan rejected: %s", exc)
            return
        try:
            self._apply_update(update, candidate)
        except Exception:
            _LOG.exception("[LWD] edge_share plan update failed; keeping current plan")

    def _removed_links(
        self, update: LwdEdgeSharePlanUpdate
    ) -> list[tuple[int, str, str]]:
        from vllm.v1.lwd_control.lwd_comm.lwd_id_adapter import (
            lwd_edge_share_instance_name,
        )

        clouds = {link.edge: link.cloud for link in self._plan.links}
        return [
            (
                edge.id,
                lwd_edge_share_instance_name(edge.id),
                clouds[edge.id],
            )
            for edge in update.removed_edges
        ]

    def _link_alive(self, edge_id: int, edge_name: str, cloud_name: str) -> bool:
        link = self._links.get(edge_id)
        if link is not None and link.discovery.has_local_link_state(cloud_name):
            return True
        if any(
            cloud_id == cloud_name
            for cloud_id, _dp_idx in tuple(self._engine._lwd_runtime_connections)
        ):
            return True
        return self._connector.has_pair(edge_name, cloud_name)

    def _apply_update(
        self, update: LwdEdgeSharePlanUpdate, new_topology: LwdTopology
    ) -> bool:
        removed = self._removed_links(update)
        alive = [spec for spec in removed if self._link_alive(*spec)]
        if alive:
            _LOG.error(
                "[LWD] edge_share plan rejected: removed pair still alive: %s",
                alive,
            )
            return False
        paused: list[_LwdEdgeShareLinkRuntime] = []
        try:
            for edge_id, _edge_name, _cloud_name in removed:
                link = self._links.get(edge_id)
                if link is None:
                    continue
                link.service.pause()
                paused.append(link)
            if any(link.service.is_alive() for link in paused):
                _LOG.error(
                    "[LWD] edge_share plan rejected: could not quiesce "
                    "discovery for removed pairs"
                )
                for link in paused:
                    link.service.resume()
                return False
            alive = [spec for spec in removed if self._link_alive(*spec)]
            if alive:
                _LOG.error(
                    "[LWD] edge_share plan rejected: removed pair still alive: %s",
                    alive,
                )
                for link in paused:
                    link.service.resume()
                return False
        except Exception:
            for link in paused:
                try:
                    link.service.resume()
                except Exception:
                    _LOG.exception(
                        "[LWD] failed to resume discovery after plan rejection"
                    )
            raise
        for link in paused:
            link.service.stop()
        for edge_id, edge_name, _cloud_name in removed:
            self._links.pop(edge_id, None)
            self._runtime.unregister_edge_name(edge_name)
        for link in update.added_links:
            self._create_link(link.edge, link.cloud)
        if update.added_edges:
            self._next_edge_id += len(update.added_edges)
        self._plan = update.new_plan
        self._topology = new_topology
        _LOG.info(
            "[LWD] edge_share plan applied: +edges=%s -edges=%s",
            [edge.id for edge in update.added_edges],
            [edge.id for edge in update.removed_edges],
        )
        return True


def lwd_start_edge_share_plan(
    engine: LwdEdgeEngineCore,
) -> tuple[LwdEdgeRuntimeConnector, LwdEdgeSharePlanRuntime]:
    topology = engine.lwd_config.topology
    if not topology.is_dynamic_edge_share_plan:
        raise ValueError("[LWD] edge_share plan runtime requires an edge plan")
    if engine.lwd_config.instance_id != 0:
        raise ValueError(
            "[LWD] dynamic edge_share shared engine must run edge 0 primary"
        )
    runtime = LwdEdgeSharePlanRuntime(engine)
    runtime.start()
    return runtime.connector, runtime
