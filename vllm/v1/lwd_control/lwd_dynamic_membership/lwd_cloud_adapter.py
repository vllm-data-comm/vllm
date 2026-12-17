# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real cloud Engine seams used by the dynamic membership state machine."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from .lwd_hixl_protocol import LwdHixlDPTransport, LwdHixlPrepareRequest
from .lwd_hixl_runtime import (
    LwdHixlEndpointAllocator,
    LwdHixlLease,
    lwd_hixl_dp_from_topology,
    lwd_hixl_plane_from_config,
)
from .lwd_protocol import (
    LwdConnectionKey,
    LwdRequestOwnershipError,
)
from .lwd_wire import LwdAnyPrepareRequest

if TYPE_CHECKING:
    from vllm.config.lwd import LwdConnectionId, LwdDPConnection
    from vllm.v1.lwd_control.control_cloud_scheduler.lwd_cloud_engine import (
        LwdCloudEngineCoreMixin,
    )


class LwdCloudEngineAdapter:
    """Keep Worker RPC, MQ ownership and ZMQ revocation on the Engine thread."""

    def __init__(self, engine: LwdCloudEngineCoreMixin) -> None:
        self._engine = engine
        self._allocator: LwdHixlEndpointAllocator | None = None
        self._leases: dict[LwdConnectionKey, LwdHixlLease] = {}
        self._transports: dict[LwdConnectionKey, LwdHixlDPTransport] = {}
        topology = engine.lwd_config.topology
        if topology.is_hixl_comm:
            self._allocator = LwdHixlEndpointAllocator(
                lwd_hixl_dp_from_topology(topology, engine._lwd_engine_index),
                lwd_hixl_plane_from_config(),
                max_peers_per_endpoint=(
                    topology.deployment.data_plane_hixl.max_peers_per_endpoint
                ),
            )

    def key(self, request: LwdAnyPrepareRequest) -> LwdConnectionKey:
        return LwdConnectionKey(
            request.edge_name, request.cloud_name, self._engine._lwd_engine_index
        )

    def _connection(self, key: LwdConnectionKey) -> LwdDPConnection:
        connection = self._engine._lwd_dynamic_connection(key.edge_name)
        expected = (key.cloud_name, key.dp_idx)
        actual = (
            connection.connection_id.cloud_id,
            connection.connection_id.dp_idx,
        )
        if actual != expected:
            raise ValueError(
                f"[LWD] dynamic connection {actual} does not belong to {expected}"
            )
        return connection

    @staticmethod
    def _require_one_worker(
        operation: str,
        connection_id: LwdConnectionId,
        results: list[Any],
        *,
        allow_absent: bool = False,
    ) -> None:
        present = sum(result is True for result in results)
        if (present != 1 and not (allow_absent and present == 0)) or any(
            result not in (None, True) for result in results
        ):
            raise RuntimeError(
                f"[LWD] dynamic Host {operation} for {connection_id} requires "
                f"exactly one Worker endpoint; results={results!r}"
            )

    def prepare_connection(
        self, request: LwdAnyPrepareRequest, key: LwdConnectionKey
    ) -> None:
        if request.cloud_name != self._engine.lwd_config.instance.name:
            raise ValueError("[LWD] internal PREPARE reached the wrong cloud")
        if isinstance(request, LwdHixlPrepareRequest):
            self._prepare_hixl_connection(request, key)
            return
        connection = self._connection(key)
        results = self._engine.model_executor.collective_rpc(
            "lwd_build_runtime_connection", args=(connection,)
        )
        self._require_one_worker("build", connection.connection_id, results)
        self._finish_prepare(request, connection.connection_id)

    def _prepare_hixl_connection(
        self, request: LwdHixlPrepareRequest, key: LwdConnectionKey
    ) -> None:
        if self._allocator is None:
            raise RuntimeError("[LWD] HIXL endpoint allocator is not configured")
        lease = self._allocator.prepare(
            request.edge_name, request.edge_boot_id, request.session
        )
        self._leases[key] = lease
        from vllm.v1.engine import EngineCoreRequestType
        from vllm.v1.lwd_control.lwd_comm.lwd_data_plane_hooks import (
            register_hixl_notice_sender,
        )

        connection_id = self._connection(key).connection_id
        register_hixl_notice_sender(
            connection_id,
            lambda notice: self._engine.input_queue.put_nowait(
                (EngineCoreRequestType.WAKEUP, (connection_id, notice))
            ),
        )
        try:
            connection = self._connection(key)
            local_dp = self._engine.lwd_config.instance.dp[key.dp_idx]
            data_port = self._engine.lwd_config.topology.hixl_data_port(
                local_dp, lease.tp_rank
            )
            connection = replace(
                connection, cloud=replace(connection.cloud, data_port=data_port)
            )
            results = self._engine.model_executor.collective_rpc(
                "lwd_build_runtime_connection",
                args=(connection, request.session, lease.allocation),
            )
            transports = [result for result in results if result is not None]
            if len(transports) != 1 or not isinstance(
                transports[0], LwdHixlDPTransport
            ):
                raise RuntimeError(
                    "[LWD] dynamic HIXL build requires exactly one Worker transport"
                )
            transport = transports[0]
            expected = (
                key.dp_idx,
                lease.tp_rank,
                lease.allocation.up.offset,
                lease.allocation.down.offset,
            )
            actual = (
                transport.dp_idx,
                transport.tp_rank,
                transport.up_offset_bytes,
                transport.down_offset_bytes,
            )
            if actual != expected:
                raise RuntimeError("[LWD] Worker returned the wrong HIXL peer lease")
            self._transports[key] = transport
            self._finish_prepare(request, connection.connection_id)
        except Exception:
            self._allocator.quarantine(request.edge_name, request.edge_boot_id)
            raise

    def _finish_prepare(
        self, request: LwdAnyPrepareRequest, connection_id: LwdConnectionId
    ) -> None:
        self._engine._lwd_wire_runtime_hint_mq(connection_id)
        if connection_id not in self._engine._lwd_done_mqs:
            raise RuntimeError(
                f"[LWD] dynamic data-plane MQ wiring failed for {connection_id}"
            )
        results = self._engine.model_executor.collective_rpc(
            "lwd_reset_peer_connection", args=(connection_id,)
        )
        self._require_one_worker("reset", connection_id, results)
        from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import (
            LwdLinkRegistration,
        )

        self._engine._lwd_control_plane.allow_dynamic_edge(
            LwdLinkRegistration(
                edge_name=request.edge_name,
                edge_boot_id=request.edge_boot_id,
                session_id=request.session,
                cloud_name=request.cloud_name,
                cloud_boot_id=request.cloud_boot_id,
                descriptor_revision=request.descriptor_revision,
                capability_digest=request.capability_digest,
            )
        )

    def wait_connection(self, key: LwdConnectionKey) -> None:
        connection_id = self._connection(key).connection_id
        results = self._engine.model_executor.collective_rpc(
            "lwd_wait_runtime_connection", args=(connection_id, 0.0)
        )
        self._require_one_worker("wait", connection_id, results)

    def report_ready(self, request: LwdAnyPrepareRequest, dp_idx: int) -> bool:
        return self._report("membership_ready", request, dp_idx)

    def report_released(self, request: LwdAnyPrepareRequest, dp_idx: int) -> bool:
        return self._report("membership_released", request, dp_idx)

    def _report(self, kind: str, request: LwdAnyPrepareRequest, dp_idx: int) -> bool:
        event_queue = self._engine.cloud_control_event_queue
        if event_queue is None:
            raise RuntimeError("[LWD] dynamic membership has no DP report queue")
        event: dict[str, Any] = {"type": kind, "request": request, "dp_idx": dp_idx}
        transport = self._transports.get(self.key(request))
        if kind == "membership_ready" and transport is not None:
            event["transport"] = transport
        event_queue.put(event)
        return False

    def report_timed_out(self, request: LwdAnyPrepareRequest, dp_idx: int) -> bool:
        return self._report("membership_timeout", request, dp_idx)

    def stale_peers(self, timeout_s: float) -> set[str]:
        plane = self._engine._lwd_control_plane
        return {peer.instance_id for peer in plane.stale_peers(timeout_s)}

    def retire_requests(self, key: LwdConnectionKey) -> None:
        self._engine._lwd_retire_connection_requests(
            self._connection(key).connection_id
        )

    def expire_connection(self, key: LwdConnectionKey) -> None:
        connection_id = self._connection(key).connection_id
        self._engine._lwd_retire_connection_requests(connection_id)
        request_ids = self._engine._lwd_ledger.expire_connection(
            connection_id,
            lambda request_id: self._owns_request(key, request_id),
        )
        active_ids = [
            request_id
            for request_id in request_ids
            if request_id in self._engine.scheduler.requests
        ]
        if active_ids:
            self._engine.abort_requests(active_ids)

    def connection_idle(self, key: LwdConnectionKey) -> bool:
        self._engine._lwd_drain_irecv_completions()
        connection_id = self._connection(key).connection_id
        ledger = self._engine._lwd_ledger
        if ledger.pending_seqnos.get(connection_id):
            return False
        if any(
            self._engine._lwd_connection_of(peer) == connection_id
            for peer in ledger.request_routes.values()
        ):
            return False
        if any(
            self._owns_request(key, request_id)
            for request_id in self._engine.scheduler.requests
        ):
            return False
        if any(
            self._owns_request(key, request_id)
            for request_id in ledger.retired_pending_add
        ):
            return False
        for notify in self._engine.scheduler.pending_c2e:
            for request_id in notify.req_ids:
                peer = ledger.request_routes.get(
                    request_id
                ) or ledger.retired_routes.get(request_id)
                if peer is None:
                    if self._owns_request(key, request_id):
                        return False
                elif self._engine._lwd_connection_of(peer) == connection_id:
                    return False
        return True

    @staticmethod
    def _owns_request(key: LwdConnectionKey, request_id: str) -> bool:
        try:
            key.request_parts(request_id)
        except LwdRequestOwnershipError:
            return False
        except ValueError:
            return True
        return True

    def remove_connection(self, key: LwdConnectionKey) -> None:
        connection_id = self._connection(key).connection_id
        if key in self._leases:
            from vllm.v1.lwd_control.lwd_comm.lwd_data_plane_hooks import (
                lwd_clear_hixl_notice_hooks,
            )

            lwd_clear_hixl_notice_hooks(connection_id)
        results = self._engine.model_executor.collective_rpc(
            "lwd_remove_runtime_connection", args=(connection_id,)
        )
        self._require_one_worker("remove", connection_id, results, allow_absent=True)
        for queues in (self._engine._lwd_hint_mqs, self._engine._lwd_done_mqs):
            mq = queues.pop(connection_id, None)
            if mq is not None:
                mq.shutdown()
        ledger = self._engine._lwd_ledger
        ledger.retired_routes = {
            request_id: peer
            for request_id, peer in ledger.retired_routes.items()
            if self._engine._lwd_connection_of(peer) != connection_id
        }
        ledger.latest_seqnos.pop(connection_id, None)
        ledger.failed_connections.discard(connection_id)
        self._engine._lwd_seen_connections.discard(connection_id)
        self._engine._lwd_edges = {
            peer
            for peer in self._engine._lwd_edges
            if self._engine._lwd_connection_of(peer) != connection_id
        }
        lease = self._leases.pop(key, None)
        if lease is not None and self._allocator is not None:
            self._allocator.release(lease.edge_name, lease.edge_boot_id)
        self._transports.pop(key, None)

    def revoke_connection(self, key: LwdConnectionKey) -> None:
        self._engine._lwd_control_plane.revoke_dynamic_edge(key.edge_name)
