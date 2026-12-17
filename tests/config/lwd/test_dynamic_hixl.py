# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HIXL v2 schema and allocation tests without an NPU runtime."""

from __future__ import annotations

import hashlib
import json
import sys
from types import ModuleType
from typing import Any, cast

import pytest
from lwd_config_under_test import LwdTopology
from lwd_dynamic_membership_under_test import (
    lwd_cloud_runtime,
    lwd_discovery,
    lwd_edge_driver,
    lwd_edge_runtime,
    lwd_hixl_protocol,
    lwd_hixl_runtime,
    lwd_protocol,
    lwd_sessions,
)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _payload(role: str = "cloud") -> dict[str, Any]:
    cloud = role == "cloud"
    return {
        "deployment": {
            "scene": "lwd_cluster",
            "dynamic_membership": True,
            "data_plane_comm": "hixl",
            "data_plane_hixl": {"max_peers_per_endpoint": 8},
        },
        "feature_ctrl": {"enable_early_recv": False},
        "name": f"{role}-a",
        "dp": [
            {
                "dp_idx": 0,
                "addr": "10.30.0.23" if cloud else "10.10.0.31",
                "worker_count": 2,
                **(
                    {"coord_port": 18000, "ctrl_port": 18100, "data_port": 18200}
                    if cloud
                    else {}
                ),
            }
        ],
        "coordination": {"enabled": True, "placement_only": not cloud},
        **(
            {}
            if cloud
            else {
                "discovery": {
                    "cloud_cidrs": ["10.30.0.0/30"],
                    "coord_ports": [18000],
                }
            }
        ),
    }


def test_dynamic_hixl_uses_roce_qos_and_derives_tp_listener_ports() -> None:
    topology = LwdTopology.from_dict(_payload())

    assert topology.deployment.data_plane_hixl.max_peers_per_endpoint == 8
    assert topology.deployment.data_plane_host is None
    assert topology.qos.data_plane.traffic_class == 136
    assert topology.qos.data_plane.sl == 4
    assert topology.qos.ctrl_plane.dscp == 48
    assert topology.hixl_data_port(topology.dp[0], 1) == 18201
    assert not topology.is_host_comm

    host = _payload()
    host["deployment"].update(data_plane_comm="host", data_plane_hixl=None)
    host["deployment"]["data_plane_host"] = {"deployment": "in_process"}
    assert LwdTopology.from_dict(host).qos.data_plane.traffic_class == 138


def test_hixl_rejects_static_layout_and_legacy_or_invented_fields() -> None:
    static = _payload()
    static["deployment"].update(dynamic_membership=False, edges_num=1, clouds_num=1)
    with pytest.raises(ValueError, match="dynamic_membership"):
        LwdTopology.from_dict(static)

    for field in (
        "net_instance_id",
        "max_connections",
        "max_active_channels",
        "endpoints",
        "hixl_wire_version",
    ):
        raw = _payload()
        raw["deployment"]["data_plane_hixl"][field] = 1
        with pytest.raises(ValueError):
            LwdTopology.from_dict(raw)

    both = _payload()
    both["deployment"]["data_plane_host"] = {"deployment": "in_process"}
    with pytest.raises(ValueError, match="data_plane_host"):
        LwdTopology.from_dict(both)


def test_hixl_rejects_overlapping_tp_listener_bands() -> None:
    raw = _payload()
    raw["dp"].append(
        {
            "dp_idx": 1,
            "addr": "10.30.0.23",
            "worker_count": 2,
            "coord_port": 18001,
            "ctrl_port": 18101,
            "data_port": 18201,
        }
    )

    with pytest.raises(ValueError, match="listener.*overlap"):
        LwdTopology.from_dict(raw)


def _arena_md(tp_rank: int = 0, *, addr: int = 0x100000000) -> str:
    return json.dumps(
        {
            "version": "1.0",
            "engine_name": f"10.30.0.23:{18200 + tp_rank}",
            "listen_info": f"10.30.0.23:{18200 + tp_rank}",
            "mem": [{"addr": addr, "size": 768}],
        },
        separators=(",", ":"),
    )


def _descriptor() -> Any:
    return lwd_hixl_protocol.LwdHixlDescriptor(
        protocol_version=2,
        cloud_name="cloud-a",
        boot_id="cloud-boot-a",
        capability_digest=_digest("capability"),
        data_plane=lwd_hixl_protocol.LwdHixlPlane("hixl", 128, 64),
        dp=(
            lwd_hixl_protocol.LwdHixlDP(
                dp_idx=0,
                addr="10.30.0.23",
                ctrl_port=18100,
                endpoints=(
                    lwd_hixl_protocol.LwdHixlEndpoint(
                        0, "10.30.0.23", 18200, _digest(_arena_md(0))
                    ),
                    lwd_hixl_protocol.LwdHixlEndpoint(
                        1, "10.30.0.23", 18201, _digest(_arena_md(1))
                    ),
                ),
            ),
        ),
    )


def _request(descriptor: Any, **changes: Any) -> Any:
    fields = {
        "protocol_version": 2,
        "edge_name": "edge-a",
        "edge_boot_id": "edge-boot-a",
        "cloud_name": descriptor.cloud_name,
        "cloud_boot_id": descriptor.boot_id,
        "descriptor_revision": descriptor.descriptor_revision,
        "session": "session-a",
    }
    return lwd_hixl_protocol.LwdHixlPrepareRequest.from_dict(fields | changes)


def _transport(descriptor: Any, tp_rank: int = 0, **changes: Any) -> Any:
    fields = {
        "dp_idx": 0,
        "tp_rank": tp_rank,
        "arena_md": _arena_md(tp_rank),
        "up_window_count": 2,
        "down_window_count": 4,
        "up_offset_bytes": 0,
        "down_offset_bytes": 256,
    }
    return lwd_hixl_protocol.LwdHixlDPTransport.from_dict(
        fields | changes, descriptor=descriptor
    )


def test_v2_schema_is_strict_and_keeps_prepare_minimal() -> None:
    descriptor = _descriptor()
    decoded = lwd_hixl_protocol.LwdHixlDescriptor.from_dict(descriptor.to_dict())
    request = _request(descriptor)

    assert decoded == descriptor
    assert set(request.to_dict()) == {
        "protocol_version",
        "edge_name",
        "edge_boot_id",
        "cloud_name",
        "cloud_boot_id",
        "descriptor_revision",
        "session",
    }
    assert descriptor.discovery_dict() == {
        "protocol_version": 2,
        "cloud_name": "cloud-a",
        "boot_id": "cloud-boot-a",
    }
    for mutate in (
        lambda raw: raw.update(config_revision="unexpected"),
        lambda raw: raw["data_plane"].update(required_features=[]),
        lambda raw: raw["dp"][0]["endpoints"][0].update(engine="unexpected"),
    ):
        raw = descriptor.to_dict()
        mutate(raw)
        with pytest.raises(ValueError, match="fields"):
            lwd_hixl_protocol.LwdHixlDescriptor.from_dict(raw)


def test_transport_validates_md_digest_listener_arena_and_window_bounds() -> None:
    descriptor = _descriptor()
    transport = _transport(descriptor)

    arena = transport.arena(descriptor)
    assert arena.remote_engine == "10.30.0.23:18200"
    assert arena.address("UP", 1, 64) == 0x100000000 + 128
    assert arena.address("DOWN", 3, 64) == 0x100000000 + 256 + 192
    with pytest.raises(ValueError, match="window"):
        arena.address("UP", 2, 1)
    with pytest.raises(ValueError, match="window"):
        arena.address("DOWN", 3, 65)

    for changes, match in (
        ({"arena_md": _arena_md(1)}, "digest"),
        ({"down_offset_bytes": 128}, "overlap"),
        ({"up_window_count": 0}, ">= 1"),
        ({"tp_rank": 2}, "endpoint"),
    ):
        with pytest.raises(ValueError, match=match):
            _transport(descriptor, **changes)


def test_protocol_negotiation_uses_the_actual_common_major() -> None:
    select = lwd_hixl_protocol.lwd_select_protocol

    assert select(None, (1, 2)) == 1
    assert select("1,2", (1, 2)) == 2
    assert select("2,1", (1, 2)) == 2
    with pytest.raises(ValueError, match="common"):
        select("3", (1, 2))
    with pytest.raises(ValueError, match="protocol"):
        select("2,two", (1, 2))


def test_allocator_balances_new_edges_and_preserves_sticky_assignments() -> None:
    descriptor = _descriptor()
    allocator = lwd_hixl_runtime.LwdHixlEndpointAllocator(
        descriptor.dp[0], descriptor.data_plane, max_peers_per_endpoint=2
    )

    first = allocator.prepare("edge-a", "boot-a", "session-a")
    second = allocator.prepare("edge-b", "boot-b", "session-b")
    third = allocator.prepare("edge-c", "boot-c", "session-c")

    assert (first.tp_rank, second.tp_rank, third.tp_rank) == (0, 1, 0)
    assert allocator.prepare("edge-a", "boot-a", "session-a") == first
    assert allocator.prepare("edge-a", "boot-a", "session-retry") == first
    assert allocator.loads == {0: 2, 1: 1}


def test_allocator_reuses_only_released_capacity_and_retains_quarantine() -> None:
    descriptor = _descriptor()
    allocator = lwd_hixl_runtime.LwdHixlEndpointAllocator(
        descriptor.dp[0], descriptor.data_plane, max_peers_per_endpoint=1
    )
    first = allocator.prepare("edge-a", "boot-a", "session-a")
    allocator.prepare("edge-b", "boot-b", "session-b")

    with pytest.raises(lwd_hixl_runtime.LwdHixlCapacityError):
        allocator.prepare("edge-c", "boot-c", "session-c")
    with pytest.raises(lwd_hixl_runtime.LwdHixlSessionDrainingError):
        allocator.prepare("edge-a", "new-boot", "new-session")

    allocator.release("edge-a", "boot-a")
    assert allocator.prepare("edge-c", "boot-c", "session-c").tp_rank == first.tp_rank
    with pytest.raises(lwd_hixl_runtime.LwdHixlCapacityError):
        allocator.prepare("edge-d", "boot-d", "session-d")

    allocator.quarantine("edge-b", "boot-b")
    allocator.release("edge-b", "boot-b")
    assert allocator.loads == {0: 1, 1: 1}
    with pytest.raises(lwd_hixl_runtime.LwdHixlCapacityError):
        allocator.prepare("edge-d", "boot-d", "session-d")


def test_allocator_rejects_unready_endpoint_without_moving_existing_leases() -> None:
    descriptor = _descriptor()
    allocator = lwd_hixl_runtime.LwdHixlEndpointAllocator(
        descriptor.dp[0], descriptor.data_plane, max_peers_per_endpoint=1
    )
    existing = allocator.prepare("edge-a", "boot-a", "session-a")
    allocator.set_ready(0, False)
    allocator.set_ready(1, False)

    with pytest.raises(lwd_hixl_runtime.LwdHixlEndpointNotReadyError):
        allocator.prepare("edge-c", "boot-c", "session-c")
    assert allocator.prepare("edge-a", "boot-a", "session-a") == existing
    allocator.set_ready(1, True)
    assert allocator.prepare("edge-b", "boot-b", "session-b").tp_rank == 1


def test_window_ledger_defers_reuse_until_release_and_quarantines_failures() -> None:
    ledger = lwd_hixl_runtime.LwdHixlArenaLedger(
        arena_size=384,
        up_window_size=128,
        down_window_size=64,
        up_window_count=1,
        down_window_count=1,
        max_peers=2,
    )
    first = ledger.allocate("session-a")
    second = ledger.allocate("session-b")

    assert first.up.count == first.down.count == 1
    with pytest.raises(lwd_hixl_runtime.LwdHixlCapacityError):
        ledger.allocate("session-c")
    with pytest.raises(ValueError, match="window"):
        first.up.address(0, 129)
    ledger.quarantine("session-a")
    ledger.release("session-a")
    with pytest.raises(lwd_hixl_runtime.LwdHixlCapacityError):
        ledger.allocate("session-c")
    ledger.release("session-b")
    assert ledger.allocate("session-c") == second


def test_hixl_up_window_includes_mrope_aux_in_the_same_transfer() -> None:
    from types import SimpleNamespace

    host = ModuleType("vllm.distributed.lwd.host.lwd_host_channels")
    cast(Any, host)._resolve_up_block_mb = lambda: 1
    cast(Any, host)._host_plane = lambda: SimpleNamespace(down_buffer_size=2)
    old = sys.modules.get(host.__name__)
    sys.modules[host.__name__] = host
    try:
        plane = lwd_hixl_runtime.lwd_hixl_plane_from_config(max_num_batched_tokens=8192)
    finally:
        if old is None:
            sys.modules.pop(host.__name__, None)
        else:
            sys.modules[host.__name__] = old

    assert plane.up_window_size == 1024 * 1024 + 8192 * 3 * 8
    assert plane.down_window_size == 2 * 1024 * 1024


def test_hixl_notice_schema_and_queue_fail_closed() -> None:
    fields = {
        "protocol_version": 2,
        "session": "session-a",
        "channel": "UP",
        "kind": "UP_GRANT",
        "seqno": 7,
        "window_id": 1,
        "byte_length": 128,
    }
    notice = lwd_hixl_protocol.LwdHixlTransferNotice.from_dict(fields)
    assert lwd_hixl_protocol.LwdHixlTransferNotice.from_dict(notice.to_dict()) == notice

    for changes in (
        {"protocol_version": 1},
        {"kind": "UNKNOWN"},
        {"channel": "DOWN"},
        {"window_id": -1},
        {"byte_length": 0},
        {"unexpected": True},
    ):
        with pytest.raises(ValueError):
            lwd_hixl_protocol.LwdHixlTransferNotice.from_dict(fields | changes)

    queue = lwd_hixl_runtime.LwdHixlNoticeQueue(capacity=1)
    queue.put(notice)
    with pytest.raises(lwd_hixl_runtime.LwdHixlCapacityError):
        queue.put(notice)


def test_hixl_notice_hooks_route_between_io_and_worker_queues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util
    from pathlib import Path
    from types import ModuleType

    from lwd_config_under_test import LwdConnectionId
    from lwd_config_under_test import topology as topology_module

    vllm = ModuleType("vllm")
    vllm.__path__ = []
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.config", ModuleType("vllm.config"))
    monkeypatch.setitem(
        sys.modules, "vllm.config.lwd", sys.modules["lwd_config_under_test"]
    )
    monkeypatch.setitem(sys.modules, "vllm.config.lwd.topology", topology_module)
    for package in ("vllm.v1", "vllm.v1.lwd_control"):
        module = ModuleType(package)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, package, module)
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.lwd_control.lwd_dynamic_membership",
        sys.modules["lwd_dynamic_membership_under_test"],
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.lwd_control.lwd_dynamic_membership.lwd_hixl_protocol",
        lwd_hixl_protocol,
    )
    logger = ModuleType("vllm.lwd_logger")
    cast(Any, logger).lwd_logger = type(
        "Logger", (), {"exception": lambda *args: None}
    )()
    monkeypatch.setitem(sys.modules, "vllm.lwd_logger", logger)
    path = (
        Path(__file__).resolve().parents[3]
        / "vllm/v1/lwd_control/lwd_comm/lwd_data_plane_hooks.py"
    )
    spec = importlib.util.spec_from_file_location("lwd_hixl_hooks_under_test", path)
    assert spec is not None and spec.loader is not None
    hooks = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, hooks)
    spec.loader.exec_module(hooks)
    connection = LwdConnectionId("edge-a", "cloud-a", 0)
    notice = lwd_hixl_protocol.LwdHixlTransferNotice(
        2, "session-a", "UP", "UP_READY", 7, 1, 128
    )
    received: list[Any] = []
    outbound: list[Any] = []
    try:
        hooks.register_hixl_notice_receiver(connection, received.append)
        hooks.register_hixl_notice_sender(connection, outbound.append)
        assert hooks.lwd_dispatch_hixl_notice(connection, notice)
        hooks.lwd_send_hixl_notice(connection, notice)
        assert received == [notice]
        assert outbound == [notice]
    finally:
        hooks.lwd_clear_hixl_notice_hooks(connection)
    assert not hooks.lwd_dispatch_hixl_notice(connection, notice)
    with pytest.raises(RuntimeError, match="sender"):
        hooks.lwd_send_hixl_notice(connection, notice)


def test_wire_dispatch_preserves_v1_and_binds_v2_without_new_fields() -> None:
    from lwd_dynamic_membership_under_test import lwd_wire

    v1_raw = {
        "protocol_version": 1,
        "cloud_name": "cloud-a",
        "boot_id": "cloud-boot-a",
        "config_revision": "revision-a",
        "coord_addr": "10.30.0.23",
        "coord_port": 18000,
        "capability_digest": "capability-a",
        "dp": [
            {"dp_idx": 0, "addr": "10.30.0.23", "ctrl_port": 18100, "data_port": 18200}
        ],
    }
    v1 = lwd_wire.lwd_descriptor_from_dict(v1_raw)
    assert isinstance(v1, lwd_protocol.LwdCloudDescriptor)
    assert v1.to_dict() == v1_raw

    desc = _descriptor()
    bound = lwd_wire.lwd_bind_request(_request(desc), desc)
    assert bound.dp_indices == (0,)
    assert bound.capability_digest == desc.capability_digest
    assert set(bound.to_dict()) == set(lwd_hixl_protocol.LwdHixlPrepareRequest.fields)
    assert lwd_wire.lwd_coordination(desc) is None
    located = lwd_hixl_protocol.LwdHixlDescriptor.from_dict(
        desc.to_dict(), coord_addr="10.30.0.23", coord_port=18000
    )
    assert lwd_wire.lwd_coordination(located) == ("10.30.0.23", 18000)


def test_v2_session_returns_transport_only_after_worker_material_arrives() -> None:
    desc = _descriptor()
    cloud = lwd_sessions.LwdLocalCloud(desc)
    cloud.set_self_ready()
    request = _request(desc)

    accepted = cloud.prepare(request)
    assert accepted.protocol_version == 2
    assert accepted.to_dict() == {
        "protocol_version": 2,
        "status": "PRECONNECTING",
        "session": "session-a",
        "dp_transports": [],
    }
    cloud.set_dp_transport(request, _transport(desc))
    ready = cloud.report_dp_ready(request, 0)
    assert ready.status is lwd_sessions.LwdSessionState.READY
    assert len(ready.dp_transports) == 1
    assert ready.dp_transports[0].tp_rank == 0
    assert cloud.prepare(request) == ready

    with pytest.raises(lwd_sessions.LwdMembershipError, match="cannot change"):
        cloud.set_dp_transport(request, _transport(desc, tp_rank=1))


def test_v2_discovery_uses_response_protocol_and_runtime_coordinates() -> None:
    topology = LwdTopology.from_dict(_payload("edge"))
    assert topology.discovery is not None
    desc = _descriptor()
    responses = {
        "/v1/lwd/discovery": desc.discovery_dict(),
        "/v1/lwd/descriptor": desc.to_dict(),
    }
    calls: list[tuple[str, int, str]] = []

    def get_json(addr: str, port: int, path: str, timeout: float) -> Any:
        calls.append((addr, port, path))
        return responses[path]

    scanner = lwd_discovery.LwdCloudScanner(topology.discovery, get_json)
    discovered = scanner.scan_once()

    assert len(discovered) == 1
    assert discovered[0].coord_addr in {"10.30.0.1", "10.30.0.2"}
    assert discovered[0].coord_port == 18000
    assert set(calls) == {
        ("10.30.0.1", 18000, "/v1/lwd/discovery"),
        ("10.30.0.2", 18000, "/v1/lwd/discovery"),
        ("10.30.0.1", 18000, "/v1/lwd/descriptor"),
        ("10.30.0.2", 18000, "/v1/lwd/descriptor"),
    }


def test_v2_driver_waits_for_transport_and_connects_to_selected_tp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    desc = lwd_hixl_protocol.LwdHixlDescriptor.from_dict(
        _descriptor().to_dict(), coord_addr="10.30.0.23", coord_port=18000
    )
    request = _request(desc)
    transport = _transport(desc, tp_rank=1)
    responses = iter(
        (
            {
                "protocol_version": 2,
                "status": "PRECONNECTING",
                "session": request.session,
                "dp_transports": [],
            },
            {
                "protocol_version": 2,
                "status": "READY",
                "session": request.session,
                "dp_transports": [transport.to_dict()],
            },
        )
    )
    commands: list[Any] = []
    driver = lwd_edge_driver.LwdEdgeConnectionDriver(
        commands.append,
        post_json=lambda *args: next(responses),
        timeout_s=1,
        command_timeout_s=0.01,
    )

    driver.prepare(desc, request)
    assert driver._transports == {desc.cloud_name: {}}
    driver.prepare(desc, request)
    key = desc.connection_keys("edge-a")[0]
    with pytest.raises(TimeoutError):
        driver.connect(key, request)
    command = driver._commands[key]
    assert command.transport == transport

    from lwd_config_under_test import LwdDP

    vllm_module = ModuleType("vllm")
    vllm_module.__path__ = []
    config_module = ModuleType("vllm.config")
    config_module.__path__ = []
    monkeypatch.setitem(sys.modules, "vllm", vllm_module)
    monkeypatch.setitem(sys.modules, "vllm.config", config_module)
    monkeypatch.setitem(
        sys.modules, "vllm.config.lwd", sys.modules["lwd_config_under_test"]
    )
    command.edge = LwdDP(dp_idx=0, addr="10.10.0.31")
    connection = lwd_edge_runtime._lwd_make_connection(command)
    assert connection.cloud.data_port == 18201


def test_v2_engine_commands_reuse_cloud_lifecycle() -> None:
    from lwd_dynamic_membership_under_test import lwd_wire
    from test_dynamic_cloud_runtime import _Adapter

    adapter = _Adapter()
    runtime = lwd_cloud_runtime.LwdCloudMembershipRuntime(adapter, dp_idx=0)
    desc = _descriptor()
    request = lwd_wire.lwd_bind_request(_request(desc), desc)
    key = runtime.key(request)

    runtime.handle({"type": "prepare", "request": request})
    runtime.note_registered(key)
    assert runtime.is_ready(key)
    runtime.handle({"type": "release", "request": request})
    adapter.idle = True
    runtime.poll()

    assert adapter.prepared == [(request, key)]
    assert adapter.removed == [key]
    assert adapter.revoked == [key]
    assert adapter.released_reports == [(request, 0)]


def test_v2_dp_report_round_trips_worker_transport() -> None:
    from lwd_dynamic_membership_under_test import lwd_wire

    desc = _descriptor()
    request = lwd_wire.lwd_bind_request(_request(desc), desc)
    report = lwd_protocol.LwdDPReport(request, 0, _transport(desc))

    decoded = lwd_protocol.LwdDPReport.from_dict(report.to_dict())

    assert decoded.request == request
    assert decoded.transport == _transport(desc)
