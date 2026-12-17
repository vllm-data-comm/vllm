# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dynamic membership compatibility with static early-recv generations."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest
from lwd_config_under_test import LwdConfig, LwdTopology
from lwd_config_under_test.topology import LwdDP, LwdDPConnection
from lwd_dynamic_membership_under_test import lwd_cloud_adapter
from test_dynamic_membership import descriptor, local_payload, prepare


class _Executor:
    def __init__(self, results: list[Any]) -> None:
        self.results = results

    def collective_rpc(self, method: str, args: tuple[Any, ...]) -> list[Any]:
        return self.results


class _Plane:
    def __init__(self) -> None:
        self.revoked: list[str] = []

    def revoke_dynamic_edge(self, edge_name: str) -> None:
        self.revoked.append(edge_name)


class _Ledger:
    def __init__(self) -> None:
        self.retired_routes: dict[str, Any] = {}
        self.latest_seqnos: dict[Any, int] = {}
        self.failed_connections: set[Any] = set()


class _Engine:
    def __init__(self, results: list[Any]) -> None:
        topology = LwdTopology.from_dict(local_payload("cloud"))
        self.lwd_config = LwdConfig.from_topology("node.yaml", "cloud", 0, topology)
        self._lwd_engine_index = 1
        self.model_executor = _Executor(results)
        self._lwd_control_plane = _Plane()
        self._lwd_hint_mqs: dict[Any, Any] = {}
        self._lwd_done_mqs: dict[Any, Any] = {}
        self._lwd_ledger = _Ledger()
        self._lwd_seen_connections: set[Any] = set()
        self._lwd_edges: set[Any] = set()

    def _lwd_dynamic_connection(self, edge_name: str) -> LwdDPConnection:
        from lwd_config_under_test import LwdConnectionId

        local = self.lwd_config.instance.dp[self._lwd_engine_index]
        connection = LwdConnectionId(
            edge_name, self.lwd_config.instance.name, self._lwd_engine_index
        )
        return LwdDPConnection(connection, LwdDP(dp_idx=0, addr=local.addr), local)

    def _lwd_connection_of(self, peer: Any) -> Any:
        return self._lwd_dynamic_connection(peer.instance_id).connection_id

    def _lwd_wire_runtime_hint_mq(self, connection: Any) -> None:
        self._lwd_hint_mqs[connection] = object()
        self._lwd_done_mqs[connection] = object()


def test_dynamic_remove_resets_only_the_removed_early_recv_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _Engine([None, True])
    adapter = lwd_cloud_adapter.LwdCloudEngineAdapter(engine)
    connection_key = adapter.key(prepare(descriptor()))
    target = engine._lwd_dynamic_connection("edge-a").connection_id
    other = engine._lwd_dynamic_connection("edge-b").connection_id
    shutdowns: list[str] = []

    class _Mq:
        def __init__(self, name: str) -> None:
            self.name = name

        def shutdown(self) -> None:
            shutdowns.append(self.name)

    engine._lwd_hint_mqs = {target: _Mq("target"), other: _Mq("other")}
    engine._lwd_done_mqs = {target: _Mq("target-done")}
    pre_recv = SimpleNamespace(
        _hint_senders={target: "old-sender", other: "other-sender"},
        _watermarks={(target, "UP"): 9, (other, "UP"): 4},
    )
    advanced: list[tuple[Any, int]] = []

    def forget(connection: Any) -> None:
        pre_recv._hint_senders.pop(connection, None)
        for key in tuple(pre_recv._watermarks):
            if key[0] == connection:
                pre_recv._watermarks.pop(key, None)

    def record(connection: Any, seqno: int) -> None:
        key = (connection, "UP")
        if seqno > pre_recv._watermarks.get(key, -1):
            pre_recv._watermarks[key] = seqno
            advanced.append((connection, seqno))

    pre_recv.forget_irecv_connection = forget
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.worker.lwd_cloud_model.lwd_pre_recv", pre_recv
    )

    adapter.remove_connection(connection_key)

    assert target not in pre_recv._hint_senders
    assert (target, "UP") not in pre_recv._watermarks
    assert pre_recv._hint_senders[other] == "other-sender"
    assert pre_recv._watermarks[(other, "UP")] == 4
    assert sorted(shutdowns) == ["target", "target-done"]

    engine._lwd_wire_runtime_hint_mq(target)
    pre_recv._hint_senders[target] = "new-sender"
    record(target, 0)
    record(other, 5)

    assert advanced == [(target, 0), (other, 5)]
    assert pre_recv._hint_senders[target] == "new-sender"
    assert pre_recv._watermarks[(other, "UP")] == 5


def test_dynamic_remove_failure_does_not_clear_early_recv_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _Engine([None, False])
    adapter = lwd_cloud_adapter.LwdCloudEngineAdapter(engine)
    connection_key = adapter.key(prepare(descriptor()))
    connection = engine._lwd_dynamic_connection("edge-a").connection_id
    engine._lwd_hint_mqs[connection] = object()
    forgotten: list[Any] = []
    pre_recv = SimpleNamespace(forget_irecv_connection=forgotten.append)
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.worker.lwd_cloud_model.lwd_pre_recv", pre_recv
    )

    with pytest.raises(RuntimeError, match="remove"):
        adapter.remove_connection(connection_key)

    assert forgotten == []
    assert connection in engine._lwd_hint_mqs
    assert engine._lwd_control_plane.revoked == []
