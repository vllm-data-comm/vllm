# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""White-box tests of the dynamic edge gate at the Engine process boundary."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm.config.lwd.topology import LwdDiscovery
from vllm.v1.engine import utils as engine_utils
from vllm.v1.lwd_control.lwd_dynamic_membership import lwd_edge_runtime


@pytest.mark.parametrize(
    ("role", "dynamic", "should_wait"),
    [("edge", True, True), ("edge", False, False), ("cloud", True, False)],
)
def test_only_dynamic_edge_blocks_engine_creation_without_cloud(
    monkeypatch: pytest.MonkeyPatch, role: str, dynamic: bool, should_wait: bool
) -> None:
    class ProcessCreated(Exception):
        pass

    process = Mock(side_effect=ProcessCreated)
    monkeypatch.setattr(engine_utils, "init_lwd_run_stamp", lambda: None)
    monkeypatch.setattr(
        engine_utils, "get_mp_context", lambda: SimpleNamespace(Process=process)
    )
    discovery = LwdDiscovery(
        cloud_cidrs=("127.0.0.1/32",), coord_ports=(18000,), scan_interval_s=900.0
    )
    config = SimpleNamespace(
        shutdown_timeout=0,
        parallel_config=SimpleNamespace(data_parallel_size=1),
        lwd_config=SimpleNamespace(
            role=role,
            instance=SimpleNamespace(dp=[SimpleNamespace(addr="127.0.0.1")]),
            topology=SimpleNamespace(dynamic_membership=dynamic, discovery=discovery),
        ),
    )
    get = Mock(side_effect=TimeoutError("individual endpoint timed out"))
    monkeypatch.setattr(lwd_edge_runtime, "lwd_get_json", get)
    clock = SimpleNamespace(now=0.0)

    def sleep(seconds: float) -> None:
        process.assert_not_called()
        clock.now += seconds

    monkeypatch.setattr(
        lwd_edge_runtime,
        "time",
        SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep),
    )
    with pytest.raises(TimeoutError if should_wait else ProcessCreated):
        engine_utils.CoreEngineProcManager(
            local_engine_count=1,
            start_index=0,
            local_start_index=0,
            vllm_config=config,
            local_client=True,
            handshake_address="unused",
            executor_class=object,
            log_stats=False,
        )
    if should_wait:
        process.assert_not_called()
        assert clock.now == 1800.0
        assert get.call_count == 2
    else:
        get.assert_not_called()
        process.assert_called_once()
