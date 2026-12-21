# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Transfer-failure containment of the edge engine (phase 2).

A mid-batch data-plane failure aborts its requests through the normal
abort path (cloud notified, bookkeeping settled) and the engine keeps
stepping instead of dying with the frontend.
"""

from __future__ import annotations

from types import SimpleNamespace

from vllm.config.lwd.topology import LwdConnectionId
from vllm.v1.lwd_control.control_edge_scheduler.lwd_cloud_dp_account import (
    LwdCloudDpAccount,
)
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_engine import (
    LwdEdgeEngineCore,
)
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_scheduler import (
    LwdEdgeScheduler,
)
from vllm.v1.lwd_control.lwd_exceptions import LwdTransferFailedError

CONNECTION = LwdConnectionId(0, 0, 0)


class _Resolver:
    """Stands in for the scheduler's batch-membership lookup."""

    def __init__(self, request_ids: list[str]) -> None:
        self.request_ids = request_ids
        self.calls: list = []

    def __call__(self, connection, seqnos):  # noqa: ANN001
        self.calls.append((connection, seqnos))
        return self.request_ids


def _requests(*pairs: tuple[str, int]) -> SimpleNamespace:
    """Request table keyed by id; ``client_index`` is the only field the
    rejection reason reads."""
    table = {rid: SimpleNamespace(client_index=ci) for rid, ci in pairs}
    return SimpleNamespace(get=table.get)


def _engine(  # noqa: ANN001
    monkeypatch,
    resolver: _Resolver,
    aborted: list,
    requests: SimpleNamespace | None = None,
) -> LwdEdgeEngineCore:
    engine = object.__new__(LwdEdgeEngineCore)
    engine.scheduler = SimpleNamespace(
        lwd_edge_up_batch_request_ids=resolver,
        requests=requests if requests is not None else _requests(),
    )
    engine._lwd_rejection_reasons = {}
    monkeypatch.setattr(engine, "abort_requests", aborted.extend)
    return engine


def test_up_failure_resolves_requests_through_the_scheduler(monkeypatch) -> None:  # noqa: ANN001
    """The UP send path does not know its batch membership: the engine
    resolves the requests from the scheduler's accounts."""
    aborted: list = []
    resolver = _Resolver(["e0-r1", "e0-r2"])
    engine = _engine(monkeypatch, resolver, aborted)
    failure = LwdTransferFailedError(CONNECTION, [5])
    outputs, executed = engine._lwd_contain_transfer_failure(failure)
    assert resolver.calls == [(CONNECTION, [5])]
    assert aborted == [["e0-r1", "e0-r2"]]
    assert outputs == [] and executed is False


def test_down_failure_takes_its_request_ids_directly(monkeypatch) -> None:  # noqa: ANN001
    """The DOWN unembed path carries its batch membership on the batch
    metadata; no scheduler lookup happens."""
    aborted: list = []
    resolver = _Resolver(["never"])
    engine = _engine(monkeypatch, resolver, aborted)
    failure = LwdTransferFailedError(CONNECTION, [9], req_ids=["e0-r7"])
    engine._lwd_contain_transfer_failure(failure)
    assert resolver.calls == []
    assert aborted == [["e0-r7"]]


def test_failure_without_requests_skips_the_abort(monkeypatch) -> None:  # noqa: ANN001
    aborted: list = []
    resolver = _Resolver([])
    engine = _engine(monkeypatch, resolver, aborted)
    engine._lwd_contain_transfer_failure(LwdTransferFailedError(CONNECTION, [4]))
    assert aborted == []


def test_transfer_failure_records_cloud_unavailable_rejection(
    monkeypatch,  # noqa: ANN001
) -> None:
    """A dead link must finish its requests with an explicit error, not a
    bare ABORT: the rejection reason is recorded for the abort path to
    replay, carrying the request's client index and the cloud_unavailable
    code."""
    aborted: list = []
    resolver = _Resolver(["e0-r1", "e0-r2"])
    engine = _engine(
        monkeypatch,
        resolver,
        aborted,
        _requests(("e0-r1", 0), ("e0-r2", 1)),
    )

    engine._lwd_contain_transfer_failure(LwdTransferFailedError(CONNECTION, [5]))

    assert aborted == [["e0-r1", "e0-r2"]]
    assert set(engine._lwd_rejection_reasons) == {"e0-r1", "e0-r2"}
    for request_id, client_index in (("e0-r1", 0), ("e0-r2", 1)):
        reason_index, reason, code = engine._lwd_rejection_reasons[request_id]
        assert reason_index == client_index
        assert reason.startswith("cloud unavailable (data-plane transfer failed on ")
        assert code == "cloud_unavailable"


def test_transfer_failure_reason_folds_the_transport_cause(
    monkeypatch,  # noqa: ANN001
) -> None:
    """The underlying transport exception (link reset, timeout, ...) is
    preserved on __cause__ and folded into the reason the client sees."""
    aborted: list = []
    resolver = _Resolver(["e0-r1"])
    engine = _engine(monkeypatch, resolver, aborted, _requests(("e0-r1", 3)))
    failure = LwdTransferFailedError(CONNECTION, [5])
    failure.__cause__ = ConnectionResetError(104, "Connection reset by peer")

    engine._lwd_contain_transfer_failure(failure)

    _, reason, code = engine._lwd_rejection_reasons["e0-r1"]
    assert "Connection reset by peer" in reason
    assert code == "cloud_unavailable"


def test_transfer_failure_reason_falls_back_to_cause_type(
    monkeypatch,  # noqa: ANN001
) -> None:
    """A bare TimeoutError has an empty message; the reason falls back to
    the exception type name instead of an empty tail."""
    aborted: list = []
    resolver = _Resolver(["e0-r1"])
    engine = _engine(monkeypatch, resolver, aborted, _requests(("e0-r1", 0)))
    failure = LwdTransferFailedError(CONNECTION, [5])
    failure.__cause__ = TimeoutError()

    engine._lwd_contain_transfer_failure(failure)

    reason = engine._lwd_rejection_reasons["e0-r1"][1]
    assert reason == "cloud unavailable (data-plane transfer failed: TimeoutError)"


def test_up_batch_request_ids_reads_the_accounts(monkeypatch) -> None:  # noqa: ANN001
    scheduler = object.__new__(LwdEdgeScheduler)
    account = LwdCloudDpAccount(CONNECTION)
    account.register_batch(5, {"e0-r2", "e0-r1"})
    scheduler._lwd_accounts = {CONNECTION: account}
    assert scheduler.lwd_edge_up_batch_request_ids(CONNECTION, [5]) == [
        "e0-r1",
        "e0-r2",
    ]
    # Unknown connection and empty seqnos resolve to no requests.
    other = LwdConnectionId(3, 3, 0)
    assert scheduler.lwd_edge_up_batch_request_ids(other, [5]) == []
    assert scheduler.lwd_edge_up_batch_request_ids(CONNECTION, []) == []
