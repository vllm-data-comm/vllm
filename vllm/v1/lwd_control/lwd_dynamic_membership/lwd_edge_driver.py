# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Edge discovery HTTP client and Engine-owned dynamic connection state."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol

from .lwd_discovery import LwdJsonPoster, lwd_post_json
from .lwd_hixl_protocol import LwdHixlDPTransport
from .lwd_protocol import (
    LwdCloudDrainingError,
    LwdConnectionKey,
    LwdRemoteReleaseError,
)
from .lwd_sessions import LwdEdgeView, LwdPrepareResponse, LwdSessionState
from .lwd_wire import (
    LwdAnyCloudDescriptor,
    LwdAnyPrepareRequest,
    lwd_bind_request,
    lwd_coordination,
)

if TYPE_CHECKING:
    from vllm.config.lwd import LwdDPConnection


@dataclass
class LwdEdgeCommand:
    operation: Literal["connect", "activate", "release"]
    descriptor: LwdAnyCloudDescriptor
    request: LwdAnyPrepareRequest
    key: LwdConnectionKey | None = None
    transport: LwdHixlDPTransport | None = None
    future: Future[None] = field(default_factory=Future)
    edge: Any = None


class LwdEdgeRuntime(Protocol):
    def build_connection(self, command: LwdEdgeCommand) -> LwdDPConnection: ...

    def open_data_plane(self, connection: LwdDPConnection) -> None: ...

    def wait_data_plane(
        self, connection: LwdDPConnection, timeout_s: float
    ) -> bool: ...

    def start_control(
        self, connection: LwdDPConnection, request: LwdAnyPrepareRequest
    ) -> None: ...

    def open_route(self, connection_id: LwdConnectionKey) -> None: ...

    def begin_release(self, connection_id: LwdConnectionKey) -> None: ...

    def connection_idle(self, connection_id: LwdConnectionKey) -> bool: ...

    def finish_release(self, connection_id: LwdConnectionKey) -> None: ...

    def configure_prefix(self) -> None: ...


@dataclass
class _LwdEdgeConnecting:
    command: LwdEdgeCommand
    connection: LwdDPConnection
    deadline: float


class LwdEdgeRuntimeConnector:
    """Runs on the Engine thread; cloud params settle each pending Future."""

    def __init__(
        self,
        runtime: LwdEdgeRuntime,
        *,
        timeout_s: float,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._runtime = runtime
        self._timeout_s = timeout_s
        self._monotonic = monotonic
        self._connecting: dict[LwdConnectionKey, _LwdEdgeConnecting] = {}
        self._pending: dict[LwdConnectionKey, LwdEdgeCommand] = {}
        self._params_ready: set[LwdConnectionKey] = set()
        self._releasing: dict[LwdConnectionKey, LwdEdgeCommand] = {}
        self._release_waiters: dict[LwdConnectionKey, list[LwdEdgeCommand]] = {}
        self._retired: dict[LwdConnectionKey, str] = {}
        self._released: set[tuple[LwdConnectionKey, str]] = set()

    @property
    def pending(self) -> tuple[LwdConnectionKey, ...]:
        return (*self._connecting, *self._pending)

    @property
    def releasing(self) -> bool:
        return bool(self._releasing)

    @property
    def has_work(self) -> bool:
        return bool(self._connecting or self._pending or self._releasing)

    def handle(self, command: LwdEdgeCommand) -> None:
        try:
            if command.operation == "activate":
                self._runtime.configure_prefix()
                command.future.set_result(None)
            elif command.operation == "release":
                self._release(command)
            else:
                self._connect(command)
        except Exception as exc:
            if not command.future.done():
                command.future.set_exception(exc)
            raise

    def _connect(self, command: LwdEdgeCommand) -> None:
        key = command.key
        if key is None:
            raise ValueError("[LWD] a connection command requires its cloud DP")
        if self._retired.get(key) == command.request.session:
            raise RuntimeError("[LWD] a released session cannot be reconnected")
        if key in self._connecting or key in self._pending:
            return
        connection = self._runtime.build_connection(command)
        self._runtime.open_data_plane(connection)
        self._connecting[key] = _LwdEdgeConnecting(
            command, connection, self._monotonic() + self._timeout_s
        )
        self.poll()

    def _release(self, command: LwdEdgeCommand) -> None:
        key = command.key
        if key is None:
            raise ValueError("[LWD] a release command requires its cloud DP")
        for commands in (self._connecting, self._pending):
            pending = commands.get(key)
            if pending is None:
                continue
            pending_command = (
                pending.command if isinstance(pending, _LwdEdgeConnecting) else pending
            )
            if pending_command.request.session != command.request.session:
                continue
            commands.pop(key, None)
            if not pending_command.future.done():
                pending_command.future.set_exception(
                    RuntimeError("[LWD] connection was released during preconnect")
                )
        self._params_ready.discard(key)
        if (key, command.request.session) in self._released:
            command.future.set_result(None)
            return
        if key in self._releasing:
            self._release_waiters.setdefault(key, []).append(command)
            return
        for connection_id in command.descriptor.connection_keys(
            command.request.edge_name
        ):
            self._runtime.begin_release(connection_id)
        self._retired[key] = command.request.session
        self._releasing[key] = command
        self.poll()

    def poll(self) -> None:
        for key, connecting in tuple(self._connecting.items()):
            command = connecting.command
            try:
                if self._monotonic() >= connecting.deadline:
                    raise TimeoutError(
                        f"[LWD] data-plane connection {key} was not ready within "
                        f"{self._timeout_s}s"
                    )
                if not self._runtime.wait_data_plane(connecting.connection, 0.0):
                    continue
                self._connecting.pop(key, None)
                self._runtime.start_control(connecting.connection, command.request)
                self._pending[key] = command
            except Exception as exc:
                self._connecting.pop(key, None)
                if not command.future.done():
                    command.future.set_exception(exc)
                raise
        for key, command in tuple(self._releasing.items()):
            if not self._runtime.connection_idle(key):
                continue
            waiters = [command, *self._release_waiters.get(key, ())]
            try:
                self._runtime.finish_release(key)
            except Exception as exc:
                self._releasing.pop(key, None)
                self._release_waiters.pop(key, None)
                for waiter in waiters:
                    if not waiter.future.done():
                        waiter.future.set_exception(exc)
                raise
            self._releasing.pop(key, None)
            self._release_waiters.pop(key, None)
            self._released.add((key, command.request.session))
            for waiter in waiters:
                if not waiter.future.done():
                    waiter.future.set_result(None)

    def note_cloud_params(self, connection_id: LwdConnectionKey) -> bool:
        command = self._pending.get(connection_id)
        if command is None:
            return False
        self._params_ready.add(connection_id)
        keys = command.descriptor.connection_keys(command.request.edge_name)
        commands = [self._pending.get(key) for key in keys]
        if any(candidate is None for candidate in commands):
            return True
        if not self._params_ready.issuperset(keys):
            return True
        try:
            for key in keys:
                self._runtime.open_route(key)
        except Exception as exc:
            for key in keys:
                pending = self._pending.pop(key, None)
                self._params_ready.discard(key)
                if pending is not None and not pending.future.done():
                    pending.future.set_exception(exc)
            raise
        for key, pending in zip(keys, commands, strict=True):
            assert pending is not None
            self._pending.pop(key, None)
            self._params_ready.discard(key)
            pending.future.set_result(None)
        return True

    def close(self) -> None:
        pending = [
            *(connecting.command for connecting in self._connecting.values()),
            *self._pending.values(),
            *self._releasing.values(),
            *(
                command
                for waiters in self._release_waiters.values()
                for command in waiters
            ),
        ]
        self._connecting.clear()
        self._pending.clear()
        self._params_ready.clear()
        self._releasing.clear()
        self._release_waiters.clear()
        for command in pending:
            if not command.future.done():
                command.future.set_exception(
                    RuntimeError("[LWD] edge engine stopped during preconnect")
                )


class LwdEdgeConnectionDriver:
    """Background-thread adapter: HTTP outside, Engine commands inside."""

    def __init__(
        self,
        submit: Callable[[LwdEdgeCommand], None],
        *,
        post_json: LwdJsonPoster = lwd_post_json,
        timeout_s: float,
        command_timeout_s: float | None = None,
        release_timeout_s: float | None = None,
    ) -> None:
        self._submit = submit
        self._post_json = post_json
        self._timeout_s = timeout_s
        self._command_timeout_s = (
            timeout_s if command_timeout_s is None else command_timeout_s
        )
        self._release_timeout_s = min(
            10.0, timeout_s if release_timeout_s is None else release_timeout_s
        )
        if self._release_timeout_s <= 0:
            raise ValueError("[LWD] release_timeout_s must be positive")
        self._descriptors: dict[str, LwdAnyCloudDescriptor] = {}
        self._requests: dict[str, LwdAnyPrepareRequest] = {}
        self._transports: dict[str, dict[int, LwdHixlDPTransport]] = {}
        self._commands: dict[LwdConnectionKey, LwdEdgeCommand] = {}
        self._released: dict[LwdConnectionKey, str] = {}
        self._activated: set[str] = set()
        self._lock = threading.Lock()

    def prepare(
        self, descriptor: LwdAnyCloudDescriptor, request: LwdAnyPrepareRequest
    ) -> None:
        request = lwd_bind_request(request, descriptor)
        with self._lock:
            materials_ready = len(
                self._transports.get(descriptor.cloud_name, {})
            ) == len(descriptor.dp)
            if (
                self._descriptors.get(descriptor.cloud_name) == descriptor
                and self._requests.get(descriptor.cloud_name) == request
                and (descriptor.protocol_version == 1 or materials_ready)
            ):
                return
        coordination = lwd_coordination(descriptor)
        if coordination is None:
            raise ValueError("[LWD] v2 descriptor has no discovery coordinates")
        response = self._post_json(
            *coordination,
            "/v1/lwd/connections/prepare",
            request.to_dict(),
            self._timeout_s,
        )
        accepted = LwdPrepareResponse.from_dict(response, descriptor=descriptor)
        status = accepted.status.value
        if status == "DRAINING" and accepted.session != request.session:
            raise LwdCloudDrainingError(accepted.session, request.session)
        if accepted.session != request.session or status not in (
            "PRECONNECTING",
            "READY",
        ):
            raise ValueError("[LWD] cloud PREPARE returned an invalid session")
        transports = {
            transport.dp_idx: transport for transport in accepted.dp_transports
        }
        if len(transports) != len(accepted.dp_transports) or any(
            index not in request.dp_indices for index in transports
        ):
            raise ValueError("[LWD] cloud PREPARE returned conflicting DP transports")
        if (
            descriptor.protocol_version == 2
            and accepted.status is LwdSessionState.READY
            and len(transports) != len(request.dp_indices)
        ):
            raise ValueError("[LWD] READY response is missing DP transports")
        with self._lock:
            self._descriptors[descriptor.cloud_name] = descriptor
            self._requests[descriptor.cloud_name] = request
            if descriptor.protocol_version == 2:
                self._transports[descriptor.cloud_name] = transports

    def connect(self, key: LwdConnectionKey, request: LwdAnyPrepareRequest) -> None:
        with self._lock:
            if self._released.get(key) == request.session:
                raise RuntimeError("[LWD] a released session cannot be reconnected")
            command = self._commands.get(key)
            if command is not None and command.future.done():
                try:
                    command.future.result(timeout=0)
                except Exception:
                    self._commands.pop(key, None)
                    command = None
            if command is None:
                descriptor = self._descriptors[key.cloud_name]
                transport = self._transports.get(key.cloud_name, {}).get(key.dp_idx)
                if descriptor.protocol_version == 2 and transport is None:
                    raise ValueError("[LWD] HIXL DP transport is not available")
                command = LwdEdgeCommand(
                    "connect", descriptor, request, key, transport=transport
                )
                self._commands[key] = command
                submit = True
            else:
                if command.request != request:
                    raise ValueError("[LWD] connection reused with another session")
                submit = False
        if submit:
            self._submit(command)
        command.future.result(timeout=self._command_timeout_s)

    def on_ready(self, view: LwdEdgeView) -> None:
        with self._lock:
            if view.descriptor.cloud_name in self._activated:
                return
            command = LwdEdgeCommand(
                "activate", view.descriptor, self._requests[view.descriptor.cloud_name]
            )
        self._submit(command)
        command.future.result(timeout=self._command_timeout_s)
        with self._lock:
            self._activated.add(view.descriptor.cloud_name)

    def release(self, view: LwdEdgeView) -> None:
        descriptor = view.descriptor
        request = self._requests[descriptor.cloud_name]
        if request.session != view.session:
            raise ValueError("[LWD] release requires the owning session")
        for key in descriptor.connection_keys(request.edge_name):
            with self._lock:
                first_release = self._released.get(key) != request.session
            if not first_release:
                continue
            release = LwdEdgeCommand("release", descriptor, request, key)
            self._submit(release)
            release.future.result(timeout=self._release_timeout_s)
            with self._lock:
                self._released[key] = request.session
        coordination = lwd_coordination(descriptor)
        if coordination is None:
            raise ValueError("[LWD] v2 descriptor has no discovery coordinates")
        try:
            response = self._post_json(
                *coordination,
                "/v1/lwd/connections/release",
                request.to_dict(),
                self._timeout_s,
            )
            self._check_release_response(response, request.session, allow_draining=True)
            deadline = time.monotonic() + self._release_timeout_s
            while True:
                response = self._post_json(
                    *coordination,
                    "/v1/lwd/connections/status",
                    request.to_dict(),
                    min(self._timeout_s, max(deadline - time.monotonic(), 0.001)),
                )
                if response.get("status") == "DOWN":
                    self._check_release_response(response, request.session)
                    break
                self._check_release_response(
                    response, request.session, allow_draining=True
                )
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"[LWD] cloud {descriptor.cloud_name} stayed DRAINING"
                    )
                threading.Event().wait(min(0.05, deadline - time.monotonic()))
        except (OSError, TimeoutError, ValueError) as exc:
            raise LwdRemoteReleaseError(descriptor.cloud_name) from exc
        finally:
            with self._lock:
                self._activated.discard(descriptor.cloud_name)
                self._descriptors.pop(descriptor.cloud_name, None)
                self._requests.pop(descriptor.cloud_name, None)
                self._transports.pop(descriptor.cloud_name, None)
                for key in descriptor.connection_keys(request.edge_name):
                    self._commands.pop(key, None)

    @staticmethod
    def _check_release_response(
        response: object, session: str, *, allow_draining: bool = False
    ) -> None:
        if not isinstance(response, dict) or response.get("session") != session:
            raise ValueError("[LWD] cloud RELEASE returned an invalid session")
        valid = {"DOWN", "DRAINING"} if allow_draining else {"DOWN"}
        if response.get("status") not in valid:
            raise ValueError("[LWD] cloud RELEASE returned an invalid state")
