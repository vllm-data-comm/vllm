# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Strict version-2 wire objects for the dynamic HIXL data plane."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from ipaddress import ip_address
from typing import Any, ClassVar

import msgspec

from .lwd_protocol import (
    LwdConnectionKey,
    _canonical,
    _mapping,
    _name,
    _port,
    _string,
)

_MAX_MD_BYTES = 1024 * 1024


def _integer(value: Any, field_name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"[LWD] {field_name} must be an integer >= {minimum}")
    return value


def _address(value: Any) -> str:
    value = _string(value, "addr")
    try:
        parsed = ip_address(value)
    except ValueError as exc:
        raise ValueError("[LWD] addr must be an IP address") from exc
    if parsed.is_unspecified or parsed.is_multicast:
        raise ValueError("[LWD] addr must be a unicast endpoint IP")
    return str(parsed)


def _digest(value: Any, field_name: str) -> str:
    value = _string(value, field_name)
    if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError(f"[LWD] {field_name} must be a lowercase SHA256 digest")
    return value


def _fields(raw: Any, expected: tuple[str, ...], kind: str) -> dict[str, Any]:
    raw = _mapping(raw)
    if set(raw) != set(expected):
        raise ValueError(f"[LWD] {kind} has missing or unknown fields")
    return raw


def _listen_info(value: Any) -> tuple[str, int]:
    value = _string(value, "listen_info")
    host, separator, port = value.rpartition(":")
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    elif ":" in host:
        raise ValueError("[LWD] IPv6 listen_info must use [IP]:port")
    if not separator or not port.isascii() or not port.isdecimal():
        raise ValueError("[LWD] listen_info must be IP:port")
    return _address(host), _port(int(port))


def _format_listener(addr: str, port: int) -> str:
    return f"[{addr}]:{port}" if ":" in addr else f"{addr}:{port}"


@dataclass(frozen=True)
class LwdHixlPlane:
    comm: str
    up_window_size: int
    down_window_size: int

    fields: ClassVar[tuple[str, ...]] = (
        "comm",
        "up_window_size",
        "down_window_size",
    )

    def __post_init__(self) -> None:
        if self.comm != "hixl":
            raise ValueError("[LWD] v2 data_plane.comm must be hixl")
        _integer(self.up_window_size, "up_window_size", minimum=1)
        _integer(self.down_window_size, "down_window_size", minimum=1)

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.fields}

    @classmethod
    def from_dict(cls, raw: Any) -> LwdHixlPlane:
        return cls(**_fields(raw, cls.fields, "data_plane"))


@dataclass(frozen=True)
class LwdHixlEndpoint:
    tp_rank: int
    addr: str
    data_port: int
    arena_md_digest: str

    fields: ClassVar[tuple[str, ...]] = (
        "tp_rank",
        "addr",
        "data_port",
        "arena_md_digest",
    )

    def __post_init__(self) -> None:
        _integer(self.tp_rank, "tp_rank")
        _address(self.addr)
        _port(self.data_port)
        _digest(self.arena_md_digest, "arena_md_digest")

    @property
    def listen_info(self) -> str:
        return _format_listener(self.addr, self.data_port)

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.fields}

    @classmethod
    def from_dict(cls, raw: Any) -> LwdHixlEndpoint:
        return cls(**_fields(raw, cls.fields, "HIXL endpoint"))


@dataclass(frozen=True)
class LwdHixlDP:
    dp_idx: int
    addr: str
    ctrl_port: int
    endpoints: tuple[LwdHixlEndpoint, ...]

    fields: ClassVar[tuple[str, ...]] = ("dp_idx", "addr", "ctrl_port", "endpoints")

    def __post_init__(self) -> None:
        _integer(self.dp_idx, "dp_idx")
        _address(self.addr)
        _port(self.ctrl_port)
        if not self.endpoints or [e.tp_rank for e in self.endpoints] != list(
            range(len(self.endpoints))
        ):
            raise ValueError("[LWD] HIXL endpoints must cover contiguous TP ranks")

    def to_dict(self) -> dict[str, Any]:
        return {
            "dp_idx": self.dp_idx,
            "addr": self.addr,
            "ctrl_port": self.ctrl_port,
            "endpoints": [endpoint.to_dict() for endpoint in self.endpoints],
        }

    @classmethod
    def from_dict(cls, raw: Any) -> LwdHixlDP:
        raw = _fields(raw, cls.fields, "HIXL DP")
        if not isinstance(raw["endpoints"], list):
            raise ValueError("[LWD] endpoints must be a list")
        return cls(
            **(
                raw
                | {
                    "endpoints": tuple(
                        LwdHixlEndpoint.from_dict(item) for item in raw["endpoints"]
                    )
                }
            )
        )


@dataclass(frozen=True)
class LwdHixlDescriptor:
    protocol_version: int
    cloud_name: str
    boot_id: str
    capability_digest: str
    data_plane: LwdHixlPlane
    dp: tuple[LwdHixlDP, ...]
    coord_addr: str | None = field(default=None, compare=False, repr=False)
    coord_port: int | None = field(default=None, compare=False, repr=False)

    discovery_fields: ClassVar[tuple[str, ...]] = (
        "protocol_version",
        "cloud_name",
        "boot_id",
    )
    fields: ClassVar[tuple[str, ...]] = (
        *discovery_fields,
        "capability_digest",
        "data_plane",
        "dp",
    )

    def __post_init__(self) -> None:
        if self.protocol_version != 2:
            raise ValueError("[LWD] unsupported protocol_version")
        _name(self.cloud_name, "cloud_name")
        _string(self.boot_id, "boot_id")
        _digest(self.capability_digest, "capability_digest")
        if not self.dp or [endpoint.dp_idx for endpoint in self.dp] != list(
            range(len(self.dp))
        ):
            raise ValueError("[LWD] dp indices must be contiguous from zero")
        if (self.coord_addr is None) != (self.coord_port is None):
            raise ValueError("[LWD] discovery coordinates must be provided together")
        if self.coord_addr is not None:
            _address(self.coord_addr)
            assert self.coord_port is not None
            _port(self.coord_port)

    @property
    def descriptor_revision(self) -> str:
        return hashlib.sha256(_canonical(self.to_dict()).encode()).hexdigest()

    def discovery_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.discovery_fields}

    def connection_keys(self, edge_name: str) -> tuple[LwdConnectionKey, ...]:
        return tuple(
            LwdConnectionKey(edge_name, self.cloud_name, endpoint.dp_idx)
            for endpoint in self.dp
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "cloud_name": self.cloud_name,
            "boot_id": self.boot_id,
            "capability_digest": self.capability_digest,
            "data_plane": self.data_plane.to_dict(),
            "dp": [endpoint.to_dict() for endpoint in self.dp],
        }

    @classmethod
    def from_dict(
        cls,
        raw: Any,
        *,
        coord_addr: str | None = None,
        coord_port: int | None = None,
    ) -> LwdHixlDescriptor:
        raw = _fields(raw, cls.fields, "descriptor")
        if not isinstance(raw["dp"], list):
            raise ValueError("[LWD] dp must be a list")
        return cls(
            **(
                raw
                | {
                    "data_plane": LwdHixlPlane.from_dict(raw["data_plane"]),
                    "dp": tuple(LwdHixlDP.from_dict(item) for item in raw["dp"]),
                    "coord_addr": coord_addr,
                    "coord_port": coord_port,
                }
            )
        )


@dataclass(frozen=True)
class LwdHixlPrepareRequest:
    protocol_version: int
    edge_name: str
    edge_boot_id: str
    cloud_name: str
    cloud_boot_id: str
    descriptor_revision: str
    session: str
    dp_indices: tuple[int, ...] = field(default=(), compare=False, repr=False)
    capability_digest: str = field(default="", compare=False, repr=False)

    fields: ClassVar[tuple[str, ...]] = (
        "protocol_version",
        "edge_name",
        "edge_boot_id",
        "cloud_name",
        "cloud_boot_id",
        "descriptor_revision",
        "session",
    )

    def __post_init__(self) -> None:
        if self.protocol_version != 2:
            raise ValueError("[LWD] unsupported protocol_version")
        _name(self.edge_name, "edge_name")
        _name(self.cloud_name, "cloud_name")
        for name in (
            "edge_boot_id",
            "cloud_boot_id",
            "descriptor_revision",
            "session",
        ):
            _string(getattr(self, name), name)

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.fields}

    @classmethod
    def from_dict(cls, raw: Any) -> LwdHixlPrepareRequest:
        return cls(**_fields(raw, cls.fields, "PREPARE"))


@dataclass(frozen=True)
class LwdHixlWindow:
    offset: int
    count: int
    window_size: int

    def __post_init__(self) -> None:
        _integer(self.offset, "window offset")
        _integer(self.count, "window count", minimum=1)
        _integer(self.window_size, "window size", minimum=1)

    @property
    def byte_length(self) -> int:
        return self.count * self.window_size

    @property
    def end(self) -> int:
        return self.offset + self.byte_length

    def address(self, window_id: int, byte_length: int) -> int:
        return self.validate_address(window_id, byte_length)

    def validate_address(self, window_id: int, byte_length: int) -> int:
        _integer(window_id, "window_id")
        _integer(byte_length, "byte_length", minimum=1)
        if window_id >= self.count or byte_length > self.window_size:
            raise ValueError("[LWD] window access exceeds its authorized region")
        return self.offset + window_id * self.window_size


@dataclass(frozen=True)
class LwdHixlRemoteArena:
    remote_engine: str
    arena_addr: int
    arena_size: int
    up: LwdHixlWindow
    down: LwdHixlWindow

    def address(self, channel: str, window_id: int, byte_length: int) -> int:
        if channel not in ("UP", "DOWN"):
            raise ValueError("[LWD] invalid HIXL channel")
        region = self.up if channel == "UP" else self.down
        return self.arena_addr + region.validate_address(window_id, byte_length)


@dataclass(frozen=True)
class LwdHixlDPTransport:
    dp_idx: int
    tp_rank: int
    arena_md: str
    up_window_count: int
    down_window_count: int
    up_offset_bytes: int
    down_offset_bytes: int

    fields: ClassVar[tuple[str, ...]] = (
        "dp_idx",
        "tp_rank",
        "arena_md",
        "up_window_count",
        "down_window_count",
        "up_offset_bytes",
        "down_offset_bytes",
    )

    def __post_init__(self) -> None:
        _integer(self.dp_idx, "dp_idx")
        _integer(self.tp_rank, "tp_rank")
        _string(self.arena_md, "arena_md")
        if len(self.arena_md.encode()) > _MAX_MD_BYTES:
            raise ValueError("[LWD] arena_md exceeds 1 MiB")
        _integer(self.up_window_count, "up_window_count", minimum=1)
        _integer(self.down_window_count, "down_window_count", minimum=1)
        _integer(self.up_offset_bytes, "up_offset_bytes")
        _integer(self.down_offset_bytes, "down_offset_bytes")

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.fields}

    @classmethod
    def from_dict(
        cls, raw: Any, *, descriptor: LwdHixlDescriptor | None = None
    ) -> LwdHixlDPTransport:
        transport = cls(**_fields(raw, cls.fields, "DP transport"))
        if descriptor is not None:
            transport.arena(descriptor)
        return transport

    def arena(self, descriptor: LwdHixlDescriptor) -> LwdHixlRemoteArena:
        if self.dp_idx >= len(descriptor.dp):
            raise ValueError("[LWD] transport refers to an unknown DP endpoint")
        dp = descriptor.dp[self.dp_idx]
        if self.tp_rank >= len(dp.endpoints):
            raise ValueError("[LWD] transport refers to an unknown TP endpoint")
        endpoint = dp.endpoints[self.tp_rank]
        digest = hashlib.sha256(self.arena_md.encode()).hexdigest()
        if digest != endpoint.arena_md_digest:
            raise ValueError("[LWD] arena MD digest does not match the descriptor")
        try:
            raw = json.loads(self.arena_md)
        except json.JSONDecodeError as exc:
            raise ValueError("[LWD] arena_md must be a JSON string") from exc
        raw = _fields(raw, ("version", "engine_name", "listen_info", "mem"), "arena MD")
        if raw["version"] != "1.0":
            raise ValueError("[LWD] unsupported arena MD version")
        remote_engine = _string(raw["engine_name"], "engine_name")
        if _listen_info(raw["listen_info"]) != (endpoint.addr, endpoint.data_port):
            raise ValueError("[LWD] arena MD listen_info does not match the endpoint")
        if not isinstance(raw["mem"], list) or len(raw["mem"]) != 1:
            raise ValueError("[LWD] arena MD must contain exactly one business arena")
        mem = _fields(raw["mem"][0], ("addr", "size"), "arena memory")
        arena_addr = _integer(mem["addr"], "arena addr", minimum=1)
        arena_size = _integer(mem["size"], "arena size", minimum=1)
        up = LwdHixlWindow(
            self.up_offset_bytes,
            self.up_window_count,
            descriptor.data_plane.up_window_size,
        )
        down = LwdHixlWindow(
            self.down_offset_bytes,
            self.down_window_count,
            descriptor.data_plane.down_window_size,
        )
        if up.end > arena_size or down.end > arena_size:
            raise ValueError("[LWD] window region exceeds the arena")
        if max(up.offset, down.offset) < min(up.end, down.end):
            raise ValueError("[LWD] UP and DOWN window regions overlap")
        return LwdHixlRemoteArena(remote_engine, arena_addr, arena_size, up, down)


def lwd_select_protocol(header: str | None, supported: tuple[int, ...]) -> int:
    if not supported or any(
        type(version) is not int or version < 1 for version in supported
    ):
        raise ValueError("[LWD] supported protocol versions are invalid")
    if header is None:
        if 1 not in supported:
            raise ValueError("[LWD] peer has no common protocol version")
        return 1
    try:
        advertised = [int(item.strip()) for item in header.split(",")]
    except ValueError as exc:
        raise ValueError("[LWD] invalid supported-protocol header") from exc
    if not advertised or len(advertised) > 32 or any(item < 1 for item in advertised):
        raise ValueError("[LWD] invalid supported-protocol header")
    common = set(advertised).intersection(supported)
    if not common:
        raise ValueError("[LWD] peer has no common protocol version")
    return max(common)


class LwdHixlTransferNotice(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    protocol_version: int
    session: str
    channel: str
    kind: str
    seqno: int
    window_id: int | None = None
    byte_length: int | None = None

    fields: ClassVar[tuple[str, ...]] = (
        "protocol_version",
        "session",
        "channel",
        "kind",
        "seqno",
        "window_id",
        "byte_length",
    )
    channel_kinds: ClassVar[dict[str, frozenset[str]]] = {
        "UP": frozenset(("UP_GRANT", "UP_READY", "TRANSFER_CANCEL")),
        "DOWN": frozenset(
            ("DOWN_REQUEST", "DOWN_READY", "DOWN_ACK", "TRANSFER_CANCEL")
        ),
    }

    def __post_init__(self) -> None:
        if self.protocol_version != 2:
            raise ValueError("[LWD] unsupported protocol_version")
        _string(self.session, "session")
        if self.channel not in self.channel_kinds:
            raise ValueError("[LWD] invalid HIXL notice channel")
        if self.kind not in self.channel_kinds[self.channel]:
            raise ValueError("[LWD] HIXL notice kind does not match its channel")
        _integer(self.seqno, "seqno")
        if self.window_id is not None:
            _integer(self.window_id, "window_id")
        if self.byte_length is not None:
            _integer(self.byte_length, "byte_length", minimum=1)
        if self.kind != "TRANSFER_CANCEL" and (
            self.window_id is None or self.byte_length is None
        ):
            raise ValueError("[LWD] HIXL transfer notice requires window and length")

    def to_dict(self) -> dict[str, Any]:
        return {
            name: getattr(self, name)
            for name in self.fields
            if getattr(self, name) is not None
        }

    @classmethod
    def from_dict(cls, raw: Any) -> LwdHixlTransferNotice:
        raw = _mapping(raw)
        if not set(raw).issubset(cls.fields) or not set(raw).issuperset(cls.fields[:5]):
            raise ValueError("[LWD] HIXL notice has missing or unknown fields")
        return cls(**raw)
