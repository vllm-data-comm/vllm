# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Version dispatch for dynamic membership wire objects."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, TypeAlias

from .lwd_hixl_protocol import LwdHixlDescriptor, LwdHixlPrepareRequest
from .lwd_protocol import (
    LwdCloudDescriptor,
    LwdPrepareRequest,
    _mapping,
)

LwdAnyCloudDescriptor: TypeAlias = LwdCloudDescriptor | LwdHixlDescriptor
LwdAnyPrepareRequest: TypeAlias = LwdPrepareRequest | LwdHixlPrepareRequest


def lwd_descriptor_from_dict(
    raw: Any, *, coord_addr: str | None = None, coord_port: int | None = None
) -> LwdAnyCloudDescriptor:
    payload = _mapping(raw)
    version = payload.get("protocol_version")
    if version == 1:
        if coord_addr is not None or coord_port is not None:
            raise ValueError("[LWD] v1 discovery coordinates belong to its wire fields")
        return LwdCloudDescriptor.from_dict(payload)
    if version == 2:
        return LwdHixlDescriptor.from_dict(
            payload, coord_addr=coord_addr, coord_port=coord_port
        )
    raise ValueError("[LWD] unsupported protocol_version")


def lwd_prepare_request_from_dict(raw: Any) -> LwdAnyPrepareRequest:
    payload = _mapping(raw)
    if payload.get("protocol_version") == 1:
        return LwdPrepareRequest.from_dict(payload)
    if payload.get("protocol_version") == 2:
        return LwdHixlPrepareRequest.from_dict(payload)
    raise ValueError("[LWD] unsupported protocol_version")


def lwd_bind_request(
    request: LwdAnyPrepareRequest, descriptor: LwdAnyCloudDescriptor
) -> LwdAnyPrepareRequest:
    if request.protocol_version != descriptor.protocol_version:
        raise ValueError("[LWD] PREPARE and descriptor protocol versions differ")
    if isinstance(request, LwdHixlPrepareRequest):
        if not isinstance(descriptor, LwdHixlDescriptor):
            raise ValueError("[LWD] v2 PREPARE requires a v2 descriptor")
        return replace(
            request,
            dp_indices=tuple(endpoint.dp_idx for endpoint in descriptor.dp),
            capability_digest=descriptor.capability_digest,
        )
    return request


def lwd_prepare_request(
    descriptor: LwdAnyCloudDescriptor,
    *,
    edge_name: str,
    edge_boot_id: str,
    session: str,
) -> LwdAnyPrepareRequest:
    request = lwd_prepare_request_from_dict(
        {
            "protocol_version": descriptor.protocol_version,
            "edge_name": edge_name,
            "edge_boot_id": edge_boot_id,
            "cloud_name": descriptor.cloud_name,
            "cloud_boot_id": descriptor.boot_id,
            "descriptor_revision": descriptor.descriptor_revision,
            **(
                {
                    "dp_indices": [endpoint.dp_idx for endpoint in descriptor.dp],
                    "capability_digest": descriptor.capability_digest,
                }
                if descriptor.protocol_version == 1
                else {}
            ),
            "session": session,
        }
    )
    return lwd_bind_request(request, descriptor)


def lwd_coordination(
    descriptor: LwdAnyCloudDescriptor,
) -> tuple[str, int] | None:
    if isinstance(descriptor, LwdCloudDescriptor):
        return descriptor.coord_addr, descriptor.coord_port
    if descriptor.coord_addr is None or descriptor.coord_port is None:
        return None
    return descriptor.coord_addr, descriptor.coord_port
