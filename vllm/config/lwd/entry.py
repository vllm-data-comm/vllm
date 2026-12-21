# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Original path/role/instance entry, without parallel or model projection."""

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, NotRequired

from pydantic import ConfigDict, TypeAdapter, with_config
from typing_extensions import TypedDict

from .api import LwdAPIConfig
from .coordination import LwdCoordinationConfig
from .topology import LwdDPConnection, LwdId, LwdInstance, LwdString, LwdTopology


@with_config(ConfigDict(extra="forbid"))
class _LwdEntry(TypedDict):
    path: LwdString
    role: Literal["edge", "cloud"]
    instance_id: NotRequired[LwdId]


@dataclass(frozen=True)
class LwdConfig:
    path: str
    role: str
    instance_id: int
    topology: LwdTopology
    coordination: LwdCoordinationConfig | None = None
    api: LwdAPIConfig = field(default_factory=LwdAPIConfig)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "api",
            LwdAPIConfig.from_instance(self.instance, self.role, self.topology),
        )
        self.api.validate_topology(self)

    @classmethod
    def from_dict(cls, raw: Any) -> "LwdConfig":
        if isinstance(raw, dict) and "coordination" in raw:
            raise ValueError(
                "[LWD] coordination is retired from lwd_config; "
                "it is now generated inside the topology yaml by "
                "gen_lwd_topology.py. Remove the coordination block "
                "from your lwd_config.yaml."
            )
        entry = TypeAdapter(_LwdEntry).validate_python(raw)
        path, role = entry["path"], entry["role"]
        identity = entry.get("instance_id")
        topology = LwdTopology.from_file(path)
        if topology.is_dynamic_edge_share_plan and role != "edge":
            raise ValueError("[LWD] dynamic edge_share plans apply to role=edge only")
        if topology.is_dynamic_edge_share_cloud and role != "cloud":
            raise ValueError(
                "[LWD] dynamic edge_share cloud layout applies to role=cloud only"
            )
        if identity is None:
            if topology.is_dynamic_edge_share_plan:
                raise ValueError("[LWD] dynamic edge_share plans require instance_id")
            if not topology.dynamic_membership:
                raise ValueError("[LWD] static configuration requires instance_id")
            identity = 0
        elif topology.dynamic_membership and not topology.is_dynamic_edge_share_plan:
            raise ValueError("[LWD] dynamic configuration uses name, not instance_id")
        return cls.from_topology(path, role, identity, topology)

    @classmethod
    def from_topology(
        cls,
        path: str,
        role: str,
        identity: int,
        topology: LwdTopology,
    ) -> "LwdConfig":
        """Build an entry around an already parsed in-memory topology."""
        if topology.is_dynamic_edge_share_plan:
            if role != "edge":
                raise ValueError(
                    "[LWD] dynamic edge_share plans apply to role=edge only"
                )
            plan = topology.edge_share_plan
            assert plan is not None
            instance = plan.edge(identity)
        elif topology.is_dynamic_edge_share_cloud:
            if role != "cloud":
                raise ValueError(
                    "[LWD] dynamic edge_share cloud layout applies to role=cloud only"
                )
            instance = topology.local_instance(role)
        elif topology.dynamic_membership:
            instance = topology.local_instance(role)
        else:
            instance = topology.instance(role, identity)
        coordination = None
        if instance.coordination is not None:
            coord_dict = asdict(instance.coordination)
            if role == "cloud":
                coord_dict["instance_id"] = instance.name or f"cloud-{identity}"
            coordination = LwdCoordinationConfig.from_dict(coord_dict)
            coordination.validate_role(role)
        return cls(
            path,
            role,
            identity,
            topology,
            coordination,
        )

    @property
    def instance(self) -> LwdInstance:
        if self.topology.is_dynamic_edge_share_plan:
            if self.role != "edge":
                raise ValueError(
                    "[LWD] dynamic edge_share plans apply to role=edge only"
                )
            plan = self.topology.edge_share_plan
            assert plan is not None
            return plan.edge(self.instance_id)
        if self.topology.is_dynamic_edge_share_cloud:
            if self.role != "cloud":
                raise ValueError(
                    "[LWD] dynamic edge_share cloud layout applies to role=cloud only"
                )
            return self.topology.local_instance(self.role)
        if self.topology.dynamic_membership:
            return self.topology.local_instance(self.role)
        return self.topology.instance(self.role, self.instance_id)

    @property
    def connections(self) -> tuple[LwdDPConnection, ...]:
        # Static edge_share expands its plan into startup connections. Dynamic
        # edge_share builds named runtime connections from discovery; there is
        # no local cloud inventory from which to expand a static plan.
        if self.topology.is_dynamic_edge_share_plan:
            return ()
        return tuple(
            connection
            for identity in self.topology.engine_members(self.role, self.instance_id)
            for connection in self.topology.connections(self.role, identity)
        )
