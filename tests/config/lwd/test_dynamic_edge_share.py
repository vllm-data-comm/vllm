# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Plan-driven dynamic edge_share configuration and update rules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from lwd_config_under_test import (
    LwdConfig,
    LwdTopology,
    validate_edge_share_plan_update,
)
from test_dynamic_membership import edge_share_edge_payload, local_payload


def _topology(edge_ids: tuple[int, ...]) -> LwdTopology:
    return LwdTopology.from_dict(edge_share_edge_payload(edge_ids))


def test_dynamic_edge_share_allows_middle_removal_and_tail_addition() -> None:
    old = _topology((0, 2))
    new = _topology((0, 3))

    update = validate_edge_share_plan_update(old, new)

    assert [edge.id for edge in update.added_edges] == [3]
    assert [edge.id for edge in update.removed_edges] == [2]
    assert update.added_links[0].cloud == "cloud-3"
    assert update.removed_links[0].cloud == "cloud-2"


def test_dynamic_edge_share_frontend_digest_is_stable_across_plan_changes() -> None:
    old = _topology((0, 2))
    new = _topology((0, 2, 3))

    assert old.frontend_digest == new.frontend_digest
    assert old.digest != new.digest


def test_dynamic_edge_share_rejects_middle_addition() -> None:
    old = _topology((0, 2))
    new = _topology((0, 1, 2))

    with pytest.raises(ValueError, match="contiguous at the tail"):
        validate_edge_share_plan_update(old, new)


def test_dynamic_edge_share_rejects_modifying_an_existing_edge() -> None:
    old = _topology((0, 2))
    raw = edge_share_edge_payload((0, 2, 3))
    edge = next(edge for edge in raw["edges"] if edge["id"] == 2)
    edge["dp"][0]["addr"] = "10.10.0.32"

    with pytest.raises(ValueError, match="cannot modify existing edge"):
        validate_edge_share_plan_update(old, LwdTopology.from_dict(raw))


def test_dynamic_edge_share_rejects_repairing_an_existing_edge() -> None:
    old = _topology((0, 2))
    raw = edge_share_edge_payload((0, 2, 3))
    link = next(link for link in raw["instance_links"] if link["edge"] == 2)
    link["cloud"] = "cloud-repaired"

    with pytest.raises(ValueError, match="cannot re-pair existing edge"):
        validate_edge_share_plan_update(old, LwdTopology.from_dict(raw))


def test_dynamic_edge_share_rejects_global_changes() -> None:
    old = _topology((0, 2))
    raw = edge_share_edge_payload((0, 2, 3))
    raw["discovery"]["max_addresses"] = 512

    with pytest.raises(ValueError, match="must not change global configuration"):
        validate_edge_share_plan_update(old, LwdTopology.from_dict(raw))


def test_dynamic_edge_share_runtime_frontier_never_reuses_removed_ids() -> None:
    old = _topology((0, 2, 3))
    removed = _topology((0, 2))

    validate_edge_share_plan_update(old, removed, next_edge_id=4)

    with pytest.raises(ValueError, match="never reused"):
        validate_edge_share_plan_update(removed, old, next_edge_id=4)


def test_dynamic_edge_share_plan_requires_edge_zero() -> None:
    raw = edge_share_edge_payload((2,))

    with pytest.raises(ValueError, match="requires edge 0 primary"):
        LwdTopology.from_dict(raw)


def test_dynamic_edge_share_plan_caps_edge_ids_at_frontend_capacity() -> None:
    raw = edge_share_edge_payload((0, 8))

    with pytest.raises(ValueError, match="LWD_API_MAX_FRONTENDS=8"):
        LwdTopology.from_dict(raw)


def test_dynamic_edge_share_plan_requires_named_one_to_one_links() -> None:
    raw = edge_share_edge_payload((0, 2))
    raw["instance_links"][1]["cloud"] = raw["instance_links"][0]["cloud"]

    with pytest.raises(ValueError, match="one-to-one"):
        LwdTopology.from_dict(raw)

    raw = edge_share_edge_payload((0, 2))
    raw["instance_links"] = [
        {"edge": 0, "cloud": "cloud-0"},
        {"edge": 2, "cloud": 0},
    ]
    with pytest.raises(ValueError, match="cloud names"):
        LwdTopology.from_dict(raw)


@pytest.mark.parametrize(
    ("entry", "match"),
    [
        ({"role": "edge"}, "require instance_id"),
        ({"role": "cloud", "instance_id": 0}, "role=edge only"),
        ({"role": "edge", "instance_id": 1}, "Instance not found"),
    ],
)
def test_dynamic_edge_share_plan_entry_rules(
    tmp_path: Path, entry: dict[str, Any], match: str
) -> None:
    path = tmp_path / "edge-plan.yaml"
    path.write_text(yaml.safe_dump(edge_share_edge_payload((0, 2)), sort_keys=False))

    with pytest.raises(ValueError, match=match):
        LwdConfig.from_dict({"path": str(path), **entry})


def test_dynamic_edge_share_plan_entry_selects_instance(tmp_path: Path) -> None:
    path = tmp_path / "edge-plan.yaml"
    path.write_text(yaml.safe_dump(edge_share_edge_payload((0, 2)), sort_keys=False))

    selected = LwdConfig.from_dict(
        {"path": str(path), "role": "edge", "instance_id": 2}
    )

    assert selected.instance_id == 2
    assert selected.instance.id == 2
    assert selected.api.attach is not None


def test_dynamic_edge_share_cloud_entry_rules(tmp_path: Path) -> None:
    raw = local_payload("cloud")
    raw["deployment"]["scene"] = "edge_share"
    path = tmp_path / "cloud.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))

    selected = LwdConfig.from_dict({"path": str(path), "role": "cloud"})
    assert selected.instance.name == "cloud-a"

    with pytest.raises(ValueError, match="role=cloud only"):
        LwdConfig.from_dict({"path": str(path), "role": "edge", "instance_id": 0})
    with pytest.raises(ValueError, match="uses name, not instance_id"):
        LwdConfig.from_dict({"path": str(path), "role": "cloud", "instance_id": 0})
