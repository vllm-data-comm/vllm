# Dynamic `edge_share`: plan-driven shared edge

## Summary

Dynamic membership supports `scene: edge_share` with the same shared-engine
semantics as static `edge_share`: edge 0 runs the one engine, every other
logical edge is a frontend of it, and every edge is paired with exactly one
cloud service. The edge YAML is explicit about the logical edge plan; cloud
YAMLs stay local to each cloud. The plan may grow at the tail and may remove
non-primary pairs only after their dynamic links are gone.

This document records the frozen design and the code that implements it. Real
UCX data-plane runs, multi-host clouds, and long-running stability are not
verified by the lightweight unit tests described below.

## Configuration layouts

### Edge-side plan YAML

The edge YAML keeps the common `deployment`, `feature_ctrl`, `discovery`,
`gateway`, `qos`, `control_plane`, and `observability` blocks. There is no
top-level `name`, `dp`, or `coordination`; those belong to the logical edges:

```yaml
deployment:
  scene: edge_share
  dynamic_membership: true
  data_plane_comm: host
  data_plane_host: {deployment: in_process}
discovery:
  cloud_cidrs: ["10.30.0.0/30"]
  coord_ports: [18000]
edges:
  - id: 0
    dp: [{dp_idx: 0, addr: 10.10.0.31}]
    api: {rpc_port: "10.10.0.31:8100"}
  - id: 2
    dp: [{dp_idx: 0, addr: 10.10.0.31}]
    api: {attach: "10.10.0.31:8100"}
instance_links:
  - {edge: 0, cloud: cloud-a}
  - {edge: 2, cloud: cloud-b}
```

Rules:

* `edges` is explicit, starts at edge 0, may be sparse, and every edge id must
  be below `LWD_API_MAX_FRONTENDS` (8). Each edge entry carries only its local
  DP0; it must not have ranks, listeners, a name, or a PCP override.
* `instance_links` is explicit and one-to-one. Every edge has exactly one link,
  every link names a cloud by `name`, and cloud names are unique in the plan.
* Edge 0 is the engine primary. Other edges keep their instance ids as
  frontend slots and API attachment is validated exactly like static
  `edge_share`.
* `role=edge` with this layout requires `instance_id`, which selects one
  `edges[]` entry. `role=cloud` is rejected for this file.

### Cloud-side local YAML

Each cloud has its own local dynamic YAML as before, with top-level `name`,
`dp[]`, and `coordination`. It has no `edges`, `instance_links`, `discovery`,
or `paired_edge_id`; `role=cloud` must not pass `instance_id`. One-to-one
pairing is a property of the edge plan; the cloud remains name-driven and
accepts valid dynamic PREPARE sessions from any allowed edge name.

An `edge_share` cloud keeps the same local launch and discovery endpoint as
`lwd_cluster`. Its full DP list is learned from the cloud descriptor, not from
the edge plan.

## Runtime semantics

The primary edge (instance 0) runs the shared engine and owns one dynamic
membership per plan link. Each link derives its protocol edge name from its
logical edge id:

```text
edge instance id 0 -> wire identity "instance_0"
edge instance id 2 -> wire identity "instance_2"
```

The cloud side sees and registers `instance_<id>` as the edge name. The local
frontends still use their numeric `client_index`; the edge scheduler maps that
index to the derived wire identity for probes, routing, and request state.
There is no local deployment namespace, so cross-deployment name collisions
remain a deployment-level concern. Edge plan entries do not have a separate
`name` field.

For every plan link the primary runs bounded discovery, PREPARE/READY, control
plane, Host data-plane build, and the same timeout-based release lifecycle as
dynamic `lwd_cluster`. A lost cloud link is released and the pair becomes
ready to reconnect under the retained plan. Plan removal is a separate
operator action and does not send RELEASE to a live pair.

Dynamic `edge_share` is limited to the existing dynamic membership Host /
`in_process` constraints. It does not add device/HCCL support and does not
preserve static `edge_share` multi-DP or edge/cloud DP alignment. The edge
engine uses the primary edge's local DP0; discovered clouds may have their own
complete DP lists.

## Plan updates

The primary watches the edge plan file. A changed modification time queues one
reload tick to the engine thread; the engine re-reads and validates the file.
File changes that do not change semantics are no-ops. An invalid, structurally
invalid, or rejected file keeps the previous plan and is not automatically
retried; resubmitting the file (a new modification time) is a new attempt.

Structural update contract:

* Only whole pairs are added, and only at the tail. Additions are consecutive
  and start at the next unused edge id. A running engine also tracks the next
  unused id so an id removed in an earlier revision is never reused during
  the process lifetime. This saved frontier can be above the current plan's
  maximum after the top id was removed; additions still start at the
  frontier, which also avoids filling holes. A restart rebuilds the frontier
  from the current file because no id history is persisted.
* Any non-primary pair may be removed. Edge 0 is permanent and immutable, and
  existing edge entries and pairings may not be edited or re-paired.
* Deployment, feature, discovery, gateway, QoS, control-plane, and other
  global blocks are frozen; a revision that changes them is rejected.
* The whole revision is atomic. The plan watcher takes liveness state from
  dynamic membership before accepting removal: a removed pair that still has
  membership state, a runtime connection, pending/releasing commands, or
  incomplete discovery retry/release state rejects the whole revision.
* A rejected revision changes nothing. A liveness rejection does not send
  release or otherwise tear down the live pair.
* An accepted removal only stops/removes the pair's discovery and plan state;
  it does not send release or teardown. API frontend/client registrations are
  not part of pair liveness: a removed pair whose link is already gone is
  accepted even if its frontend process remains running. Requests through
  that stale frontend fail for lack of a live link, and operations must stop
  the process.

Cloud processes and API frontends are not started or stopped by the plan.
Adding a new pair requires a separately launched cloud YAML; adding a new
frontend is done by launching its API command with the updated plan and its
`instance_id`.

### Frontend capacity

The shared engine keeps the host-comm frontend capacity of 8 slots
(`LWD_API_MAX_FRONTENDS`). This is independent of the number of rows in the
plan: sparse edge ids occupy their own slots, the startup barrier waits for
the planned remote frontend **indices** (a spare-capacity frontend does not
satisfy it), and later frontends may attach into unused capacity without
restarting the primary. The frontend-config digest excludes the edge/link
inventory, so a frontend launched from a grown or shrunk plan can still attach
to the running primary. Removed frontends are not stopped by the plan.

## Code map

* `vllm/config/lwd/topology.py`: dynamic `edge_share` layouts, named
  `LwdEdgeShareLink`, the plan view, and
  `validate_edge_share_plan_update` / the runtime next-id frontier.
* `vllm/config/lwd/entry.py`: role/layout selection and required
  `instance_id` for edge plans.
* `vllm/v1/lwd_control/lwd_comm/lwd_id_adapter.py`: derived
  `instance_<id>` identity and `client_index` mapping.
* `vllm/v1/lwd_control/lwd_dynamic_membership/lwd_edge_share_runtime.py`:
  per-link discovery/membership services, shared scanner, plan watcher, and
  runtime plan updates.
* `vllm/v1/lwd_control/lwd_dynamic_membership/lwd_edge_runtime.py`: shared
  multi-edge runtime adapter and startup branch.
* `vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py`: plan
  reload tick on the engine thread.
* `vllm/entrypoints/openai/lwd/frontend_attach.py`: planned frontend indices
  versus reserved capacity; sparse edge ids gate and attach in their own
  slots.

The static `edge_share` increment contract in
`docs/design/lwd_topology_update.md` remains separate and unchanged;
dynamic `edge_share` does not use `diff_topology`.

## Verification scope

The configuration and update-rule tests cover sparse plan layouts, explicit
named links, role/entry rules, tail-only additions, primary immutability,
global-field freezes, liveness-frontier reuse, frontend digest stability, and
derived identities. Runtime adapter tests cover multi-edge identity
registration. Dynamic membership tests cover the local-link-state predicate
used by plan liveness.

The 2-edge/2-cloud dynamic `edge_share` scenario has been verified on target
hardware. Multi-host/multi-DP topologies, plan updates with live clouds,
cloud restarts, and long-running stability remain to be verified there.
