---
name: motor-resources
description: "Read-only inventory of existing Motor/Ascend hosts, NPU process and memory occupancy, and Kubernetes NPU allocations. Use for 查空闲机器、哪些卡空着、资源盘点、部署前选环境、环境排队、领取与交接. Explicit shared environment booking uses the configured portal; inventory alone never reserves devices or deploys workloads."
---

# Motor resource inventory

Read and apply [shared unexpected-result handling](../motor-diagnose/references/unexpected-results.md) before execution.
Unexpected outcomes automatically continue to investigation unless the user
explicitly opts out; preserve existing scope and required cleanup.

For explicit queue/booking requests, go directly to [automatic portal connection](references/shared-queue.md). The bundled client defaults to the smoke portal and handles public certificate trust, first browser confirmation and later credential renewal. Do not ask the user to hand-copy tokens or certificates. Resource-only requests follow the inventory workflow below.

Use existing MindIE Agent remote-dev to show which known machines/devices are
candidates for a real deployment. Read [target and transport](../motor-deploy/references/target-and-transport.md)
and [resource evidence](references/resource-evidence.md) before probing.

## Select targets

Resolve user-selected hosts or an explicitly available machine inventory. If
an advertised coordinator inventory/reservation tool is available, inspect its
actual read-only schema and reuse that data. Do not invent coordinator actions,
scan network ranges, infer passwords across hosts, or assume this local plugin
contains the user's private inventory. Ask for targets when none are available.
Existing endpoint aliases may select hosts; Motor config/source is not required.

For several hosts, list the chosen scope, deduplicate host/port/user, and reuse
known credential references. Import an existing credential only when authorized,
with install_key=false and no secret output. When observations establish a shared credential or network blocker, stop
dependent probes and label them NOT CHECKED rather than retrying credentials
across that group. Distinguish host-specific failures; independently reachable
targets may still be inspected.

## Collect and compare

1. Query remote identity and UTC sampling time. Use the advertised remote
   command tool (see [target and transport](../motor-deploy/references/target-and-transport.md))
   and follow returned running sessions; keep remote command output bounded.
2. Inspect npu-smi device health, physical/chip IDs, HBM total/used, utilization
   and the device process table. Do not import torch/torch_npu, load weights,
   run a workload or create a device context to probe availability.
3. On a host with an explicitly selected kube context, query nodes and Pods
   read-only. Record Ready/unschedulable/taints, NPU allocatable, non-terminal
   scheduled Pod resource requests, and competing pending workloads. A current
   context may be discovered read-only but must be shown and bound explicitly
   in subsequent queries; do not silently switch clusters.
4. Correlate runtime device processes, K8s allocations and any actual reservation
   evidence. Record per-host failures separately and preserve raw output refs.
   Do not turn missing npu-smi, absent kubeconfig, stale output or API denial into
   zero occupancy. A standalone host without K8s can have a hardware observation,
   but its scheduler/reservation availability remains unknown.

## Relate candidates to the requested workload

When a model/topology goal is supplied, compare actual per-node device shape,
HBM, placement, mounts/image evidence and scheduler constraints to its known
requirements. Derive memory/device needs from verified config or measurements;
unknown model requirements remain unknown, not a guessed capacity estimate.
Report a viable candidate set and gaps; this read-only comparison does not
reserve cards, edit config or start a load. Pass verified facts to motor-deploy
when deployment is separately requested. Do not repeat already resolved questions.

## Classify without acquiring

- **Candidate idle / 候选空闲**: current device health is OK and no device process
  is observed; memory/utilization are consistent with idle. Report K8s free
  capacity and reservation checks separately. This is not exclusive ownership.
- **Occupied / 正在占用**: a device process, scheduled allocation, or a confirmed
  reservation consumes the resource. Zero utilization does not negate occupancy.
- **Unknown / 无法确认**: access failure, incomplete/truncated evidence, ambiguous
  topology or contradictory runtime/scheduler views. Unknown reservation makes
  ownership unknown; it does not erase a valid device occupancy observation.
- **Not checked / 未检查**: outside selected scope or skipped after group failure.

K8s numeric headroom is an estimate, not physical card identity. On multi-Die
hardware do not equate logical device/chip IDs with physical NPU packages. Do not
name an exact schedulable card from Pod request totals without binding evidence.

Report host/alias, hardware and device IDs, HBM used/total, device processes,
K8s allocatable/requested/headroom (or unknown), classification, sample time and
commands/artifact refs. End with the candidate machine/card set to coordinate
and the exact missing ownership/capacity facts. Never stop someone else's job,
delete Pods, drain nodes, install drivers/keys, reserve resources, start services
or modify deployment config as part of inventory. The user coordinates allocation
before a separately authorized deployment.

## Private Motor knowledge

For relevant prior experience, use [Motor private knowledge](../motor-knowledge/SKILL.md)
with `domain: motor`. Verify retrieved conditions against current evidence.
After a verified reusable milestone, follow its selected-evidence write workflow
and report local vs private-PR status separately. Knowledge failure does not
prevent live evidence collection. Do not bulk-import transcripts or publish
upstream as a side effect of this workflow.

## Shared smoke-environment queue (only when requested)

For explicit environment booking/排队/领取/交接, use bundled scripts/resource_queue.py
against the configured shared portal, not an independent local queue. Pure
resource questions remain read-only. This is environment-level coordination;
Kubernetes still owns scheduling and no physical-card reservation is implied.

Read [portal client workflow](references/shared-queue.md). Browser and Agent use
the same authenticated backend. First-use browser confirmation binds the human owner and requires a valid permanent/temporary whitelist. Show the returned safe link/code to the user; resume only after their confirmation. Never approve on their behalf, invent a contact, submit as root, use another person's token or bypass missing/expired authorization. Every submission needs a purpose, duration, actual session
identity and stable idempotency key. Claim only when it is your turn AND handoff
has been explicitly confirmed. Booking does not authorize deploy/load/cleanup.

Ending use requests handoff; an administrator must confirm before the environment
is released. Do not delete Pods or force-release resources to clear the queue.
On timeout query the original request/state before retrying; never submit a new
request with a new key just because a reply was lost.
