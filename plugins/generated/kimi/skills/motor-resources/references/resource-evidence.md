# Read-only resource evidence

## Host and device observation

Run on each selected endpoint through shared remote-dev:

```bash
date -u +%FT%TZ
hostname
npu-smi info
```

A missing command/permission is unknown; do not install it. If more topology
information is needed, inspect that installed npu-smi version's help and use its
supported read-only listing. Preserve board name, NPU/chip/physical identity,
health, HBM used/total and process rows. `AICore=0` with a model process or nearly
full HBM is occupied. Nonzero baseline memory with no listed process can be a
candidate, but is not proof of exclusive availability. Capture the sampling time;
resource state can change after the probe. Prefer a second observation only
when an ambiguity or transient state justifies it.

## K8s observation

Once the selected remote kube context is known, always pass it explicitly:

```bash
kubectl --context "$CTX" get nodes -o json
kubectl --context "$CTX" get pods -A -o json
```

Use actual NPU resource keys advertised in node status, rather than hardcode a
resource quantity or treat GPU/CPU limits as NPU. For each node show health,
unschedulable/taints, capacity and allocatable. Group scheduled non-terminal
Pods by node; Succeeded/Failed Pods no longer reserve devices. Distinguish
requests, limits and actual device processes. Do not count unbound Pending Pods
as already allocated, but flag their competing demand.

For ordinary Pods with no init containers/sidecars/overhead, the Pod request
for a resource is the sum of its container requests; sum those per node.
Compute allocatable minus scheduled effective requests only from complete API
results. Init containers, restartable init sidecars, overhead, Pod-level resources
or device-specific resource schemes need the target Kubernetes version's effective
request semantics. If these are present and not resolved, label headroom unknown
and show the source requests instead of using an inaccurate simple sum.

Do not identify which physical cards a Pod owns from the request count alone.
Correlate existing device-plugin allocation evidence or process binding only if
available through read-only access. Unknown ownership stays explicit. Missing
cluster access is different from a confirmed standalone host with no scheduler.

## Bounded evidence and sharing

The remote-dev output preview may be truncated. Do not infer omitted devices or
Pods are absent. Read the existing raw artifact/log in bounded pages through the
advertised remote command/artifact tools, or summarize complete JSON remotely
with a task-local standard-library command. There is no need for another daemon
or an inventory database in the plugin. Capture selected commands and evidence
paths locally; keep credentials, private inventory and live machine data out of
public plugin commits. Shared remote-dev still records its normal task logs.
