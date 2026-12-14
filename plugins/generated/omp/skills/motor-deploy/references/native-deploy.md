# Native preflight and deployment

## Resolve version-specific requirements

Read current native config, deployer help, templates and relevant implementation
in the selected Motor revision. Derive supported modes, API kinds, scheduler,
operator, resource keys and ports from what this deployment actually generates.
Do not enforce a historical cluster component list as universal requirements.
[The environment reference](environment-contract.yaml) contains discovery hints
only; unresolved requirements stay unknown until checked against target code.

Check API access for the needed namespace/resources (cluster-wide list access
is not inherently required). Inspect scheduler/operator health only where the
chosen manifests require them. Assess actual NPU requests, placement, node
health, weight mounts and image accessibility. Use motor-resources when capacity
needs investigation; allocatable totals do not establish free resources.
Check actual Service ports/ranges/conflicts rather than template defaults.
Image observations cover only the nodes actually inspected; do not create a
privileged DaemonSet as an automatic read-only preflight.

## Generate and review

In the selected remote <motor_source>/examples/deployer, after verifying help:

```bash
python3 deploy.py --config_dir "$CONFIG_DIR" --dry-run
```

Dry-run writes generated files. Use a task-owned output location or preserve
existing output before a native CLI that overwrites it; establish its behavior
from current source. It is not a read-only cluster probe. Inspect this invocation's
exact YAML list, namespace, image, roles, resources, mounts, placement and ports.
Do not include stale manifests, helper JSON or logs in kubectl apply.

With API access, use explicit context and namespace and each exact quoted YAML
as a separate -f argument for server-side dry-run. If the namespace is absent,
record server validation as BLOCKED. This need not block config generation.
For an authorized new deployment, review the native namespace-creation behavior
and include creating only the new task namespace in the deployment plan; then
perform server validation before applying workloads. Validation-only requests
never create namespaces. Respect admission errors rather than bypassing them.

## Execute

Bind the native CLI to the explicit selected kube context. Where it has no
context option, use an execution-scoped protected KUBECONFIG copy with that
context; never change the shared current-context. Remove task-owned copies at
completion and never print credential contents. Unresolved context means BLOCKED.

```bash
python3 deploy.py --config_dir "$CONFIG_DIR"
```

Track the original session and inspect generated workload kinds and live owner
resources with explicit context/namespace. Use a bounded observation deadline
from relevant settings or the selected task; report timeout without silently
extending it. Preserve stdout/stderr, exit status and unknown external effects.
Then perform the selected motor-validate checks. On failure use motor-diagnose
before another write, including a retry. No source-tree PYTHONPATH overrides;
run installed image packages or a deliberately prepared native wheel path.
