# Motor target and shared remote transport

Resolve these facts from the user, explicit existing configuration and live
read-only evidence: host/port/user or configured endpoint alias; optional
container; remote Motor source path; native config directory; kube context;
namespace/service/model; reachable service endpoints; evidence destination.
These facts are conditional: offline analysis needs evidence origin/revision, not
a host or cluster; configuration authoring needs the selected native schema;
remote deployment needs a bound endpoint and its actual execution backend.
A local source checkout is optional. Do not require parity or a new source copy
for deployment using an existing remote tree and image packages.

Do not commit machine inventories, kubeconfig contents, credentials or private
logs into this public plugin. Reuse remote-dev `auth_ref`/existing SSH auth.
Do not bootstrap keys or change remote authentication during read-only probes.
When the user authorizes reuse of an existing password credential, import it via
remote_auth setup with install_key=false; keep the secret in process memory/stdin,
never tool output or shell arguments. This configures local shared authentication
without installing remote keys. Inspect the actual tool schema first.
Motor-specific paths/context remain explicit task input, separate from shared
SSH authentication. Do not copy the private workspace inventory into the plugin.

## Host remote-dev transport surface

Use the remote tools actually advertised by the active MindIE Agent MCP server
(the host may prepend an MCP namespace). These are remote operations, not local
shell tools. See [host transport surface](transport-surface.md) for the exact
tool names, parameters, and continuation handle conventions of the current host
adapter (`codex`, `agy`, `canonical` / Cursor, `claude_wb`, `kimi`).

Supply an explicit endpoint (`target` or `alias`/`host`/`port`/`user`/optional
`container`/`root`/`auth_ref`/`identity_file`/`runtime_env`) for new commands;
continuation can recover the endpoint from the existing job record. Keep the
returned job/session handle exactly as typed by the host tool surface; do not
invent IDs or substitute a local terminal session. Quote remote paths and
arguments with proper shell quoting; JSON serialization alone is not shell
escaping.

Choose bounded output; preserve full relevant logs as existing job/artifact
references. Separate tool-request success, process exit, and service health.
After interruption or reconnect, query the original handle and actual resources
before resubmitting. Check `isError` and terminal status before continuation;
a failed submission may include a handle but is not a running session.
Stop a temporary port-forward by its own handle; this is
not permission to delete a deployed service.

## Execution and permission boundary

For remote Motor operations, prefer shared remote-dev. If tools or access fail,
report the concrete blocker and any known effects, continue independent local/
offline work, and do not silently change transports or repeat a write. An
explicitly authorized alternative transport may be used within the same scope;
reconcile uncertain operations before switching. Missing access does not
authorize installing dependencies, changing authentication or repairing a cluster.
Explicit user instructions take precedence; preserve previously authorized scope.

## Unexpected outcomes across Motor skills

Apply [the shared unexpected-result policy](../../motor-diagnose/references/unexpected-results.md)
to every operation, including successful commands whose observed effects miss
the goal. A BLOCKED/FAIL label stops dependent execution, not available permitted
investigation. Keep established authorization and explicit opt-out across subskills.
An opt-out is not permission to skip mandatory restoration or hide the failure.

## Scope and evidence shared by Motor skills

Carry the user's existing authorization across subskills. A specific request to
deploy or fix covers necessary preparation for that goal on the selected target;
it does not cover another service, shared source overwrite, arbitrary cleanup,
additional fault injection or an unrequested formal benchmark. Ask only for
unresolved choices or actions beyond the established scope, not every phase.
Read-only and discussion requests remain read-only. Use task-owned paths for
outputs, preserve unrelated/dirty files, and clean up only owned temporary jobs.
Raw logs, credentials and private inventory stay outside tracked plugin files.

Return facts with time, source/revision, scope and artifact references. Distinguish
PASS, FAIL, BLOCKED and NOT RUN per assertion and completed/failed/unknown effects.
An unavailable tool or truncated observation does not prove a negative result.
Use bounded jobs and deadlines, keep returned handles, and reconcile before retry.

Keep every kubectl command on the selected remote endpoint and explicit context.
Never fall back to an unrelated local kubeconfig. K8s/MindCluster owns workload
placement; the Agent coordinator is not the Motor Coordinator or a replacement
scheduler. Existing cluster reservations may establish resource ownership;
do not independently lease the same devices as though they were free bare-metal
cards. No mutation follows from read-only diagnosis or connection validation.
