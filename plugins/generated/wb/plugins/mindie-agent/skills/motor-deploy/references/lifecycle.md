# Updating an existing Motor service

Resolve resource ownership, current effective config/package, target component
and desired end state. Inspect current native help and implementation before
choosing update/restart/delete commands; no action here implies all are needed.

## Config or package update

Use motor-config-edit for a reviewable native config diff and motor-build-wheel
only for a requested package build. Determine how this revision renders and
mounts configuration and how a process actually reloads it. File modification,
ConfigMap update, process reload and Pod replacement are different effects.

For a component-only Controller/Coordinator change, identify that component's
ConfigMap/workload and actual package installation path. Inspect native update
scope before using a broad deploy.py or --update_config: if it also touches
P/D, use a supported component-scoped path or stop with the specific limitation.
Do not promise engines remain untouched without observing the affected objects.
Shared boot.sh changes can affect P/D on later restarts; include that scope.

Show the exact patch, affected objects, backup and validation. Apply the smallest
supported change within current authorization, then check effective config/
loaded package and service behavior. Failed updates route to motor-diagnose;
rollback is executed only when included and supported, never by guessing.

## Restart

Discover exact owned Deployment/StatefulSet or other native workload. Use its
supported restart mechanism only for requested components; never --all or a
namespace-wide replacement. Record old/new process or Pod identities, bounded
rollout state and relevant service checks. Do not restart to discover a cause.

## Stop

Inspect the target version's delete.sh and its true deletion scope before use.
If it deletes a namespace or additional resources outside authorization, use a
supported narrower removal of exactly owned manifests/resources, or report the
scope conflict. Do not use stale generated files as ownership proof. Verify
selected workloads/endpoints are removed or stopped as intended and preserve
unrelated resources. Stopping does not imply deleting user data or storage.
