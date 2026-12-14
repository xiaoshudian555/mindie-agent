---
name: motor-deploy
description: "Prepare and carry out Motor deployment or a requested lifecycle change, including missing native configuration and optional package preparation. Use for Motor 部署、起服务、更新、重启、停止 and deployment preflight/status."
---

# Motor deployment and lifecycle

Read and apply [shared unexpected-result handling](../motor-diagnose/references/unexpected-results.md) before execution.
Unexpected outcomes automatically continue to investigation unless the user
explicitly opts out; preserve existing scope and required cleanup.

Complete the user's selected deployment goal using the target version's native
interfaces. An existing configuration is useful input, not an entry requirement.
This skill works without a local motor-workspace checkout.

Read [target and transport](references/target-and-transport.md). Keep discussion,
artifact preparation, read-only checks and live changes distinct. An explicit
instruction authorizes its necessary in-scope work; retain that authorization
across steps. Do not ask for approval again merely because a subskill is loaded.

## Establish the goal and current state

Resolve the requested model/service, target, desired end state, constraints and
acceptance checks from the request, existing config and read-only observations.
Discover missing facts before asking. Ask only for choices that cannot be
inferred and materially affect the result; continue independent preparation.
Never select a target from cwd or an old successful run.

Determine whether this is a new deployment, an update to an existing service,
a component-only change, restart, stop, preflight or status. Inspect actual
ownership, current config, software revision and native CLI capabilities.
Generic Docker/RBG tasks keep their own workflow; do not force them through
Motor's native deployer. If this selected Motor revision itself implements a
requested backend/mode, inspect and follow that native path; a historical hint
list neither proves nor rules out support.

## Prepare only what this goal needs

| Need | Read / use |
| --- | --- |
| Find an available environment | [motor-resources](../motor-resources/SKILL.md) |
| Prepare a fresh or partially set up host | [motor-env-prep](../motor-env-prep/SKILL.md) |
| Create or change native config | [motor-config-edit](../motor-config-edit/SKILL.md) |
| Build a requested Motor package | [motor-build-wheel](../motor-build-wheel/SKILL.md) |
| Cluster preflight, dry-run, native deploy | [native deployment](references/native-deploy.md) |
| Component update, restart or stop | [lifecycle](references/lifecycle.md) |
| Online scaling | [motor-scale](../motor-scale/SKILL.md) |

Existing image packages and a usable remote tree need no source synchronization
or rebuild. Copy source only when requested/necessary for the chosen change;
inspect dirty files, destination ownership and overwrite scope first. A build
alone does not authorize package installation or a service restart.

For automatically selected recipes, honor motor-config-edit's two-repository
limit and its no-match/needs-review outcomes; do not invent a third-party fallback.
Consume recipe-report feature setup files and resolve pending setup through the
current native path before dry-run/deploy. Staged MMC files are not automatically
read by Motor and must not be copied over shared templates without authorization.

Review the concrete target, config diff, expected workload changes and validation
scope before mutation. Do not invent another deployer, workflow gate or config
schema. Use native user_config.json/env.json and current supported tooling.

## Execute and verify

Run only the selected native operation; track its returned session. Preserve
the first failure. After interruption or an uncertain result inspect the
original handle and actual state before retrying. Do not make automatic rollback
promises: restore only within the agreed scope and supported mechanism.

For deploy/update/restart, inspect affected workload readiness and endpoints,
then use [motor-validate](../motor-validate/SKILL.md) for the chosen service checks.
For stop, verify the selected resources stopped and unrelated resources remain.
For preflight/status, report the observations without applying resources.
A successful command, Pod Ready, Coordinator readiness and inference success
are different assertions.

On failure use [motor-diagnose](../motor-diagnose/SKILL.md) before another change.
If repair is already requested, carry out the smallest evidenced in-scope fix
and revalidate; diagnosis does not expand the authorized target or action.
Report exact commands, revisions, config/output paths, session handles, observed
changes and PASS/FAIL/BLOCKED/NOT RUN per assertion, including unknown effects.

Use [Motor knowledge](../motor-knowledge/SKILL.md) for applicable experience during
preparation or diagnosis and for selected verified findings afterward. Private
publication and upstream publication remain separate scopes.
