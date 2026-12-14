---
name: motor-config-edit
description: "Find Motor model recipes, fall back to vLLM-Ascend recipes and convert supported arguments into native Motor config; compose requested features such as MMC pooling. Use for Motor 典配、配置生成、配置修改、特性开关. No third-party recipe fallback."
---

# Motor native configuration and composable features

Read and apply [shared unexpected-result handling](../motor-diagnose/references/unexpected-results.md) before execution.
Unexpected outcomes automatically continue to investigation unless the user
explicitly opts out; preserve existing scope and required cleanup.

Read [target and transport](../motor-deploy/references/target-and-transport.md)
for remote work. No local motor-workspace checkout is required. Existing user-
selected config remains authoritative input; use helper compose for feature-only
changes and never silently replace it by search.

## Resolve the base recipe

From the goal and read-only target facts identify exact model/weight variant,
hardware, engine version, topology and requested features. Find the selected
Motor and vLLM-Ascend source snapshots through explicit paths or existing config.
Prefer the target revision over an unrelated latest checkout. Missing access or
an unfamiliar source layout is not proof that a repository has no recipe.

For automatic model config preparation read [recipe workflow](references/recipe-workflow.md)
and use the bundled `scripts/recipes.py` discovery/preparation helper. It reads
repositories as data and never runs tutorial shell commands or deploys services.

1. Search Motor native model recipes first, matching identity, hardware and
   topology. Inspect quantization, context budget, parallel layout and revisions.
2. If no compatible Motor recipe exists, inspect vLLM-Ascend model tutorial
   candidates. Convert supported literal engine flags using the helper. Never
   silently drop unknown flags or map an ordinary single-serve launch into P/D.
3. If neither source has a usable recipe, report the searched scope and missing
   match to the user and stop automatic config generation. Do not use Hugging
   Face, ModelScope, another website, a vaguely similar model or model guesses
   as another fallback. A found but ambiguous/incompatible recipe is needs_review,
   not not_found. Continue only with an explicit user-supplied base or resolved
   evidence from these same sources.

## Compose requested features

Load [feature modules](references/feature-modules.md). Translate natural-language
intent to installed feature aliases and explicit options; e.g. “带 MMC 池化”
selects `mmc` on a supported native P/D base. Resolve capacity/protocol choices
from actual target evidence before asking. Registry entries define fields,
prerequisites, conflicts and source evidence; no universal all-feature checklist.

The helper supports independent enable/disable requests and preserves the base
and source repositories. Unknown features require source-backed mapping work or
a concrete limitation report, not guessed fields. A mapped feature can still
be incompatible with this model/topology/hardware or installed runtime.

MMC produces connector/backend config and, with explicit capacity/protocol,
staged conf files plus native destinations. Before deployment, consume those
setup files through a task-owned native deployer copy or another current native
supported config path. Never assume the generated mmc/ directory is read by
Motor. Do not overwrite shared templates to make it work; unresolved setup blocks
live deployment. Read the module's runtime checks: config is not a pool hit.

## Validate and hand off

Read the selected native config reference, templates and loading/validation
code for fields that need interpretation. Produce complete user_config.json/
env.json in a new task-owned directory, source revisions/hashes, field diffs,
conversion exclusions, feature setup steps and pending checks. Preserve original
files and existing outputs. Verify mounts, model variant, ports, resource demand,
roles and versions; the helper's candidate_generated is not native validation.

For deploy/config-validation return to [motor-deploy](../motor-deploy/SKILL.md)
for feature setup, native dry-run and selected live assertions. Do not invent a
second deployment backend or business config schema. Use
[Motor knowledge](../motor-knowledge/SKILL.md) for conditions-checked experience
and selected verified findings; a prior card cannot bypass the two-source limit.
