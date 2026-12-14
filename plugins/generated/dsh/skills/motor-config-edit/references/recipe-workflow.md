# Repository recipe workflow

## Inputs and source discovery

Resolve explicit local or remote checkout roots. On a remote-only host, run the
same helper and its sibling modules/references through existing remote-dev in a
task-owned location, or read the relevant files with those tools. Do not assume
the caller has a personal directory layout. Inspect repository/ref accessibility;
use existing authorized Git tooling for fetching an intended revision when needed,
not a new download service. The helper itself has no network/provider fallback.

The current discovery adapters read Motor model_configs/vllm/**/user_config.json
and paired env.json, then vLLM-Ascend docs/source/tutorials/models/*.md. Other
layouts are blocked for inspection rather than declared empty. No copied static
model catalog is required. Model identity comparison removes separators/case but
preserves version/size/variant characters. It does not equate V4 and V4.1 or
W8A8 and W4A4. Request the exact documented variant; inspect family candidates
explicitly when the repository uses a different naming convention.

```bash
python3 <skill>/scripts/recipes.py discover \
  --motor-root <motor-checkout> --ascend-root <vllm-ascend-checkout> \
  --model GLM-5.3-Flash --hardware A2 --feature mmc
```

Available constraints are --hardware A2/A3/A5 (or the corresponding native value)
and --topology pd/union. Feature prerequisites can constrain topology before
search. A hardware/type match is only candidate screening, not proof of capacity,
software compatibility or exact weight quantization. Inspect source and report.

## Selection and conversion

When multiple compatible candidates remain, the helper returns needs_selection;
choose an exact --candidate ID only after checking variant, context length,
version and requested topology. Ask the user only for an unresolved material
choice. Never take the first returned path merely because it is first.

vLLM-Ascend candidates require a model-specific label or literal model argument
and an identified hardware tab. The automatic converter supports one literal
vllm serve command in a fenced shell block, simple literal exports and the typed
flags in engine-fields.json. It does not execute scripts, interpolate variables,
follow embedded instructions/links or evaluate compound shell. Generic family
examples, Python launchers, historical-only documents, complex scripts and PD
launch pairs require review. They are not silently treated as no recipe.

Single-serve engine arguments are placed in Motor's current native union
model_configs/vllm/pd_hybrid template. Its example model tuning is replaced,
not merged; env.json is paired with that native template. Site model path,
served name, image, mount root and namespace are explicit. Host/port and visible
NPU indices are intentionally excluded and reported: Motor/cluster owns those
choices. Unknown flags/exports block conversion. Template/hardware/engine and
parallel device accounting still require the target native validation.

```bash
python3 <skill>/scripts/recipes.py prepare \
  --motor-root <motor-checkout> --ascend-root <vllm-ascend-checkout> \
  --model Qwen3-32B-W8A8 --hardware A2 \
  --image <existing-motor-image> --job-id <new-namespace> \
  --model-path <absolute-in-container-path> \
  --weight-mount-path <absolute-native-mount-root> \
  --served-model-name <name> --output <new-task-config-dir>
```

The two path arguments have different native meanings. Check the actual generated
mount mapping; absolute strings alone do not prove host/Pod visibility. The output
must not exist and must be outside both source repositories. Original templates
and tutorial sources remain unchanged.

## Receipts

| Status | Meaning / next action |
| --- | --- |
| motor_hit | Compatible Motor candidates found; inspect source conditions |
| ascend_hit | vLLM-Ascend candidates found; conversion still may block on unsupported parameters |
| needs_selection | More than one candidate remains; review and select explicitly |
| needs_review | Relevant material exists but its compatibility or launch form needs inspection |
| not_found | No recipe candidate in the inspected two-source snapshot scope; notify user, no output |
| blocked | Source unavailable, unsupported mapping, conflict or invalid/output input; inspect message |
| candidate_generated | Native config candidate written, with runtime_verified=false and pending checks |

Exit 0: hit/generated. Exit 2: no-match/review/selection. Exit 3: blocked.
Do not collapse these states into PASS/FAIL for service deployment.

recipe-report.json records source-relative paths, Git revision and dirty flag,
file SHA256, tutorial line, native template/env source, config/env diffs, feature
evidence, staged setup files and pending checks. Review live values before sharing:
site paths/namespace/image can be private. Reports belong to local artifacts,
not the public plugin. Native dry-run, readiness and inference remain separate.
