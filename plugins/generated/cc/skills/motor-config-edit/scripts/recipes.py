# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Find, convert and compose repository recipes; no network, shell execution or deployment.

Only reads explicit source snapshots and writes a new caller-selected output directory.
All candidate files are data. Native dry-run/runtime verification remain separate.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

from recipe_sources import discover, engine_sections, hardware, load, norm, provenance
from recipe_features import apply_features, registry

REFERENCES = Path(__file__).resolve().parents[1] / 'references'


def convert(candidate, motor):
    spec = load(REFERENCES / 'engine-fields.json')
    args = candidate['args'][:]
    if args and not args[0].startswith('--'):
        args.pop(0)  # Site supplies the actual model path, not a tutorial placeholder.
    engine, skipped, mappings = {}, [], []
    while args:
        token = args.pop(0)
        if not token.startswith('--'):
            raise ValueError(f'unexpected positional token: {token}')
        key, sep, value = token[2:].partition('=')
        kind = spec['fields'].get(key)
        if key in spec['site_owned']:
            if not sep:
                if not args or args[0].startswith('--'):
                    raise ValueError('missing site-owned flag value')
                args.pop(0)
            skipped.append(key)
            continue
        if kind is None:
            raise ValueError(f'unsupported vLLM flag --{key}; conversion stopped, nothing dropped')
        if not sep:
            if kind == 'bool':
                value = 'true'
            else:
                if not args or args[0].startswith('--'):
                    raise ValueError(f'missing value for --{key}')
                value = args.pop(0)
        if any(x in value for x in ('$', '`', '<', '>')):
            raise ValueError('unresolved dynamic argument; inspect original recipe')
        if kind == 'json':
            parsed = json.loads(value)
            if not isinstance(parsed, dict):
                raise ValueError('structured engine argument must be a JSON object')
        elif kind == 'bool':
            if value.lower() not in ('true', 'false'):
                raise ValueError('non-boolean flag value')
            parsed = value.lower() == 'true'
        else:
            parsed = {'int': int, 'float': float, 'str': str}[kind](value)
        native = key.replace('-', '_')
        if native in engine:
            raise ValueError('duplicate engine option')
        opposite = native[3:] if native.startswith('no_') else 'no_' + native
        if opposite in engine:
            raise ValueError('contradictory positive and negative flags')
        engine[native] = parsed
        mappings.append({'source': '--' + key, 'target': 'motor_engine_union_config.engine_config.' + native, 'value': parsed})
    if not isinstance(engine.get('tensor_parallel_size'), int) or engine['tensor_parallel_size'] < 1:
        raise ValueError('source recipe must establish tensor parallelism explicitly')
    env = {}
    for key, value in candidate['exports'].items():
        if key in spec['ignored_exports']:
            skipped.append('export:' + key)
        elif key in spec['literal_exports']:
            env[key] = value
        else:
            raise ValueError(f'unmapped export {key}; inspect before conversion')
    base = motor / 'model_configs/vllm/pd_hybrid'
    config, native_env = load(base / 'user_config.json'), load(base / 'env.json')
    # Replace, never merge in the example model's engine-specific tuning.
    config['motor_engine_union_config']['engine_config'] = engine
    config['motor_engine_union_config'].pop('motor_nodemanger_config', None)
    native_env['motor_engine_union_env'] = env
    count = 1
    for key in ('tensor_parallel_size', 'data_parallel_size', 'pipeline_parallel_size'):
        value = engine.get(key, 1)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError('unsupported parallel size')
        count *= value
    config['motor_deploy_config']['hybrid_pod_npu_num'] = count
    return config, native_env, {'template': provenance(motor, base / 'user_config.json'),
                               'template_env': provenance(motor, base / 'env.json'),
                               'site_owned_or_scheduler_owned': skipped, 'field_mappings': mappings}


def differences(before, after, prefix=''):
    if isinstance(before, dict) and isinstance(after, dict):
        result = []
        for key in sorted(set(before) | set(after)):
            path = prefix + '.' + key if prefix else key
            if key not in before or key not in after:
                result.append({'field': path, 'before': before.get(key), 'after': after.get(key)})
            else:
                result.extend(differences(before[key], after[key], path))
        return result
    return [] if before == after else [{'field': prefix, 'before': before, 'after': after}]


def prepare(args, report, motor):
    if args.action == 'compose':
        base = Path(args.base_config).expanduser().resolve()
        config, env = load(base / 'user_config.json'), load(base / 'env.json')
        candidate = {'source': 'user', 'provenance': provenance(base, base / 'user_config.json')}
        conversion = {'native_env': provenance(base, base / 'env.json')}
    else:
        candidates = report['candidates']
        if args.candidate:
            candidates = [x for x in candidates if x['id'] == args.candidate]
            if not candidates:
                raise ValueError('candidate is absent or incompatible; rerun discovery against current sources')
        if len(candidates) != 1:
            return dict(report, status='needs_selection', message='Choose an exact candidate after reviewing variant, hardware, context and version; no first-match selection')
        candidate = candidates[0]
        if candidate['source'] == 'motor':
            path = motor / candidate['file']
            config, env = load(path), load(path.with_name('env.json'))
            conversion = {'native_env': provenance(motor, path.with_name('env.json'))}
        else:
            config, env, conversion = convert(candidate, motor)
    for value in (args.model_path, args.weight_mount_path):
        if value and not Path(value).is_absolute():
            raise ValueError('site model and weight mount paths must be absolute')
    before, env_before = deepcopy(config), deepcopy(env)
    deploy = config['motor_deploy_config']
    for key, value in [('hardware_type', hardware(args.hardware) if args.hardware else None),
                       ('image_name', args.image), ('job_id', args.job_id),
                       ('weight_mount_path', args.weight_mount_path)]:
        if value is not None:
            deploy[key] = value
    for section in engine_sections(config).values():
        engine = section['engine_config']
        if args.model_path:
            engine['model'] = args.model_path
        if args.served_model_name:
            for old in ('served-model-name', 'served_model_name'):
                engine.pop(old, None)
            engine['served_model_name'] = args.served_model_name
    feature_report, staged = apply_features(config, motor, REFERENCES / 'features',
                                            args.feature, args.disable_feature,
                                            json.loads(args.feature_options))
    pending = ['Native dry-run and target engine/version compatibility remain unverified',
               'Verify exact weight/quantization variant, mounts and hardware device accounting against the chosen recipe']
    if any(x['id'] == 'mmc' and x['enabled'] for x in feature_report):
        pending.append('Apply staged MMC conf files through the task-scoped native deployer input before deployment; they are NOT automatically consumed from this output')
        if not staged:
            pending.append('MMC DRAM allocation and protocol not resolved: provide mmc dram_size/protocol options after checking the target')
    result = {'status': 'candidate_generated', 'source': candidate['source'], 'candidate': candidate,
              'conversion': conversion, 'features': feature_report,
              'diff': differences(before, config), 'env_diff': differences(env_before, env),
              'setup_files': [{'staged': name, 'native_destination': value['native_destination']} for name, value in staged.items()],
              'pending_checks': pending, 'runtime_verified': False}
    output = Path(args.output).expanduser().resolve()
    # Refuse source modification and any existing output, even an empty directory.
    sources = [motor]
    if args.ascend_root:
        sources.append(Path(args.ascend_root).expanduser().resolve())
    if args.base_config:
        sources.append(Path(args.base_config).expanduser().resolve())
    for source in sources:
        if output.is_relative_to(source):
            raise ValueError('output must be outside both source repositories')
    output.mkdir(parents=True, exist_ok=False)
    for name, value in [('user_config.json', config), ('env.json', env), ('recipe-report.json', result)]:
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    for name, value in staged.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value['content'])
    return dict(result, output=str(output))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['discover', 'prepare', 'compose'])
    for name in ('motor-root', 'ascend-root', 'model', 'hardware'):
        parser.add_argument('--' + name, required=(name == 'motor-root'))
    parser.add_argument('--topology', choices=['pd', 'union'])
    parser.add_argument('--candidate')
    parser.add_argument('--base-config')
    parser.add_argument('--feature', action='append', default=[])
    parser.add_argument('--disable-feature', action='append', default=[])
    parser.add_argument('--feature-options', default='{}')
    for name in ('output', 'image', 'job-id', 'model-path', 'weight-mount-path', 'served-model-name'):
        parser.add_argument('--' + name)
    args = parser.parse_args(argv)
    try:
        motor = Path(args.motor_root).expanduser().resolve()
        requested = args.topology
        features = registry(REFERENCES / 'features')
        for name in args.feature + args.disable_feature:
            if norm(name) not in features:
                raise ValueError(f'Unknown feature {name}; mapping not installed')
        for name in args.feature:
            requirements = features[norm(name)].get('requires', [])
            if 'pd' in requirements:
                if requested == 'union':
                    raise ValueError(f'{name} requires an established P/D recipe in this mapping')
                requested = 'pd'
        if args.action == 'compose':
            if not args.base_config or not args.output:
                raise ValueError('compose requires --base-config and a new --output')
            report = prepare(args, {}, motor)
        else:
            for name in ('ascend_root', 'model', 'hardware'):
                if not getattr(args, name):
                    raise ValueError(f'{args.action} requires {name}')
            ascend = Path(args.ascend_root).expanduser().resolve()
            report = discover(motor, ascend, args.model, hardware(args.hardware), requested)
            if args.action == 'prepare' and report['candidates']:
                for name in ('output', 'image', 'job_id', 'model_path', 'weight_mount_path', 'served_model_name'):
                    if not getattr(args, name):
                        raise ValueError(f'prepare requires explicit site parameter {name}')
                report = prepare(args, report, motor)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report['status'] in ('motor_hit', 'ascend_hit', 'candidate_generated') else 2
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(json.dumps({'status': 'blocked', 'message': str(error), 'runtime_verified': False}, ensure_ascii=False))
        return 3


if __name__ == '__main__':
    sys.exit(main())
