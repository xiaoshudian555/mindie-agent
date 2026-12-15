# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read repository recipes as data; never execute tutorial commands."""
from pathlib import Path
import hashlib
import json
import re
import shlex
import subprocess


def norm(value):
    return ''.join(char for char in value.casefold() if char.isalnum())


def hardware(value):
    aliases = {'a2': '800I_A2', 'a3': '800I_A3', 'a5': 'Ascend950'}
    return aliases.get(value.lower(), value)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def provenance(root, path):
    def git(*args):
        p = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else None
    return {'path': str(path.relative_to(root)), 'revision': git('rev-parse', 'HEAD'),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'dirty': bool(git('status', '--porcelain', '--', str(path.relative_to(root))))}


def engine_sections(config):
    return {k: v for k, v in config.items() if k.startswith('motor_engine_')
            and isinstance(v, dict) and 'engine_config' in v}


def topology(config):
    return 'union' if 'motor_engine_union_config' in config else 'pd'


def identity_matches(model, value):
    # No fuzzy family/prefix matching: V4, V4.1 and Flash/Pro must remain distinct.
    return norm(model.split('/')[-1]) == norm(value.split('/')[-1])


def motor_candidates(root, model, hw, requested_topology):
    base = root / 'model_configs/vllm'
    if not base.is_dir():
        raise ValueError('Motor model_configs/vllm is unavailable; inspect this revision rather than declaring no recipe')
    found = []
    for path in sorted(base.rglob('user_config.json')):
        if not path.resolve().is_relative_to(root):
            continue
        config = load(path)
        sections = engine_sections(config)
        parts = path.relative_to(base).parts
        names = [parts[1]] if len(parts) > 2 and parts[0] == 'models' else []
        for section in sections.values():
            engine = section['engine_config']
            names.extend(str(engine.get(k, '')) for k in ('model', 'served_model_name'))
        if not any(identity_matches(model, x) for x in names):
            continue
        reasons = []
        if hardware(config.get('motor_deploy_config', {}).get('hardware_type', '')) != hw:
            reasons.append('hardware_mismatch')
        if requested_topology and topology(config) != requested_topology:
            reasons.append('topology_mismatch')
        env = path.with_name('env.json')
        if not env.is_file() or not env.resolve().is_relative_to(root):
            reasons.append('missing_native_env')
        found.append({'source': 'motor', 'id': 'motor:' + str(path.relative_to(root)),
                      'file': str(path.relative_to(root)), 'topology': topology(config),
                      'compatible': not reasons, 'review': reasons,
                      'provenance': provenance(root, path)})
    return found


FENCE = re.compile(r'^(?P<indent>[ \t]*)```(?:bash|sh|shell)[ \t]*\n(?P<body>.*?)^(?P=indent)```[ \t]*$', re.M | re.S)


def literal_command(body):
    lines = body.replace('\\\n', ' ').splitlines()
    for line in lines:
        value = line.strip()
        if value and not value.startswith(('#', 'export ')) and not re.match(r'^vllm\s+serve\s+', value):
            raise ValueError('additional setup commands require manual review')
    commands = [x.strip() for x in lines if re.match(r'^\s*vllm\s+serve\s+', x)]
    if len(commands) != 1:
        raise ValueError('requires exactly one literal vllm serve command in this block')
    command = commands[0]
    if any(x in command for x in ('$(', '`', '${', '&&', '||', ';', ' >', ' |')):
        raise ValueError('dynamic or compound shell is not convertible')
    args = shlex.split(command, comments=True)
    exports = {}
    for line in lines:
        if line.strip().startswith('export '):
            tokens = shlex.split(line.strip()[7:], comments=True)
            for token in tokens:
                key, sep, value = token.partition('=')
                if not sep or not re.fullmatch(r'[A-Z_][A-Z0-9_]*', key):
                    raise ValueError('non-literal export')
                if any(x in value for x in ('$', '`', ';', '|', '&')):
                    raise ValueError('dynamic export')
                exports[key] = value
    return args[2:], exports


def ascend_candidates(root, model, hw, requested_topology):
    base = root / 'docs/source/tutorials/models'
    if not base.is_dir():
        raise ValueError('vLLM-Ascend model tutorials unavailable; repository access/layout is unresolved')
    found = []
    for path in sorted(base.glob('*.md')):
        if not path.resolve().is_relative_to(root):
            continue
        text = path.read_text(encoding='utf-8')
        file_matches = []
        for block in FENCE.finditer(text):
            body = block['body']
            if not re.search(r'\bvllm\s+serve\b', body):
                continue
            prefix = text[:block.start()]
            label = next((x.strip() for x in reversed(prefix.splitlines()) if x.strip()), '')
            try:
                args, exports = literal_command(body)
                model_arg = args[0] if args and not args[0].startswith('--') else ''
            except ValueError:
                args, exports, model_arg = [], {}, ''
            # A precise variant label or literal model argument establishes identity.
            if not (identity_matches(model, label.rstrip(':')) or identity_matches(model, model_arg)):
                continue
            section = re.split(r'^#{1,3} ', prefix, flags=re.M)[-1]
            tabs = re.findall(r'^\s*===\s*"([^"]+)"', section, re.M)
            tab = tabs[-1] if tabs else ''
            hw_tags = [x for x in ('A2', 'A3', 'A5') if re.search(r'\b' + x + r'\b', tab)]
            reasons = []
            if hw_tags and hw not in [hardware(x) for x in hw_tags]:
                reasons.append('hardware_mismatch')
            if not hw_tags:
                reasons.append('hardware_requires_review')
            if requested_topology == 'pd':
                reasons.append('single_serve_does_not_prove_PD_recipe')
            if not args:
                reasons.append('non_literal_or_multiple_launches')
            line = text.count('\n', 0, block.start()) + 1
            file_matches.append({'source': 'vllm-ascend', 'id': f'ascend:{path.relative_to(root)}:{line}',
                          'file': str(path.relative_to(root)), 'line': line, 'topology': 'union',
                          'compatible': not reasons, 'review': reasons,
                          'args': args, 'exports': exports,
                          'provenance': provenance(root, path)})
        if not file_matches and (identity_matches(model, path.stem) or any(
                identity_matches(model, token) for token in re.findall(r'[A-Za-z0-9][A-Za-z0-9_.-]*', text))):
            file_matches.append({'source': 'vllm-ascend', 'id': 'ascend:' + str(path.relative_to(root)),
                                 'file': str(path.relative_to(root)), 'compatible': False,
                                 'review': ['model_document_found_but_no_exact_convertible_launch'],
                                 'provenance': provenance(root, path)})
        found.extend(file_matches)
    return found


def discover(motor, ascend, model, hw, requested_topology):
    # Missing/unreadable sources are never reported as an exhaustive no-match.
    primary = motor_candidates(motor, model, hw, requested_topology)
    good = [x for x in primary if x['compatible']]
    if good:
        return {'status': 'motor_hit', 'candidates': good, 'rejected': [x for x in primary if not x['compatible']]}
    secondary = ascend_candidates(ascend, model, hw, requested_topology)
    good = [x for x in secondary if x['compatible']]
    status = 'ascend_hit' if good else ('needs_review' if secondary or primary else 'not_found')
    return {'status': status, 'candidates': good, 'rejected': primary + [x for x in secondary if not x['compatible']],
            'message': 'No automatic third-party/Hugging Face fallback. Report missing or incompatible recipes to the user.'}
