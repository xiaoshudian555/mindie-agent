# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compose explicit feature requests without owning a service lifecycle."""
from copy import deepcopy
from pathlib import Path
import re

from recipe_sources import engine_sections, load, norm, provenance, topology


def registry(directory):
    result = {}
    for path in sorted(directory.glob('*.json')):
        spec = load(path)
        for name in [spec['id'], *spec.get('aliases', [])]:
            key = norm(name)
            if key in result and result[key]['id'] != spec['id']:
                raise ValueError('conflicting feature aliases')
            result[key] = spec
    return result


def flag(engine, key, value):
    # Avoid parallel hyphen/underscore spellings with conflicting values.
    for old in list(engine):
        if old.replace('_', '-') == key.replace('_', '-'):
            del engine[old]
    engine[key] = value


def apply_features(config, motor, directory, enable, disable, options):
    specs = registry(directory)
    selected = {}
    for state, names in ((True, enable), (False, disable)):
        for name in names:
            spec = specs.get(norm(name))
            if not spec:
                raise ValueError(f'Unknown feature {name}; inspect current Motor support before adding a mapping')
            if spec['id'] in selected and selected[spec['id']][0] != state:
                raise ValueError('same feature both enabled and disabled')
            selected[spec['id']] = (state, spec)
    reports, staged = [], {}
    for feature, (state, spec) in selected.items():
        evidence = []
        for relative in spec['evidence']:
            path = motor / relative
            if not path.is_file() or not path.resolve().is_relative_to(motor):
                raise ValueError(f'{feature} capability evidence unavailable: {relative}')
            evidence.append(provenance(motor, path))
        sections = engine_sections(config)
        if not sections or any(x.get('engine_type') != 'vllm' for x in sections.values()):
            raise ValueError(f'{feature} requires a verified vllm engine configuration')
        if spec['handler'] == 'engine_flag':
            for section in sections.values():
                engine = section['engine_config']
                for key in list(engine):
                    if key.replace('_', '-') in (spec['key'], spec['opposite']):
                        del engine[key]
                flag(engine, spec['key'] if state else spec['opposite'], True)
        elif spec['handler'] == 'mmc':
            staged.update(mmc(config, motor, spec, state, options.get('mmc', {})))
        else:
            raise ValueError(f'Unsupported declarative feature handler: {spec["handler"]}')
        reports.append({'id': feature, 'enabled': state, 'evidence': evidence,
                        'runtime_checks': spec['runtime_checks'] if state else []})
    if set(options) - set(selected):
        raise ValueError('options provided for an unselected feature')
    return reports, staged


def mmc(config, motor, spec, enabled, options):
    if set(options) - {'local_service_mode', 'dram_size', 'protocol'}:
        raise ValueError('unknown MMC option')
    if topology(config) != 'pd' or not all(k in config for k in ('motor_engine_prefill_config', 'motor_engine_decode_config')):
        raise ValueError('MMC mapping requires a current native P/D recipe; do not fabricate PD from single-serve')
    store = config.get('kv_cache_store_config', {})
    if store and store.get('backend', 'memcache') != 'memcache':
        raise ValueError('MMC conflicts with existing non-MemCache backend; do not silently replace it')
    hw = config['motor_deploy_config']['hardware_type']
    mode = options.get('local_service_mode', store.get('local_service_mode', spec['default_mode']))
    if enabled and mode not in spec['hardware_modes'].get(hw, []):
        raise ValueError('MMC local_service_mode is incompatible or hardware is unverified')
    for key, section in engine_sections(config).items():
        engine = section['engine_config']
        # Both spellings occur in native recipes; reject ambiguity.
        transfers = [k for k in engine if k.replace('-', '_') == 'kv_transfer_config']
        if len(transfers) != 1:
            raise ValueError('MMC needs one established native KV transfer configuration per role')
        transfer_key = transfers[0]
        transfer = deepcopy(engine[transfer_key])
        role = 'kv_producer' if key == 'motor_engine_prefill_config' else 'kv_consumer'
        if transfer.get('kv_role') != role:
            raise ValueError('native transfer role does not match P/D role')
        multi = transfer.get('kv_connector') == 'MultiConnector'
        connectors = transfer.get('kv_connector_extra_config', {}).get('connectors') if multi else [transfer]
        if not isinstance(connectors, list) or not connectors:
            raise ValueError('invalid native connector chain')
        pools = [x for x in connectors if x.get('kv_connector') == 'AscendStoreConnector']
        if any(x.get('kv_connector_extra_config', {}).get('backend') != 'memcache' for x in pools):
            raise ValueError('MMC conflicts with existing store connector backend')
        remaining = [x for x in connectors if x not in pools]
        if len(remaining) != 1 or remaining[0].get('kv_connector') not in (
                'MooncakeConnectorV1', 'MooncakeConnectorV2', 'MooncakeHybridConnector'):
            raise ValueError('unsupported transfer chain; inspect rather than rewrite it')
        if enabled:
            if len(pools) > 1:
                raise ValueError('duplicate store connectors')
            pool = pools[0] if pools else {'kv_connector': 'AscendStoreConnector', 'kv_role': role,
                                         'kv_connector_extra_config': {'backend': 'memcache'}}
            if pool.get('kv_role') != role:
                raise ValueError('store connector role mismatch')
            if not multi:
                transfer = {'kv_connector': 'MultiConnector', 'kv_role': role, 'kv_connector_extra_config': {}}
            transfer['kv_connector_extra_config']['connectors'] = [remaining[0], pool]
            engine[transfer_key] = transfer
        elif pools:
            if set(transfer) - {'kv_connector', 'kv_role', 'kv_connector_extra_config'} or set(transfer['kv_connector_extra_config']) - {'connectors'}:
                raise ValueError('cannot unwrap custom MultiConnector without losing semantics')
            engine[transfer_key] = remaining[0]
    if not enabled:
        config.pop('kv_cache_store_config', None)
        return {}
    config['kv_cache_store_config'] = dict(store, backend='memcache', local_service_mode=mode)
    # Conf files are staged only when allocation/protocol choices have been supplied.
    # Native deployment does not automatically consume this new output subdirectory.
    if not options.get('dram_size') or not options.get('protocol'):
        return {}
    if not re.fullmatch(r'[1-9][0-9]*(?:MB|GB)', options['dram_size']):
        raise ValueError('dram_size must be an explicit positive MB/GB allocation')
    if options['protocol'] not in spec['protocols'][hw]:
        raise ValueError('MMC protocol incompatible with mapped hardware; verify installed backend support')
    files = {}
    for filename in ('mmc-local-inprocess.conf', 'mmc-local-standalone.conf'):
        relative = 'examples/deployer/startup/roles/kv_store_backends/memcache/' + filename
        text = (motor / relative).read_text()
        for line in text.splitlines():
            if line.startswith('ock.mmc.local_service.storage.enabled') and line.partition('=')[2].strip() != 'false':
                raise ValueError('MMC template enables storage; SSD provisioning is outside this mapping')
            if line.startswith('ock.mmc.local_service.ubsio.disk.path') and line.partition('=')[2].strip():
                raise ValueError('MMC template selects a block device; inspect before composing')
        size = options['dram_size'] if ((mode == 'standalone') == ('standalone' in filename)) else '0GB'
        for key, value in [('protocol', options['protocol']), ('dram.size', size)]:
            text, count = re.subn(r'(?m)^ock\.mmc\.local_service\.' + re.escape(key) + r'\s*=.*$',
                                 'ock.mmc.local_service.' + key + ' = ' + value, text)
            if count != 1:
                raise ValueError('MMC conf key missing or duplicated; mapping needs version review')
        files['mmc/' + filename] = {'content': text, 'native_destination': relative}
    return files
