#!/usr/bin/env python3
"""Read-only model inventory using Python's standard library.

Reads selected JSON metadata and safetensors headers, never tensor payloads, pickle,
credentials, or full-file hashes. No downloads, model imports, GPU work, or writes.
Structural completeness does not certify model compatibility or benchmark gates.

  python3 gb10_rowdy_inventory.py > inventory.json
  python3 gb10_rowdy_inventory.py --hub /path/to/hub --root /path/to/ckpts --repo /path/to/repo

Repeated --hub and --root arguments replace their respective defaults.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import struct

MAX_JSON_BYTES = 8 << 20
MAX_HEADER_BYTES = 64 << 20
SENTINELS = {'config.json', 'adapter_config.json', 'sweep_meta.json', 'merge_info.json',
             'model.safetensors.index.json', 'adapter_model.safetensors.index.json',
             'pytorch_model.bin.index.json'}
MODEL_FIELDS = ('model_type', 'architectures', 'torch_dtype', 'dtype', 'hidden_size',
                'num_hidden_layers', 'max_position_embeddings', 'vocab_size',
                'mtp_num_hidden_layers', 'num_nextn_predict_layers', 'n_predict',
                'num_experts', 'num_local_experts', 'num_experts_per_tok',
                'bos_token_id', 'eos_token_id', 'tie_word_embeddings')
QUANT_FIELDS = ('quant_method', 'format', 'quant_algo', 'weight_block_size', 'group_size',
                'bits', 'activation_scheme', 'kv_cache_scheme', 'kv_cache_quant_algo',
                'ignore', 'exclude_modules')
SWEEP_FIELDS = ('key', 'model', 'fmt', 'train', 'source', 'mtp_layers', 'created', 'notes')
ADAPTER_FIELDS = ('peft_type', 'base_model_name_or_path', 'revision', 'r', 'lora_alpha',
                  'use_rslora', 'use_dora', 'bias', 'target_modules', 'task_type')


def select(data, fields):
    return {k: data[k] for k in fields if k in data}


def lexical_path(path):
    # Preserve aliases and HF snapshot identity instead of resolving to blob paths.
    return Path(os.path.abspath(Path(path).expanduser()))


def bounded_json(path):
    size = path.stat().st_size
    if size > MAX_JSON_BYTES:
        raise ValueError(f'metadata exceeds {MAX_JSON_BYTES} byte limit')
    with path.open('rb') as handle:
        raw = handle.read(MAX_JSON_BYTES + 1)
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError('metadata grew beyond size limit while reading')
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError('expected JSON object')
    return value


def safetensors_header(path):
    size = path.stat().st_size
    with path.open('rb') as handle:
        raw = handle.read(8)
        if len(raw) != 8:
            raise ValueError('missing safetensors header length')
        length = struct.unpack('<Q', raw)[0]
        if length > MAX_HEADER_BYTES or length > size - 8:
            raise ValueError('invalid or oversized safetensors header')
        encoded = handle.read(length)
        if len(encoded) != length:
            raise ValueError('truncated safetensors header')
    header = json.loads(encoded)
    if not isinstance(header, dict):
        raise ValueError('safetensors header is not an object')
    header.pop('__metadata__', None)
    payload_bytes = size - 8 - length
    ranges = []
    dtypes = Counter()
    for name, entry in header.items():
        if not isinstance(entry, dict):
            raise ValueError(f'invalid tensor metadata: {name}')
        offsets = entry.get('data_offsets')
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(x) is not int for x in offsets)):
            raise ValueError(f'invalid tensor offsets: {name}')
        start, end = offsets
        if not 0 <= start <= end <= payload_bytes:
            raise ValueError(f'tensor byte range outside file: {name}')
        shape = entry.get('shape')
        if not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
            raise ValueError(f'invalid tensor shape: {name}')
        if not isinstance(entry.get('dtype'), str):
            raise ValueError(f'missing tensor dtype: {name}')
        if end > start:
            ranges.append((start, end))
        dtypes[entry['dtype']] += 1
    cursor = 0
    for start, end in sorted(ranges):
        if start != cursor:
            raise ValueError('tensor ranges overlap or leave unindexed bytes')
        cursor = end
    if cursor != payload_bytes:
        raise ValueError('tensor ranges do not cover file payload')
    return {'tensor_names': set(header), 'dtypes': dict(dtypes),
            'header_bytes': length + 8, 'file_bytes': size}


def discover(hubs, roots):
    candidates = {}
    scans = []
    for hub in hubs:
        scans.append({'kind': 'hf_hub', 'path': str(hub), 'exists': hub.is_dir()})
        if not hub.is_dir():
            continue
        for repo in sorted(hub.glob('models--*')):
            refs = {}
            if (repo/'refs').is_dir():
                for ref in sorted((repo/'refs').rglob('*')):
                    if ref.is_file():
                        try:
                            if ref.stat().st_size <= 1024:
                                refs[str(ref.relative_to(repo/'refs'))] = ref.read_text().strip()
                        except OSError:
                            pass
            snapshots = repo/'snapshots'
            for snapshot in sorted(snapshots.glob('*')):
                if snapshot.is_dir():
                    candidates[str(snapshot)] = {
                        'origin': 'hf_snapshot', 'hf_repo': repo.name[8:].replace('--', '/'),
                        'hf_revision': snapshot.name,
                        'hf_refs': sorted(k for k, value in refs.items() if value == snapshot.name)}
    for root in roots:
        scan = {'kind': 'local_root', 'path': str(root), 'exists': root.is_dir(), 'errors': []}
        scans.append(scan)
        if not root.is_dir():
            continue
        def on_error(error):
            scan['errors'].append(str(error))
        for directory, dirs, files in os.walk(root, followlinks=False, onerror=on_error):
            dirs[:] = sorted(d for d in dirs if d not in {'.git', '__pycache__'})
            if (SENTINELS.intersection(files)
                    or any(n.endswith('.safetensors') or n.endswith('.gguf')
                           or n.startswith('pytorch_model') and n.endswith('.bin') for n in files)):
                candidates.setdefault(str(Path(directory)), {'origin': 'local'})
    return candidates, scans


def inspect(path, origin):
    out = {**origin, 'path': str(path), 'structural_only': True, 'errors': [], 'warnings': []}
    errors, warnings = out['errors'], out['warnings']
    metadata = {}
    for name in ('config.json', 'adapter_config.json', 'sweep_meta.json', 'merge_info.json',
                 'tokenizer_config.json', 'hf_quant_config.json'):
        p = path/name
        if not p.exists() and not p.is_symlink():
            continue
        try:
            metadata[name] = bounded_json(p)
        except (OSError, ValueError, UnicodeError) as error:
            errors.append(f'{name}: {error}')
    adapter = 'adapter_config.json' in metadata or (path/'adapter_config.json').is_symlink()
    out['kind'] = 'adapter' if adapter else 'model'
    if adapter:
        out['adapter_config'] = select(metadata.get('adapter_config.json', {}), ADAPTER_FIELDS)
        out['requires_base_model'] = True
        if not out['adapter_config'].get('base_model_name_or_path'):
            warnings.append('adapter has no declared base model; compatibility needs inspection')
    else:
        if 'config.json' not in metadata:
            errors.append('missing or unreadable config.json')
        cfg = metadata.get('config.json', {})
        text = cfg.get('text_config')
        out['model_config'] = select(cfg, MODEL_FIELDS)
        if isinstance(text, dict):
            out['model_config'].update(select(text, MODEL_FIELDS))
        for label, quant in (('quantization_config', cfg.get('quantization_config')),
                             ('hf_quant_config', metadata.get('hf_quant_config.json'))):
            if isinstance(quant, dict):
                out[label] = select(quant, QUANT_FIELDS)
                if isinstance(quant.get('quantization'), dict):
                    out[label]['quantization'] = select(quant['quantization'], QUANT_FIELDS)
        if not out['model_config'].get('architectures'):
            warnings.append('config does not declare architectures; serving capability unverified')
    if 'sweep_meta.json' in metadata:
        out['sweep_metadata'] = select(metadata['sweep_meta.json'], SWEEP_FIELDS)
    if 'merge_info.json' in metadata:
        out['merge_metadata'] = select(metadata['merge_info.json'], (
            'base', 'adapter', 'out', 'n_tensors', 'n_mtp_tensors', 'mtp_layers', 'lora_modules',
            'use_rslora', 'total_s', 'out_bytes'))
        warnings.append('merge provenance exists; merge correctness and gates are not validated')

    tokenizer_config = metadata.get('tokenizer_config.json', {})
    out['tokenizer_metadata'] = select(tokenizer_config, (
        'tokenizer_class', 'model_max_length', 'padding_side', 'truncation_side',
        'add_bos_token', 'add_eos_token'))
    assets = []
    for p in sorted(path.iterdir()):
        if (p.name in {'tokenizer.json', 'tokenizer.model', 'spiece.model', 'vocab.json', 'merges.txt',
                       'vocab.txt', 'tokenizer_config.json', 'special_tokens_map.json'}
                or 'chat_template' in p.name):
            item = {'name': p.name, 'exists': p.is_file(), 'symlink': p.is_symlink()}
            if p.is_file():
                item['bytes'] = p.stat().st_size
            else:
                errors.append(f'tokenizer/template asset missing or broken: {p.name}')
            assets.append(item)
    out['tokenizer_assets'] = assets
    out['chat_template_present'] = bool(tokenizer_config.get('chat_template')) or any(
        'chat_template' in asset['name'] and asset['exists'] for asset in assets)
    if not adapter:
        present = {asset['name'] for asset in assets if asset['exists']}
        has_tokenizer = bool(present.intersection({'tokenizer.json', 'tokenizer.model', 'spiece.model',
                                                  'vocab.txt'})) or {'vocab.json', 'merges.txt'} <= present
        if not has_tokenizer:
            errors.append('no tokenizer vocabulary/model assets found')
        if not out['chat_template_present']:
            warnings.append('chat template not found; may require an explicit serving template')

    indexes = [name for name in ('model.safetensors.index.json', 'adapter_model.safetensors.index.json')
               if (path/name).exists() or (path/name).is_symlink()]
    weight_map = None
    if len(indexes) > 1:
        warnings.append('multiple safetensors indexes present; loader selection needs review')
    if indexes:
        out['weight_index'] = indexes[0]
        try:
            index = bounded_json(path/indexes[0])
            weight_map = index.get('weight_map')
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError('missing or empty weight_map')
            for tensor, name in weight_map.items():
                relative = Path(name) if isinstance(name, str) else Path('/')
                if (not isinstance(tensor, str) or not isinstance(name, str) or relative.is_absolute()
                        or '..' in relative.parts or not name.endswith('.safetensors')):
                    raise ValueError('invalid tensor name or unsafe/non-safetensors shard path')
            files = sorted(set(weight_map.values()))
        except (OSError, ValueError, UnicodeError, TypeError) as error:
            errors.append(f'{indexes[0]}: {error}')
            weight_map, files = None, []
    else:
        pattern = 'adapter_model*.safetensors' if adapter else '*.safetensors'
        files = sorted(p.name for p in path.glob(pattern))
        if len(files) > 1:
            warnings.append('multiple unindexed safetensors; architecture-specific loader must be checked')
    all_safetensors = {p.name for p in path.glob('*.safetensors')}
    orphans = sorted(all_safetensors - set(files))
    if orphans:
        warnings.append('unreferenced safetensors artifacts: ' + ', '.join(orphans))
    out['unreferenced_safetensors'] = orphans
    seen, dtypes, file_rows = {}, Counter(), []
    for name in files:
        p = path/name
        row = {'name': name, 'exists': p.is_file(), 'symlink': p.is_symlink()}
        try:
            if not p.is_file():
                raise ValueError('missing shard or broken symlink target')
            header = safetensors_header(p)
            row.update({k: header[k] for k in ('file_bytes', 'header_bytes')})
            row['tensor_count'] = len(header['tensor_names'])
            for tensor in header['tensor_names']:
                if tensor in seen:
                    errors.append(f'duplicate tensor across shards: {tensor}')
                seen[tensor] = name
            dtypes.update(header['dtypes'])
        except (OSError, ValueError, UnicodeError, KeyError, TypeError) as error:
            row['error'] = str(error)
            errors.append(f'{name}: {error}')
        file_rows.append(row)
    if not files:
        errors.append('no safetensors weights found')
    if weight_map is not None and seen != weight_map:
        missing = set(weight_map) - set(seen)
        extra = set(seen) - set(weight_map)
        wrong = sum(seen.get(key) != value for key, value in weight_map.items() if key in seen)
        errors.append(f'index/header tensor map differs: missing={len(missing)}, extra={len(extra)}, '
                      f'wrong_shard={wrong}')
    alternatives = sorted(p.name for p in path.iterdir()
                          if p.name.endswith('.gguf') or p.name.startswith('pytorch_model')
                          and (p.name.endswith('.bin') or p.name.endswith('.index.json')))
    out['other_weight_artifacts'] = alternatives
    if alternatives:
        warnings.append('non-safetensors weight artifacts found; not opened or structurally validated')
    out.update(weight_files=file_rows, tensor_count=len(seen), tensor_dtypes=dict(dtypes),
               mtp_tensor_count=sum(key.startswith('mtp.') for key in seen),
               weight_bytes=sum(row.get('file_bytes', 0) for row in file_rows))
    out['weight_gib'] = round(out['weight_bytes'] / 2**30, 4)
    out['status'] = 'incomplete' if errors else 'needs_review' if warnings else 'structurally_complete'
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hub', action='append', help='HF hub root; repeat to replace default cache')
    parser.add_argument('--root', action='append', help='local checkpoint/adapter search root; repeat to replace defaults')
    parser.add_argument('--repo', default=str(Path.cwd()), help='repository root, default cwd')
    args = parser.parse_args()
    repo = lexical_path(args.repo)
    default_hub = os.environ.get('HF_HUB_CACHE') or str(
        Path(os.environ.get('HF_HOME', str(Path.home()/'.cache/huggingface')))/'hub')
    hubs = list(dict.fromkeys(lexical_path(path) for path in (args.hub or [default_hub])))
    default_roots = [Path('/scratch/rowdy/gopal21/gb10_sweep/ckpts'),
                     Path('/scratch/rowdy/gopal21/gb10_sweep/adapters'),
                     Path.home()/'.cache/task4_reshard', Path.home()/'.cache/task4_merged',
                     Path.home()/'.cache/task4_adapters', repo/'quant_qlora/qlora/outputs']
    roots = list(dict.fromkeys(lexical_path(path) for path in (args.root or default_roots)))
    candidates, scans = discover(hubs, roots)
    checkpoints = []
    for name, origin in sorted(candidates.items()):
        try:
            checkpoints.append(inspect(Path(name), origin))
        except (OSError, ValueError, TypeError) as error:
            checkpoints.append({**origin, 'path': name, 'structural_only': True,
                                'status': 'incomplete', 'errors': [str(error)], 'warnings': []})
    report = {'schema_version': 1, 'structural_only': True,
              'generated_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
              'repo': str(repo), 'scan_roots': scans,
              'limitations': ['Only JSON metadata and safetensors headers were read; tensor payloads were not read.',
                              'No cryptographic hashes, model loading, architecture compatibility, inference, or gates validated.',
                              'Adapters require a compatible base; reshard/merged aliases are not automatically deduplicated.',
                              'Missing/broken shards are errors; orphan and unindexed layouts require review.',
                              'A structurally_complete result does not certify that this is a runnable chat model.'],
              'status_counts': dict(Counter(row['status'] for row in checkpoints)),
              'checkpoints': checkpoints}
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
