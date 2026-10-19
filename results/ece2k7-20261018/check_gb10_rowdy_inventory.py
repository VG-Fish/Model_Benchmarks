"""Temporary integration checks for the standalone inventory; no external dependencies."""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).with_name('gb10_rowdy_inventory.py')


def put_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def put_weights(path, tensor='layer.weight', bad_end=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps({tensor: {'dtype': 'F32', 'shape': [1],
                                'data_offsets': [0, 8 if bad_end else 4]}}).encode()
    path.write_bytes(struct.pack('<Q', len(header)) + header + b'\0'*4)


def put_model(path, shard='model.safetensors'):
    put_json(path/'config.json', {'model_type': 'qwen3_5', 'architectures': ['Qwen3_5ForCausalLM'],
                                'text_config': {'mtp_num_hidden_layers': 1},
                                'private_token': 'DO_NOT_PRINT_THIS'})
    put_json(path/'tokenizer.json', {'version': '1.0'})
    put_json(path/'tokenizer_config.json', {'tokenizer_class': 'ExampleTokenizer',
                                          'chat_template': '{{ messages }}'})
    put_weights(path/shard)


def main():
    # Removing the file/header/index checks from the inventory must make these assertions fail.
    assert SCRIPT.is_file(), 'standalone inventory script has not been implemented'
    with tempfile.TemporaryDirectory(prefix='gb10-inventory-test-') as temp:
        root = Path(temp)
        hub = root/'hub'
        complete = hub/'models--example--complete'/'snapshots'/'rev-complete'
        put_model(complete, 'model-00001-of-00001.safetensors')
        put_json(complete/'model.safetensors.index.json', {
            'metadata': {'total_size': 4},
            'weight_map': {'layer.weight': 'model-00001-of-00001.safetensors'}})
        refs = complete.parents[1]/'refs'
        refs.mkdir()
        (refs/'main').write_text('rev-complete')
        missing = hub/'models--example--missing'/'snapshots'/'rev-missing'
        put_model(missing)
        (missing/'model.safetensors').unlink()
        put_json(missing/'model.safetensors.index.json', {
            'weight_map': {'layer.weight': 'missing-shard.safetensors'}})
        stale = root/'built'/'stale'
        put_model(stale, 'model-00001-of-00001.safetensors')
        put_weights(stale/'model.safetensors', 'new.weight')
        put_json(stale/'model.safetensors.index.json', {
            'weight_map': {'layer.weight': 'model-00001-of-00001.safetensors'}})
        put_json(stale/'sweep_meta.json', {'key': 'ornith9b-bf16-qlora', 'train': 'qlora'})
        metadata = hub/'models--example--metadata'/'snapshots'/'rev-metadata'
        put_json(metadata/'config.json', {'model_type': 'qwen3_5'})
        adapter = root/'built'/'adapter'
        put_json(adapter/'adapter_config.json', {'peft_type': 'LORA', 'r': 16,
                                               'base_model_name_or_path': 'example/complete'})
        put_weights(adapter/'adapter_model.safetensors', 'base_model.model.layer.lora_A.weight')
        broken = hub/'models--example--broken-link'/'snapshots'/'rev-broken'
        put_model(broken)
        (broken/'model.safetensors').unlink()
        (broken/'model.safetensors').symlink_to(root/'absent-blob')
        bounds = root/'built'/'bad-bounds'
        put_model(bounds)
        put_weights(bounds/'model.safetensors', bad_end=True)
        result = subprocess.run([sys.executable, str(SCRIPT), '--hub', str(hub),
                                 '--root', str(root/'built'), '--repo', str(root/'repo')],
                                text=True, capture_output=True, check=True)
        assert 'DO_NOT_PRINT_THIS' not in result.stdout
        data = json.loads(result.stdout)
        assert data['structural_only'] is True
        entries = {Path(x['path']).name: x for x in data['checkpoints']}
        assert entries['rev-complete']['status'] == 'structurally_complete', entries['rev-complete']
        assert entries['rev-complete']['hf_refs'] == ['main']
        assert entries['rev-complete']['tensor_count'] == 1
        assert entries['rev-complete']['model_config']['mtp_num_hidden_layers'] == 1
        assert entries['rev-missing']['status'] == 'incomplete'
        assert any('missing-shard.safetensors' in e for e in entries['rev-missing']['errors'])
        assert entries['stale']['status'] == 'needs_review', entries['stale']
        assert any('unreferenced' in w for w in entries['stale']['warnings'])
        assert entries['stale']['sweep_metadata']['key'] == 'ornith9b-bf16-qlora'
        assert entries['rev-metadata']['status'] == 'incomplete'
        assert entries['adapter']['kind'] == 'adapter'
        assert entries['adapter']['status'] == 'structurally_complete', entries['adapter']
        assert entries['adapter']['adapter_config']['base_model_name_or_path'] == 'example/complete'
        assert entries['rev-broken']['status'] == 'incomplete'
        assert any('missing' in e.lower() or 'broken' in e.lower() for e in entries['rev-broken']['errors'])
        assert entries['bad-bounds']['status'] == 'incomplete'
        assert len(data['checkpoints']) == 7, entries.keys()
        print('PASS: complete indexed model, missing indexed shard, stale unreferenced weights, '
              'metadata-only snapshot, adapter, broken link, invalid header bounds; private key omitted')


if __name__ == '__main__':
    main()
