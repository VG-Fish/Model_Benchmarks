"""Use the shared eval loop with native llama.cpp tokenization and explicit runtime metadata."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import re
import sys

from sweep import reference_eval, serverstats
from sweep.run_eval import _post_json


def prompt_tokens(base_url: str, model: str, messages: list[dict], extras: dict) -> int | None:
    """Render with llama.cpp's template, then count that exact prompt without another BOS."""
    del model
    root = serverstats.root_url(base_url)
    try:
        rendered = _post_json(root + '/apply-template', {
            'messages': messages, 'chat_template_kwargs': extras['chat_template_kwargs']})
        prompt = rendered['prompt']
        if not isinstance(prompt, str) or not prompt:
            raise ValueError('native template produced an empty prompt')
        tokens = _post_json(root + '/tokenize', {
            'content': prompt, 'add_special': False, 'parse_special': True})['tokens']
        if not isinstance(tokens, list) or not tokens or any(type(t) is not int for t in tokens):
            raise ValueError('native tokenizer returned an invalid token list')
        return len(tokens)
    except Exception as error:  # Match the shared runner's fail-closed context preflight.
        print(f'[gguf_ece2k7] native tokenization failed: {error}', file=sys.stderr)
        return None


def runtime_metadata(path: Path) -> dict:
    runtime = json.loads(path.read_text())
    if runtime.get('engine') != 'llama.cpp':
        raise ValueError('runtime metadata must identify llama.cpp')
    if not re.fullmatch(r'[a-fA-F0-9]{40}', runtime.get('source_commit', '')):
        raise ValueError('runtime metadata requires the actual 40-character source_commit')
    return {
        'runtime': runtime,
        'capacity_comparable': False,
        'memory_comparable': False,
        'runtime_comparison_note': 'Native llama.cpp uses eight slots and token-sized KV allocation, '
                                   'rather than the vLLM fixed 32 GiB KV pool. No capacity comparison.',
        'kv_cache_policy': {'fixed_bytes': None, 'parallel_slots': 8, 'context_per_slot': 16384,
                            'total_context_tokens': 131072, 'type_k': 'f16', 'type_v': 'f16'},
        'prompt_cache_enabled': False,
    }


def main(argv=None) -> int:
    wrapper = argparse.ArgumentParser(add_help=False)
    wrapper.add_argument('--runtime-info', type=Path, required=True)
    known, remaining = wrapper.parse_known_args(argv)
    args = reference_eval.parse_args(remaining)
    if args.concurrency != 8:
        raise ValueError('the native GGUF profile requires concurrency eight')
    metadata = runtime_metadata(known.runtime_info)
    return asyncio.run(reference_eval.run(args, prompt_token_counter=prompt_tokens,
                                          runtime_metadata=metadata))


if __name__ == '__main__':
    raise SystemExit(main())
