"""Exercise native llama.cpp tokenization rather than assuming the vLLM schema."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


@pytest.fixture
def llama_http():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            seen.append((self.path, body))
            if self.path == '/apply-template':
                assert body['messages'] == [{'role': 'user', 'content': 'Calculate the current.'}]
                response = {'prompt': '<bos><start_of_turn>user\nCalculate the current.<end_of_turn>\n<start_of_turn>model\n'}
            elif self.path == '/tokenize':
                assert body['content'].startswith('<bos>')
                assert body['add_special'] is False
                assert body['parse_special'] is True
                response = {'tokens': [2, 105, 7, 80, 91, 107]}
            else:
                self.send_error(404)
                return
            raw = json.dumps(response).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f'http://127.0.0.1:{server.server_port}/v1', seen
    server.shutdown()
    thread.join()
    server.server_close()


def test_counts_rendered_llama_prompt_without_adding_a_second_bos(llama_http):
    from sweep.gguf_ece2k7 import prompt_tokens

    base_url, seen = llama_http
    count = prompt_tokens(base_url, 'gemma-gguf',
                          [{'role': 'user', 'content': 'Calculate the current.'}],
                          {'chat_template_kwargs': {'enable_thinking': False}})
    assert count == 6
    assert [path for path, _ in seen] == ['/apply-template', '/tokenize']


def test_failed_native_tokenization_cannot_pass_context_preflight(llama_http):
    from sweep.gguf_ece2k7 import prompt_tokens
    from sweep.run_eval import completion_limit

    base_url, _ = llama_http
    count = prompt_tokens(base_url + '/absent', 'gemma-gguf', [],
                          {'chat_template_kwargs': {'enable_thinking': False}})
    assert count is None
    with pytest.raises(ValueError, match='cannot measure prompt context'):
        completion_limit(count, 16384, 2048)


def test_runtime_metadata_excludes_different_kv_policy_from_capacity_comparison(tmp_path):
    from sweep.gguf_ece2k7 import runtime_metadata

    info = tmp_path/'runtime.json'
    info.write_text(json.dumps({'engine': 'llama.cpp', 'source_commit': 'a'*40,
                                'cuda_arch': 121, 'build_parallelism': 6,
                                'binary': '/scratch/isolated/llama-server'}))
    meta = runtime_metadata(info)
    assert meta['runtime']['engine'] == 'llama.cpp'
    assert meta['runtime']['source_commit'] == 'a'*40
    assert meta['capacity_comparable'] is False
    assert meta['memory_comparable'] is False
    assert meta['kv_cache_policy']['fixed_bytes'] is None
    assert meta['kv_cache_policy']['parallel_slots'] == 8
    assert meta['kv_cache_policy']['context_per_slot'] == 16384


def test_runtime_metadata_requires_actual_built_source_identity(tmp_path):
    from sweep.gguf_ece2k7 import runtime_metadata

    info = tmp_path/'runtime.json'
    info.write_text(json.dumps({'engine': 'llama.cpp'}))
    with pytest.raises(ValueError, match='source_commit'):
        runtime_metadata(info)
