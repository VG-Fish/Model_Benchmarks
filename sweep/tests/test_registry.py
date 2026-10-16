import json

import pytest

from sweep import registry as R
from sweep.serve import serve_args, speculative_config


def test_core_grid_counts():
    keys = R.core_checkpoint_keys()
    assert len(keys) == 9 and len(set(keys)) == 9
    assert "q36a3b-nvfp4-base" in keys and "q36a3b-nvfp4-qlora" not in keys
    assert len(R.launch_groups()) == 36
    ids = R.core_configs()
    assert len(ids) == 144 and len(set(ids)) == 144
    for cid in ids:
        p = R.parse_config_id(cid)
        assert R.config_id(p["ckpt_key"], p["level"], p["k"], p["option"]) == cid
    assert sum(cid.startswith("q36a3b") for cid in ids) == 16


def test_config_id_round_trip_with_option_and_suffix():
    cid = R.config_id("swift27b-nvfp4-base-ukisai", "high", 2, "tools")
    assert cid == "swift27b-nvfp4-base-ukisai.high.mtp2.tools"
    p = R.parse_config_id(cid)
    assert p["model"] == "swift27b" and p["fmt"] == "nvfp4" and p["train"] == "base"
    assert p["suffix"] == "ukisai" and p["k"] == 2 and p["option"] == "tools"
    assert R.parse_config_id("ornith9b-bf16-base.off.mtp0")["option"] is None


@pytest.mark.parametrize("bad", ["ornith9b-bf16-base.xhigh.mtp0", "ornith9b-bf16-base.low.mtp4",
                                 "ornith9b-fp8-base.low.mtp0", "llama-bf16-base.low.mtp0",
                                 "ornith9b-bf16-base.low.mtp1.bo5", "ornith9b-bf16-foo.low.mtp1"])
def test_bad_config_ids(bad):
    with pytest.raises(ValueError):
        R.parse_config_id(bad)


def test_discovery(tmp_path):
    good = tmp_path / "ornith9b-nvfp4-qlora"
    good.mkdir()
    (good / "sweep_meta.json").write_text(json.dumps({"key": "ornith9b-nvfp4-qlora", "model": "ornith9b",
                                                      "fmt": "nvfp4", "train": "qlora", "mtp_layers": 1}))
    (good / "model.safetensors").write_bytes(b"")
    empty = tmp_path / "swift27b-nvfp4-base"
    empty.mkdir()
    (empty / "sweep_meta.json").write_text("{}")
    bad = tmp_path / "notamodel"
    bad.mkdir()
    (bad / "sweep_meta.json").write_text("{}")
    found = R.discover(tmp_path)
    assert set(found) == {"ornith9b-nvfp4-qlora", "swift27b-nvfp4-base"}
    assert found["ornith9b-nvfp4-qlora"].exists and found["ornith9b-nvfp4-qlora"].path == str(good)
    assert not found["swift27b-nvfp4-base"].exists     # no weights yet
    allck = R.checkpoints(tmp_path)
    assert allck["ornith9b-bf16-base"].path == "ukisai/Swift-1.5-Ornith-9B"
    assert R.resolve("ornith9b-nvfp4-qlora", tmp_path).source == "built"
    missing = R.resolve("swift27b-bf16-qlora", tmp_path)
    assert not missing.exists and missing.path.endswith("swift27b-bf16-qlora")


def test_serve_args():
    a0 = serve_args("ornith9b-bf16-base", 0, 20001)
    assert a0[0] == "ukisai/Swift-1.5-Ornith-9B"
    assert "--speculative-config" not in a0 and "--enable-auto-tool-choice" not in a0
    assert a0[a0.index("--gpu-memory-utilization") + 1] == "0.85"
    low = serve_args("ornith9b-bf16-base", 0, 1, gpu_util=0.62)
    assert low[low.index("--gpu-memory-utilization") + 1] == "0.62"
    hi = serve_args("ornith9b-bf16-base", 0, 1, gpu_util=0.95)      # never above 0.85
    assert hi[hi.index("--gpu-memory-utilization") + 1] == "0.85"
    for flag in ("--no-enable-prefix-caching", "--language-model-only", "--kv-cache-memory-bytes",
                 "--reasoning-parser", "--max-model-len"):
        assert flag in a0
    assert a0[a0.index("--served-model-name") + 1] == "ornith9b-bf16-base"
    a2 = serve_args("ornith9b-bf16-base", 2, 20001, tools=True, extra="--enforce-eager")
    spec = json.loads(a2[a2.index("--speculative-config") + 1])
    assert spec == {"method": "mtp", "num_speculative_tokens": 2}
    assert "--enable-auto-tool-choice" in a2 and a2[a2.index("--tool-call-parser") + 1] == "qwen3_coder"
    a3 = serve_args("ornith9b-bf16-base", 0, 1, tools=True, tool_parser="qwen3_xml")
    assert a3[a3.index("--tool-call-parser") + 1] == "qwen3_xml"
    assert a2[-1] == "--enforce-eager"
    s27 = serve_args("swift27b-bf16-base", 1, 1, tools=True)
    assert s27[s27.index("--tool-call-parser") + 1] == "qwen3_coder"
    assert speculative_config(0) is None
    with pytest.raises(ValueError):
        speculative_config(5)
