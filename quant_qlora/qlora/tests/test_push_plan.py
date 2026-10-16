from pathlib import Path

import pytest

from quant_qlora.push.plan import checkpoint_plan


def plan(option, fmt="bf16", kept=()):
    return checkpoint_plan(option, fmt=fmt, kept=kept, ckpt_root=Path("/scratch/ckpts"),
                           adapter_root=Path("/scratch/adapters"), data_root=Path("/scratch/data"),
                           items="train-items.jsonl", eval_files=["heldout.jsonl"], calib="calib.jsonl")


def command(stage):
    return stage["command"]


def test_distil_and_rank64_are_isolated_ablation_recipes():
    distil = plan("distil")
    train = next(s for s in distil["stages"] if s["name"] == "sft")
    assert "teacher_swift27b.jsonl" in " ".join(command(train))
    assert command(train)[command(train).index("--base-mode") + 1] == "nf4"
    lora = next(s for s in plan("lora64")["stages"] if s["name"] == "sft")
    assert command(lora)[command(lora).index("--base-mode") + 1] == "bf16"
    assert command(lora)[command(lora).index("--rank") + 1] == "64"


def test_max_resamples_preferences_after_sft_and_restores_its_exact_ptq_for_qad():
    result = plan("max", "nvfp4", kept=("distil", "lora64", "pref", "qad"))
    stages = {s["name"]: s for s in result["stages"]}
    assert "ornith9b-bf16-max-sft" in command(stages["preference-samples"])
    assert "teacher_swift27b.jsonl" in " ".join(command(stages["sft"]))
    ptq = command(stages["quantize"])
    qad = command(stages["qad"])
    assert ptq[ptq.index("--save-ptq") + 1] == qad[qad.index("--restore-ptq") + 1]
    assert ptq[ptq.index("--src") + 1] == qad[qad.index("--src") + 1]
    assert result["key"] == "ornith9b-nvfp4-max"
    assert stages["qad"]["conditional"]


def test_qad_is_never_offered_in_bf16_format():
    with pytest.raises(ValueError, match="NVFP4"):
        plan("qad", "bf16")
    with pytest.raises(ValueError, match="NVFP4"):
        plan("max", "bf16", kept=("qad",))
