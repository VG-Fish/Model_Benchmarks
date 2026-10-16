import json

import pytest

from quant_qlora.nvfp4 import quantize


def test_quantization_calibration_refuses_an_empty_dataset(tmp_path):
    p = tmp_path / "calib.jsonl"
    p.write_text("")
    with pytest.raises(ValueError, match="calibration"):
        quantize.load_calib(str(p), 512)


def test_calibration_uses_available_samples_when_one_half_is_small(tmp_path):
    p = tmp_path / "calib.jsonl"
    p.write_text("".join(json.dumps({"thinking": True, "text": str(i)}) + "\n" for i in range(8)))
    assert len(quantize.load_calib(str(p), 8)) == 8


def test_failed_checkpoint_integrity_cannot_be_published():
    with pytest.raises(ValueError, match="MTP"):
        quantize.require_integrity({"mtp_bit_exact": False, "n_missing_source_tensors": 0})
    with pytest.raises(ValueError, match="missing"):
        quantize.require_integrity({"mtp_bit_exact": True, "n_missing_source_tensors": 1})


def test_qad_moves_quantized_weights_toward_frozen_teacher_only():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from quant_qlora.nvfp4.qad import train_quantized_student

    class Tiny(torch.nn.Module):
        def __init__(self, scale):
            super().__init__()
            self.embed = torch.nn.Embedding(3, 3)
            self.linear = torch.nn.Linear(3, 3, bias=False)
            self.linear.weight_quantizer = SimpleNamespace(is_enabled=True)
            with torch.no_grad():
                self.embed.weight.copy_(torch.eye(3))
                self.linear.weight.copy_(torch.eye(3) * scale)

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(logits=self.linear(self.embed(input_ids)))

    teacher, student = Tiny(3.0), Tiny(0.5)
    before = student.embed.weight.detach().clone()
    target = teacher.linear.weight.detach().clone()
    result = train_quantized_student(student, teacher, [[0, 1, 2, 0]], epochs=12, lr=0.1, chunk_tokens=2)
    assert result["losses"][-1] < result["losses"][0] / 2
    assert torch.equal(student.embed.weight, before)
    assert torch.equal(teacher.linear.weight, target)
    assert not teacher.linear.weight.requires_grad
    assert not torch.equal(student.linear.weight, torch.eye(3) * 0.5)
