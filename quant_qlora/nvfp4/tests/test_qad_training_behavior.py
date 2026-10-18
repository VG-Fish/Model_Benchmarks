"""CPU distillation exercises real autograd, optimizer steps and admission boundaries."""
import copy
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from quant_qlora.nvfp4.qad import load_sequences, train_quantized_student


class Quantizer(torch.nn.Module):
    def __init__(self, enabled):
        super().__init__()
        self.is_enabled = enabled
        self.scale = torch.nn.Parameter(torch.tensor(1.0))


class QuantLinear(torch.nn.Linear):
    def __init__(self, scale, enabled):
        super().__init__(3, 3)
        self.weight_quantizer = Quantizer(enabled)
        with torch.no_grad():
            self.weight.copy_(torch.eye(3) * scale)
            self.bias.zero_()

    def forward(self, value):
        return torch.nn.functional.linear(value, self.weight * self.weight_quantizer.scale, self.bias)


class TinyStudent(torch.nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.embedding = torch.nn.Embedding(3, 3)
        self.active = QuantLinear(scale, enabled=True)
        self.excluded = QuantLinear(0.25, enabled=False)
        with torch.no_grad():
            self.embedding.weight.copy_(torch.eye(3))

    def forward(self, input_ids, **kwargs):
        value = self.embedding(input_ids)
        return SimpleNamespace(logits=self.active(value) + self.excluded(value))


def test_qad_chunk_boundaries_preserve_kl_objective_and_optimizer_update():
    teacher, chunked = TinyStudent(2.0), TinyStudent(0.5)
    full = copy.deepcopy(chunked)
    # Four predicted positions leave a one-position tail in the chunked calculation.
    sequences = [[0, 1, 2, 0, 2]]
    a = train_quantized_student(chunked, teacher, sequences, max_steps=1, chunk_tokens=3, lr=0.01)
    b = train_quantized_student(full, teacher, sequences, max_steps=1, chunk_tokens=4, lr=0.01)
    # Independently derived KL(softmax([2.25,0,0]) || softmax([.75,0,0])).
    assert a["losses"] == pytest.approx([0.2126966632], abs=1e-6)
    assert b["losses"] == pytest.approx([0.2126966632], abs=1e-6)
    torch.testing.assert_close(chunked.active.weight, full.active.weight, rtol=1e-6, atol=1e-7)


def test_qad_step_limit_preserves_teacher_scales_and_disabled_weight_exclusions():
    teacher, student = TinyStudent(2.0), TinyStudent(0.5)
    original_teacher = copy.deepcopy(teacher.state_dict())
    original_student = copy.deepcopy(student.state_dict())
    result = train_quantized_student(student, teacher, [[0, 1, 2], [2, 1, 0]],
                                     epochs=8, max_steps=3, lr=0.05, chunk_tokens=1)
    assert result["steps"] == 3
    assert not torch.equal(student.active.weight, original_student["active.weight"])
    for name, value in student.state_dict().items():
        if name != "active.weight":
            assert torch.equal(value, original_student[name]), name
    for name, value in teacher.state_dict().items():
        assert torch.equal(value, original_teacher[name]), name
    assert {name for name, value in student.named_parameters() if value.requires_grad} == {"active.weight"}
    assert not any(value.requires_grad for value in teacher.parameters())
    assert not teacher.training and not student.training


def test_qad_nonfinite_teacher_cannot_trigger_an_optimizer_update():
    teacher, student = TinyStudent(2.0), TinyStudent(0.5)
    with torch.no_grad():
        teacher.active.weight[0, 0] = float("nan")
    original_student = copy.deepcopy(student.state_dict())
    with pytest.raises(RuntimeError, match="non-finite QAD loss"):
        train_quantized_student(student, teacher, [[0, 1, 2]], epochs=1)
    for name, value in student.state_dict().items():
        assert torch.equal(value, original_student[name]), name


class CharacterTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        return "".join(m.get("reasoning_content", "") + m["content"] for m in messages)

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(char) for char in text]}


def test_qad_sequence_admission_keeps_whole_boundary_length_chats(tmp_path):
    data = tmp_path / "traces.jsonl"
    rows = [{"text": "Z"}, {"text": "ABCDEF"}, {"text": "AB"}, {"messages": [
        {"role": "user", "content": "C"},
        {"role": "assistant", "content": "E", "reasoning_content": "D"}]}]
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert load_sequences(data, CharacterTokenizer(), max_length=3) == [[65, 66], [67, 68, 69]]


def test_qad_sequence_admission_refuses_data_when_every_trace_would_be_cut(tmp_path):
    data = tmp_path / "too-long.jsonl"
    data.write_text(json.dumps({"text": "ABCDEF"}) + "\n")
    with pytest.raises(ValueError, match="no training sequences"):
        load_sequences(data, CharacterTokenizer(), max_length=3)
