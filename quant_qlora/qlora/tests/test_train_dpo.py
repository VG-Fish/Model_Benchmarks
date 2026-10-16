import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import preference
import train_dpo
from test_traces import item, trace


class CharacterTokenizer:
    """A real deterministic toy template/tokenizer, sufficient to inspect supervision."""
    def get_vocab(self):
        return {"<|im_end|>": 1}

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        out = ""
        for message in messages:
            if message["role"] == "assistant":
                out += "A:" + message.get("reasoning_content", "") + message["content"] + "<|im_end|>"
            else:
                out += "U:" + message["content"] + "\n"
        return out + ("A:" if add_generation_prompt else "")

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(char) for char in text]}


def test_dpo_preflight_masks_prompt_and_drops_the_entire_overlong_pair():
    items = [item(), item("train-2", "Describe the source output voltage.")]
    rows = []
    for qid in ("train-1", "train-2"):
        for level in preference.LEVELS:
            rows.extend([trace(level, question_id=qid), trace(level, answer="6 V", question_id=qid)])
    pairs, _ = preference.build_pairs(items, rows, [])
    next(p for p in pairs if p["question_id"] == "train-2" and p["level"] == "high")["rejected"]["content"] = "x" * 1000
    prepared, stats = train_dpo.prepare_pairs(CharacterTokenizer(), pairs, max_len=250)
    assert stats["n_overlong_pairs"] == 1
    assert len(prepared) == 4  # rebalance after dropping, with no truncated completions
    example = prepared[0]["chosen"]
    target = "".join(chr(token) for token in example["labels"] if token != -100)
    assert target.endswith("5 V<|im_end|>")
    assert "What voltage" not in target


def test_dpo_preflight_fails_when_sequence_limit_erases_a_level():
    rows = [trace(level) for level in preference.LEVELS] + [trace(level, answer="6 V") for level in preference.LEVELS]
    pairs, _ = preference.build_pairs([item()], rows, [])
    next(p for p in pairs if p["level"] == "high")["chosen"]["reasoning_content"] = "x" * 1000
    with pytest.raises(ValueError, match="one or more reasoning levels"):
        train_dpo.prepare_pairs(CharacterTokenizer(), pairs, max_len=250)


def test_real_dpo_gradient_improves_chosen_probability_with_a_frozen_reference():
    torch = pytest.importorskip("torch")
    policy = torch.nn.Parameter(torch.tensor([0.0, 0.0]))
    reference = torch.tensor([1.0, -1.0])
    optimizer = torch.optim.SGD([policy], lr=0.5)
    ref_chosen, ref_rejected = reference.log_softmax(0)
    chosen, rejected = policy.log_softmax(0)
    loss = train_dpo.dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta=0.1)
    assert loss.item() == pytest.approx(0.7981389)
    loss.backward()
    optimizer.step()
    assert policy[0].item() > policy[1].item()
    chosen, rejected = policy.log_softmax(0)
    assert train_dpo.dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta=0.1).item() < 0.7981389
    assert reference.grad is None


def test_chunked_assistant_log_probability_matches_full_vocabulary_reference():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from contextlib import nullcontext
    from train_qlora import LossFn, collate
    from chat_data import build_example

    class TinyBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(128, 8)

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

    class TinyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = TinyBackbone()
            self.head = torch.nn.Linear(8, 128)
            self.config = SimpleNamespace(final_logit_softcapping=3.0)

        def get_base_model(self):
            return self

        def get_output_embeddings(self):
            return self.head

    torch.manual_seed(0)
    model = TinyLM()
    record = {"id": "tiny", "messages": [{"role": "user", "content": "Given context"},
                {"role": "assistant", "content": "5 V", "reasoning_content": "Use context."}],
              "chat_template_kwargs": {"enable_thinking": True}}
    example = build_example(CharacterTokenizer(), record, 250)
    ids, att, labels = collate([example], pad_id=0, device="cpu")
    loss, n = LossFn(model, chunk=3, autocast=nullcontext)(ids, att, labels)
    logits = model.head(model.model(ids).last_hidden_state)[:, :-1]
    logits = 3 * torch.tanh(logits / 3)
    expected = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels[:, 1:].flatten(),
                                                 reduction="sum", ignore_index=-100)
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)
    assert n == len("Use context.5 V<|im_end|>")
    loss.backward()
    assert model.head.weight.grad.isfinite().all()
