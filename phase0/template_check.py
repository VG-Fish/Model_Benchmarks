"""Phase 0, check 5: render each model's chat template at every reasoning level (login node, no GPU).

  HF_HUB_OFFLINE=1 ./ctr python phase0/template_check.py > phase0/results/template_check.txt
Prints, per model and level, the rendered prompt tail (what follows the user turn) and the
system-prompt head, and whether the template rejects the value.
"""
import json

from transformers import AutoTokenizer

MODELS = {"swift27b": "ukisai/Swift-1.5-Qwen3.8-27b", "swift27b-nvfp4-ukisai": "ukisai/Swift-1.5-Qwen3.8-27b-NVFP4",
          "ornith9b": "ukisai/Swift-1.5-Ornith-9B", "q36a3b": "nvidia/Qwen3.6-35B-A3B-NVFP4"}
LEVELS = {"default": {}, "off": {"enable_thinking": False}, "low": {"reasoning_effort": "low"},
          "medium": {"reasoning_effort": "medium"}, "xhigh": {"reasoning_effort": "xhigh"},
          "high(invalid?)": {"reasoning_effort": "high"}}
MSGS = [{"role": "system", "content": "You are a lab TA."}, {"role": "user", "content": "Q?"}]

for key, mid in MODELS.items():
    tok = AutoTokenizer.from_pretrained(mid)
    print(f"== {key} ({mid})")
    for lvl, kw in LEVELS.items():
        try:
            s = tok.apply_chat_template(MSGS, tokenize=False, add_generation_prompt=True, **kw)
            sys_head = s.split("<|im_start|>system\n", 1)[-1].split("<|im_end|>", 1)[0]
            tail = s.split("Q?<|im_end|>\n", 1)[-1]
            print(f"  {lvl:15s} sys={json.dumps(sys_head[:90])} tail={json.dumps(tail)}")
        except Exception as e:  # noqa: BLE001
            print(f"  {lvl:15s} ERROR {type(e).__name__}: {str(e)[:120]}")
    print(f"  ids: </think>={tok.convert_tokens_to_ids('</think>')} <think>={tok.convert_tokens_to_ids('<think>')} "
          f"encode('</think>')={tok.encode('</think>', add_special_tokens=False)}")
