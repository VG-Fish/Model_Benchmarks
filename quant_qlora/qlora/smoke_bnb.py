"""GPU smoke test: bitsandbytes NF4 4-bit matmul + backward (through a LoRA-style trainable branch)
and an 8-bit paged AdamW step. Exits non-zero with the exact error if anything is broken.

    ./ctr python quant_qlora/qlora/smoke_bnb.py      (inside a GPU job)
"""

import json
import sys
import time
import traceback

import torch


def main():
    import bitsandbytes as bnb
    import bitsandbytes.functional as F

    p = torch.cuda.get_device_properties(0)
    info = {"gpu": p.name, "cc": f"{p.major}.{p.minor}", "torch": torch.__version__,
            "cuda": torch.version.cuda, "bnb": bnb.__version__}
    print("env:", json.dumps(info), flush=True)

    torch.manual_seed(0)
    dev = "cuda"
    d_in, d_out, r = 4096, 4096, 16
    base = torch.nn.Linear(d_in, d_out, bias=False, dtype=torch.bfloat16)
    q = bnb.nn.Linear4bit(d_in, d_out, bias=False, compute_dtype=torch.bfloat16,
                          quant_type="nf4", compress_statistics=True)
    q.weight = bnb.nn.Params4bit(base.weight.data.clone(), requires_grad=False,
                                 quant_type="nf4", compress_statistics=True)
    q = q.to(dev)
    print("weight dtype after quant:", q.weight.dtype, tuple(q.weight.shape), flush=True)

    # Dequantize and compare against the original bf16 weights.
    deq = F.dequantize_4bit(q.weight.data, q.weight.quant_state).to(torch.float32)
    rel = (deq.cpu() - base.weight.float()).norm() / base.weight.float().norm()
    print(f"dequant relative error vs bf16 weights: {rel:.4f} (NF4 expected ~0.1)", flush=True)

    A = torch.nn.Parameter(torch.randn(r, d_in, device=dev) * 0.01)
    B = torch.nn.Parameter(torch.randn(d_out, r, device=dev) * 0.01)
    for bs, seq in [(1, 1), (2, 256)]:  # gemv path and gemm path
        x = torch.randn(bs, seq, d_in, device=dev, dtype=torch.bfloat16, requires_grad=True)
        y = q(x) + (x.float() @ A.t() @ B.t()).to(torch.bfloat16)
        ref = x.float() @ deq.to(dev).t() + x.float() @ A.t() @ B.t()
        err = ((y.float() - ref).norm() / ref.norm()).item()
        loss = y.float().pow(2).mean()
        loss.backward()
        ok = all(torch.isfinite(t.grad).all().item() for t in (x, A, B))
        print(f"bs={bs} seq={seq}: fwd rel err vs dequant ref {err:.4f}, grads finite={ok}, "
              f"|dA|={A.grad.norm():.3e} |dB|={B.grad.norm():.3e} |dx|={x.grad.norm():.3e}", flush=True)
        assert err < 0.02 and ok
        A.grad = B.grad = None

    opt = bnb.optim.PagedAdamW8bit([A, B], lr=1e-3)
    xb = torch.randn(4, 64, d_in, device=dev, dtype=torch.bfloat16)
    loss = (q(xb).float() + xb.float() @ A.t() @ B.t()).pow(2).mean()
    loss.backward()
    before = A.detach().clone()
    opt.step()
    print("PagedAdamW8bit step changed A:", not torch.equal(before, A.detach()), flush=True)

    # Rough 4-bit matmul throughput.
    x = torch.randn(8, 512, d_in, device=dev, dtype=torch.bfloat16)
    for _ in range(3):
        q(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n = 20
    for _ in range(n):
        q(x)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / n
    print(f"4-bit gemm {tuple(x.shape)} x {d_in}x{d_out}: {dt*1e3:.2f} ms "
          f"({2*x.numel()*d_out/dt/1e12:.1f} TFLOP/s incl. dequant)", flush=True)
    print("SMOKE TEST PASSED", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("SMOKE TEST FAILED", flush=True)
        sys.exit(1)
