"""Phase 0 check: does vLLM's CUTLASS NVFP4 GEMM run on this GPU, and how fast is it next to bf16?

    srun -A mithuna -p gb10 --gres=gpu:1 -c 4 -t 00:10:00 ./ctr python quant_qlora/nvfp4/fp4_kernel_check.py

Times one Qwen3.5-9B-sized MLP projection (K=4096 -> N=12288) at M=1 (decode, weight-read bound)
and M=4096 (prefill, compute bound), and checks the FP4 result against bf16.
"""

import inspect

import torch
from vllm import _custom_ops as ops

FP4_MAX, FP8_MAX = 6.0, 448.0


def bench(fn, iters=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(iters):
        fn()
    t1.record()
    torch.cuda.synchronize()
    return t0.elapsed_time(t1) / iters


def main():
    major, minor = torch.cuda.get_device_capability()
    cap = major * 10 + minor
    print(f"device {torch.cuda.get_device_name()} sm_{cap}")
    print("cutlass_scaled_mm_supports_fp4:", ops.cutlass_scaled_mm_supports_fp4(cap))
    print("scaled_fp4_quant", inspect.signature(ops.scaled_fp4_quant))
    print("cutlass_scaled_fp4_mm", inspect.signature(ops.cutlass_scaled_fp4_mm))

    torch.manual_seed(0)
    K, N = 4096, 12288
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) / K**0.5
    w_gs = (FP8_MAX * FP4_MAX / w.abs().max().float()).reshape(1)
    w_fp4, w_sf = ops.scaled_fp4_quant(w, w_gs)[:2]
    for M in (1, 4096):
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        x_gs = (FP8_MAX * FP4_MAX / x.abs().max().float()).reshape(1)
        alpha = 1.0 / (x_gs * w_gs)

        def fp4():
            x_fp4, x_sf = ops.scaled_fp4_quant(x, x_gs)[:2]
            return ops.cutlass_scaled_fp4_mm(x_fp4, w_fp4, x_sf, w_sf, alpha, torch.bfloat16)

        ref = x @ w.t()
        out = fp4()
        rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        t_bf16, t_fp4 = bench(lambda: x @ w.t()), bench(fp4)
        print(f"M={M:5d}  bf16 {t_bf16:.3f} ms  nvfp4 {t_fp4:.3f} ms  speedup {t_bf16 / t_fp4:.2f}x  rel_err {rel:.3f}")


if __name__ == "__main__":
    main()
