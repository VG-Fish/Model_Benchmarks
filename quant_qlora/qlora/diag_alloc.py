"""Probe large single CUDA allocations on this node. Each case runs in its own subprocess
(an illegal memory access poisons the CUDA context). Usage: python diag_alloc.py"""
import os, subprocess, sys

def case(gb: float, op: str):
    import time, torch
    n = int(gb * 1024**3) // 2  # bf16 elements
    t = time.perf_counter()
    if op == "fill":
        y = torch.empty(n, dtype=torch.bfloat16, device="cuda"); y.fill_(1)
    elif op == "last":  # touch only the final element (offset > 4 GiB)
        y = torch.empty(n, dtype=torch.bfloat16, device="cuda"); y[-1:] = 1
    elif op == "first":  # touch only the first element
        y = torch.empty(n, dtype=torch.bfloat16, device="cuda"); y[:1] = 1
    elif op == "h2d":  # copy from host
        y = torch.ones(n, dtype=torch.bfloat16).to("cuda")
    elif op == "chunks":  # same bytes as 1 GiB tensors
        ys = [torch.ones(int(1024**3) // 2, dtype=torch.bfloat16, device="cuda") for _ in range(int(gb))]
        y = ys[-1]
    elif op == "warmup_split":  # mimic transformers' allocator warmup: big block, free, then many small tensors
        big = torch.empty(n, dtype=torch.bfloat16, device="cuda"); del big
        ys = [torch.ones(256 * 1024**2, dtype=torch.bfloat16, device="cuda") for _ in range(int(gb * 2))]
        y = ys[-1]
    torch.cuda.synchronize()
    v = float(y[-1].item())
    print(f"OK {gb} GB {op} last={v} {time.perf_counter()-t:.2f}s alloc_conf={os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}", flush=True)

if len(sys.argv) > 1:
    case(float(sys.argv[1]), sys.argv[2]); sys.exit(0)

print(os.uname().nodename, flush=True)
confs = [None, "expandable_segments:True", "backend:cudaMallocAsync"]
cases = [(3.9, "fill"), (4.0, "fill"), (6.0, "fill"), (6.0, "first"), (6.0, "last"), (6.0, "h2d"),
         (6.0, "chunks"), (6.0, "warmup_split"), (20.0, "fill")]
for conf in confs:
    env = dict(os.environ)
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    if conf:
        env["PYTORCH_CUDA_ALLOC_CONF"] = conf
    for gb, op in cases:
        r = subprocess.run([sys.executable, __file__, str(gb), op], capture_output=True, text=True, timeout=300, env=env)
        out = r.stdout + r.stderr
        lines = [l for l in out.splitlines() if l.startswith("OK") or "Error" in l]
        print(f"[{conf}] {gb} GB {op} -> {lines[0] if lines else out[-200:]}", flush=True)
