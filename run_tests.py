#!/usr/bin/env python
"""
Benchmark Flash-Attention kernel (tensor layout: [B, S, D])
Usage:
    python run_tests.py            # default suite
    python run_tests.py 2 2048 32  # B=2, S=2048, D=32
"""
import sys, math, ctypes, os, torch, torch.nn.functional as F
import numpy as np

torch.backends.cuda.matmul.allow_tf32 = False

# --------------------------------------------------------------------------
# 1. Load shared library (4 ptrs + 3 ints + bool = 8 args)
# --------------------------------------------------------------------------
lib = ctypes.cdll.LoadLibrary(os.path.abspath("libflash.so"))
lib.flash_fwd.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_bool]


# --------------------------------------------------------------------------
class CudaTimer:
    def __enter__(self):
        self.start = torch.cuda.Event(True)
        self.end = torch.cuda.Event(True)
        self.start.record()
        return self

    def __exit__(self, *_):
        self.end.record()
        self.end.synchronize()
        self.ms = self.start.elapsed_time(self.end)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def make_inputs(B, S, D, device="cuda", dtype=torch.float32):
    q = torch.randn(B, S, D, device=device, dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    return q, k, v


def flash(q, k, v, causal=False):
    out = torch.empty_like(q)
    with CudaTimer() as t:
        lib.flash_fwd(
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            out.data_ptr(),
            q.shape[0],
            q.shape[1],
            q.shape[2],
            causal,
        )
    return out, t.ms


def sdpa(q, k, v, causal=False):
    # add dummy head dim so we can reuse PyTorch's fused op
    qh, kh, vh = q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1)
    torch.cuda.synchronize()
    with CudaTimer() as t:
        ref = F.scaled_dot_product_attention(qh, kh, vh, is_causal=causal).squeeze(1)
    return ref, t.ms


def naive(q, k, v, causal=False):
    torch.cuda.synchronize()
    try:
        with CudaTimer() as t:
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
            if causal:
                mask = torch.ones_like(scores, dtype=torch.bool).triu(1)  # upper-tri
                scores = scores.masked_fill(mask, float("-inf"))  # causal mask
            ref = torch.softmax(scores, -1) @ v
    except RuntimeError as e:
        if "out of memory" in str(e):
            # print("CUDA OOM error, skipping this shape")
            return None, None
        else:
            raise e
    return ref, t.ms


# warmup
_q, _k, _v = make_inputs(1, 1, 32)
flash(_q, _k, _v)
sdpa(_q, _k, _v)
naive(_q, _k, _v)


# --------------------------------------------------------------------------
def bench_shape(B, S, D, reps=30, causal=False):
    q, k, v = make_inputs(B, S, D)

    flash_mss = []
    sdpa_mss = []
    naive_mss = []
    max_errs = []

    for i in range(reps):
        q, k, v = make_inputs(B, S, D)
        # per-shape warm-up
        flash_out, flash_ms = flash(q, k, v, causal)
        sdpa_out, sdpa_ms = sdpa(q, k, v, causal)
        naive_out, naive_ms = naive(q, k, v, causal)
        if naive_out is not None:
            naive_err = float((naive_out - sdpa_out).abs().max())
            assert naive_err < 1e-5, f"Naive vs SDPA error: {naive_err:.2e}"

        flash_err = float((flash_out - sdpa_out).abs().max())
        flash_mss.append(flash_ms)
        sdpa_mss.append(sdpa_ms)
        naive_mss.append(naive_ms)
        max_errs.append(flash_err)

        max_err = float((flash(q, k, v, causal)[0] - sdpa_out).abs().max())

    flash_mss = np.array(flash_mss)
    sdpa_mss = np.array(sdpa_mss)
    naive_mss = np.array(naive_mss)
    flash_ms = np.nanmean(flash_mss)
    sdpa_ms = np.nanmean(sdpa_mss)
    try:
        naive_ms = np.nanmean(naive_mss)
    except Exception as e:
        print(f"Naive failed for shape {B} {S} {D} (CUDA out of memory)")
        naive_ms = float("nan")
    max_err = max(max_errs)
    return flash_ms, sdpa_ms, naive_ms, max_err


# --------------------------------------------------------------------------


def main():
    reps = 30  # default reps
    if len(sys.argv) == 4:
        shapes = [tuple(map(int, sys.argv[1:]))]  # custom B S D
    elif len(sys.argv) == 5:
        shapes = [(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))]
        reps = int(sys.argv[4])  # custom B S D reps
    else:
        shapes = [
            (b, s, 32)
            for b in sorted([64, 237])
            for s in sorted([17, 32, 128, 256, 512, 1024, 2048, 4096, 8192, 783])
            if b * s <= 237 * 4096
        ]

    # print(f"Shapes : {shapes}, reps={reps}")
    max_errs = []
    for causal in [False, True]:
        print(f"\nCausal: {causal}\n")
        print(
            f"{'B':>4} {'N':>4} {'D':>4} {'Flash (ms)':>12} {'SDPA (ms)':>12} {'Naive (ms)':>12} {'xSDPA':>8} {'xNaive':>8} {'err':>10}"
        )
        for B, S, D in shapes:

            flash_ms, sdpa_ms, naive_ms, max_err = bench_shape(
                B,
                S,
                D,
                causal=causal,
                reps=reps,
            )
            xsdpa = sdpa_ms / flash_ms
            xnaive = naive_ms / flash_ms
            print(
                f"{B:>4} {S:>4} {D:>4} {flash_ms:>12.3f} {sdpa_ms:>12.3f} {naive_ms:>12.3f} {xsdpa:>8.3f} {xnaive:>8.3f} {max_err:>10.2e}"
            )
            max_errs.append(max_err)

    # check if any max error is too high or nan
    max_errs = np.array(max_errs)
    failed = False
    if np.any(np.isnan(max_errs)):
        failed = True
    if np.any(max_errs > 1e-5):
        failed = True

    if failed:
        print("Correctness checks FAILED!")
        sys.exit(1)
    else:
        print("Correctness checks PASSED!")
        sys.exit(0)


if __name__ == "__main__":
    main()
