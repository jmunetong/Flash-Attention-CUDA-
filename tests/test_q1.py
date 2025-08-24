#!/usr/bin/env python
import json, sys, ctypes, os, math, torch

torch.backends.cuda.matmul.allow_tf32 = False

# ------------------------------------------------------------------ #
# ctypes bindings                                                    #
# ------------------------------------------------------------------ #
lib = ctypes.cdll.LoadLibrary("./libflash.so")
lib.test_load_g2s.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_void_p,
]
lib.test_qk_row.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
]
lib.test_row_softmax.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_bool,
    ctypes.c_void_p,
]

ROWS, COLS, D = 128, 32, 32


# ------------------------------------------------------------------ #
# utilities                                                          #
# ------------------------------------------------------------------ #
def run_load_g2s(rows=ROWS):
    g = torch.randn(rows, D, device="cuda")
    out = torch.full((ROWS, D), 9.9, device="cuda")
    lib.test_load_g2s(
        g.data_ptr(),
        out.data_ptr(),
        rows,
        D,
        torch.cuda.current_stream().cuda_stream,
    )
    torch.cuda.synchronize()
    ref = torch.zeros_like(out)
    ref[:rows] = g
    error = (out - ref).abs().max()
    return error


def run_qk_row():
    # 1) generate inputs
    q = torch.randn(D, device="cuda")
    k = torch.randn(COLS, D, device="cuda").contiguous()
    out = torch.zeros(COLS, device="cuda")

    # 2) call wrapper
    lib.test_qk_row(
        q.data_ptr(),
        k.data_ptr(),
        out.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    torch.cuda.synchronize()

    # 3) compute reference
    ref = (q * k).sum(-1) / math.sqrt(D)
    error = (out - ref).abs().max()
    return error


def run_softmax(causal=False, q_row_idx=17, k_row_idx=64, N=128):
    scores = torch.randn(COLS, device="cuda")
    scores_copy = scores.clone()

    stats = torch.empty(2, device="cuda")

    lib.test_row_softmax(
        scores.data_ptr(),
        stats.data_ptr(),
        q_row_idx,
        k_row_idx,
        N,
        causal,
        torch.cuda.current_stream().cuda_stream,
    )
    torch.cuda.synchronize()

    m_cuda, l_cuda = stats.tolist()

    # ----- reference --------------------------------------------------
    ref = scores_copy.clone()
    cols = torch.arange(k_row_idx, k_row_idx + COLS, device="cuda")
    mask = cols >= N
    if causal:
        mask |= cols > q_row_idx
    # special case if all cols are masked
    if mask.all():
        ref = torch.zeros_like(ref)
        l_ref = 1.0
        m_ref = 0.0
        return 0.0
    else:
        ref = ref.masked_fill(mask, float("-inf"))
        m_ref = torch.max(ref).item()
        l_ref = torch.exp(ref - m_ref).sum().item()
        ref = torch.softmax(ref, 0)

    scores_error = (scores - ref).abs().max().item()
    stats_error = abs(m_cuda - m_ref) + abs(l_cuda - l_ref)
    error = max(scores_error, stats_error)

    return error


# ------------------------------------------------------------------ #
def main(cfg):
    if cfg:
        with open(cfg, "r") as f:
            tests = json.load(f)
    else:
        tests = {
            "load_g2s": [
                {"rows": 80},
                {"rows": 128},
                {"rows": 32},
                {"rows": 57},
                {"rows": 17},
            ],
            "qk_row": [{}, {}],
            "row_softmax": [
                {"causal": False, "q_row_idx": 10, "k_row_idx": 1, "N": 128},
                {"causal": False, "q_row_idx": 12, "k_row_idx": 1, "N": 128},
                {"causal": True, "q_row_idx": 10, "k_row_idx": 1, "N": 128},
                {"causal": True, "q_row_idx": 12, "k_row_idx": 1, "N": 128},
                {"causal": False, "q_row_idx": 100, "k_row_idx": 64, "N": 128},
                {"causal": False, "q_row_idx": 100, "k_row_idx": 100, "N": 128},
                {"causal": True, "q_row_idx": 100, "k_row_idx": 100, "N": 128},
                {"causal": True, "q_row_idx": 1, "k_row_idx": 100, "N": 128},
                {"causal": True, "q_row_idx": 48, "k_row_idx": 48, "N": 128},
                {"causal": True, "q_row_idx": 127, "k_row_idx": 127, "N": 128},
                {"causal": True, "q_row_idx": 127, "k_row_idx": 1, "N": 128},
            ],
        }
    name_to_fn = {
        "load_g2s": run_load_g2s,
        "qk_row": run_qk_row,
        "row_softmax": run_softmax,
    }
    results = {
        "load_g2s": [],
        "qk_row": [],
        "row_softmax": [],
    }
    for fn, test_cases in tests.items():
        for test_case in test_cases:
            error = name_to_fn[fn](**test_case)
            if error > 1e-5:
                output = f"{fn:<10}: FAIL, max abs error = {error:.4e}"
                ok = 0
            else:
                output = f"{fn:<10}: PASS, max abs error = {error:.4e}"
                ok = 1
            results[fn].append((ok, output))

    for i, (fn, test_cases) in enumerate(results.items()):
        print(f"Q 1.{i+1}, \n{fn} tests:")
        for ok, output in test_cases:
            print(output)

        print(
            f"All tests passed for Q 1.{i+1}!"
            if all(ok for ok, _ in test_cases)
            else f"Some tests failed for Q 1.{i+1}!"
        )
        print()


if __name__ == "__main__":
    cfg = sys.argv[1] if len(sys.argv) == 2 else None
    main(cfg)
