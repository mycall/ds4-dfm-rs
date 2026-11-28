"""Reproduce the two short N1X CPU thread-count controls with fresh guarded processes."""
import argparse
import ctypes as ct
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
DLL_DIR = HERE.parents[1] / "target/n1x"
AVAILABLE = runpy.run_path(str(HERE / "smoke-gguf.py"))["available"]
VOCAB = 129280
FIXTURES = {
    "text": [0, 855, 12325, 30808, 23169, 88242],
    "synthetic": [1, 100, 200, 300, 400, 401],
}


def measure(model, threads, tokens):
    with os.add_dll_directory(str(DLL_DIR)), os.add_dll_directory(str(Path(os.environ["CUDA_PATH"]) / "bin/arm64")):
        api = ct.CDLL(str(DLL_DIR / "ds41_gguf.dll"))
        api.ds4_bridge_gguf_open.argtypes = [ct.c_char_p] + [ct.c_int] * 4
        api.ds4_bridge_gguf_open.restype = ct.c_void_p
        api.ds4_bridge_gguf_eval.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int), ct.c_int]
        api.ds4_bridge_gguf_eval.restype = ct.POINTER(ct.c_float)
        api.ds4_bridge_gguf_close.argtypes = [ct.c_void_p]
        api.ds4_bridge_gguf_close.restype = None
        ctx = api.ds4_bridge_gguf_open(os.fsencode(model), 0, 128, threads, VOCAB)
        if not ctx:
            raise RuntimeError("CPU model open failed")
        try:
            rows = []
            for batch, target in ((tokens[:4], tokens[4]), (tokens[4:5], tokens[5])):
                ids = (ct.c_int * len(batch))(*batch)
                start = time.perf_counter()
                row = api.ds4_bridge_gguf_eval(ctx, ids, len(batch))
                elapsed = time.perf_counter() - start
                if not row:
                    raise RuntimeError("CPU evaluation failed")
                logits = row[:VOCAB]
                peak = max(logits)
                assert all(math.isfinite(x) for x in logits) and peak > min(logits)
                nll = math.log(sum(math.exp(x - peak) for x in logits)) + peak - logits[target]
                rows.append(dict(seconds=elapsed, top=logits.index(peak), target=target, nll=nll))
            return rows
        finally:
            api.ds4_bridge_gguf_close(ctx)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--fixture", choices=FIXTURES, default="text")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        print(json.dumps(measure(args.model, args.worker, FIXTURES[args.fixture])))
        return
    order = (8, 12, 10, 10, 12, 8) if args.fixture == "text" else (12, 8, 10, 10, 8, 12)
    for threads in order:
        if AVAILABLE() < 4 * 1024**3:
            raise RuntimeError("Insufficient memory before CPU model open")
        proc = subprocess.Popen([sys.executable, __file__, "--model", args.model, "--fixture",
                                 args.fixture, "--worker", str(threads)], stdout=subprocess.PIPE)
        try:
            start = time.monotonic()
            while proc.poll() is None:
                if AVAILABLE() < 2 * 1024**3 or time.monotonic() - start > 1200:
                    raise RuntimeError("CPU memory or time limit reached")
                time.sleep(0.1)
            if proc.returncode:
                raise RuntimeError(f"CPU process exited {proc.returncode}")
            print(json.dumps(dict(threads=threads, fixture=args.fixture, rows=json.load(proc.stdout))), flush=True)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            proc.stdout.close()


if __name__ == "__main__":
    main()
