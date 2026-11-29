"""Compare N1X prefill policies on pinned text. Run one fresh server per invocation."""
import argparse
import array
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gzip
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "DeepSeek-V4.1-Flash-1017-unsloth-UD-IQ2_XXS"


def encode(exe, model, text):
    out = subprocess.check_output([exe, "-m", model, "--tokenize", "deepseek4",
                                   "encode", text.encode().hex()], encoding="utf-8").split()
    assert out[0] == "TOKENS"
    return list(map(int, out[1:]))


def prepare(exe, model):
    manifest = json.loads((ROOT / "docs/benchmarks/n1x-four-prefills/inputs.json").read_text())
    prompts = []
    for name, record in manifest.items():
        tokens = []
        for path in record["files"]:
            text = subprocess.check_output(["git", "show", "ce9b51fd:" + path], cwd=ROOT).decode()
            for i in range(0, len(text), 8000):
                tokens.extend(encode(exe, model, text[i:i + 8000]))
                if len(tokens) >= record["n"]:
                    break
            if len(tokens) >= record["n"]:
                break
        tokens = tokens[:record["n"]]
        assert hashlib.sha256(json.dumps(tokens).encode()).hexdigest() == record["sha256"], name
        prompts.append(tokens)
    return prompts


def complete(port, tokens, count, slot):
    body = json.dumps(dict(model=MODEL_ID, prompt=tokens, max_tokens=count, id_slot=slot,
                           temperature=0, seed=42, ignore_eos=True, cache_prompt=True,
                           logprobs=1, stream=True)).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
    try:
        start = time.perf_counter()
        conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(response.read()[:1000])
        first = None
        output, ids, scores, timings = [], [], [], {}
        for line in response:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            event = json.loads(line[5:])
            if "error" in event:
                raise RuntimeError(event["error"])
            timings = event.get("timings") or timings
            for choice in event.get("choices", []):
                if choice["text"] and first is None:
                    first = time.perf_counter()
                output.append(choice["text"])
                probs = choice.get("logprobs") or {}
                ids.extend(t["id"] for t in probs.get("content", []))
                scores.extend(t["logprob"] for t in probs.get("content", []))
        assert first is not None and timings["predicted_n"] == count and len(ids) == count
        return dict(start=start, elapsed=time.perf_counter()-start, ttft=first-start,
                    output="".join(output), ids=ids, logprobs=scores, timings=timings)
    finally:
        conn.close()


def score_frontier(args, prefix, targets=None, cached=0):
    if targets is None:
        targets = [1918, 554, 10681, 1234, 93084, 29, 1014, 270]
    vocab = 129280
    rows = []
    for i, target in enumerate(targets):
        body = dict(model=MODEL_ID, prompt=prefix + targets[:i], max_tokens=1,
                    id_slot=0, temperature=0, cache_prompt=True, logprobs=vocab)
        req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as response:
            answer = json.load(response)
        token = answer["choices"][0]["logprobs"]["content"][0]
        scores = array.array("f", [float("nan")]) * vocab
        for entry in token["top_logprobs"]:
            scores[entry["id"]] = entry["logprob"]
        assert all(math.isfinite(x) for x in scores)
        ti = answer["timings"]
        if i == 0:
            assert (ti["cache_n"], ti["prompt_n"]) == (cached, len(prefix) - cached), ti
        else:
            assert (ti["cache_n"], ti["prompt_n"]) == (len(prefix) + i - 1, 1), ti
        if i == 0:
            with gzip.open(args.out / "frontier.f32.gz", "wb") as f:
                f.write(scores.tobytes())
        rows.append(dict(target=target, top=token["id"], nll=-scores[target],
                         cache=ti["cache_n"], prefill=ti["prompt_n"]))
    return rows


def process_reads(proc):
    counters = (ctypes.c_uint64 * 6)()
    if not ctypes.windll.kernel32.GetProcessIoCounters(ctypes.c_void_p(int(proc._handle)), counters):
        raise ctypes.WinError()
    return counters[3]


def cache_pair(args, prompts, proc):
    """Replay one long history and four fixed answers, with I/O boundaries per phase."""
    turns = [
        ("", "Start with the full request. Separate prompt processing from token generation, then measure the fraction of time and bytes attributable to each phase before selecting an optimization."),
        ("Which measurements should we keep for the comparison?", "Record the prompt length, the number of cached tokens, the process read counter and peak device memory. Repeat both configurations in reverse order with a fresh server."),
        ("Why can a wider batch reduce reads?", "Many tokens in one batch use the same experts. Loading their weights once can serve several tokens before the next batch needs those weights again."),
        ("What changes during a long answer?", "Each new token depends on the preceding one. Keeping more expert weights resident can reduce repeated reads, so the best allocation depends on how much generation follows the prompt."),
    ]
    history = prompts[0] + prompts[1]
    exe = args.bin / "ds4.exe"
    phases = []
    for turn, (question, answer) in enumerate(turns):
        suffix = encode(exe, args.model, "\nUser: " + question + "\nAssistant:") if turn else []
        targets = encode(exe, args.model, " " + answer)
        if args.case == "long-answers":
            targets = prompts[(turn + 2) % len(prompts)][256:512]
        cached = len(history) if turn else 0
        history.extend(suffix)
        before = process_reads(proc)
        result = complete(args.port, history, 1, 0)
        prefill_bytes = process_reads(proc) - before
        timing = result["timings"]
        assert (timing["cache_n"], timing["prompt_n"]) == (cached, len(history) - cached), timing
        steps = []
        for token in targets:
            history.append(token)
            before = process_reads(proc)
            step = complete(args.port, history, 1, 0)
            read_bytes = process_reads(proc) - before
            ti = step["timings"]
            assert (ti["cache_n"], ti["prompt_n"]) == (len(history) - 1, 1), ti
            steps.append(dict(token=token, top=step["ids"][0], read_bytes=read_bytes, seconds=step["elapsed"]))
        phases.append(dict(turn=turn, cached=cached, prompt_n=timing["prompt_n"],
                           prefill_bytes=prefill_bytes, prefill_s=result["elapsed"], steps=steps))
    return {"turns": phases, "history_sha256": hashlib.sha256(json.dumps(history).encode()).hexdigest()}


def two_chats(args, prompts, short, proc):
    histories = [sum(prompts, []) + sum(reversed(prompts), []),
                 sum(prompts[1:] + prompts[:1], []) + sum(prompts[2:] + prompts[:2], [])]
    start_reads = process_reads(proc)
    ready = threading.Barrier(2)
    def cold(slot):
        ready.wait(timeout=30)
        if slot == 1 and args.peer_delay_ms:
            time.sleep(args.peer_delay_ms / 1000)
        return complete(args.port, histories[slot], 32, slot)
    with ThreadPoolExecutor(2) as pool:
        cold_runs = list(pool.map(cold, range(2)))
    assert max(r["start"] for r in cold_runs) < min(r["start"] + r["elapsed"] for r in cold_runs)
    assert all((r["timings"]["cache_n"], r["timings"]["prompt_n"]) == (0, 65536) for r in cold_runs)
    cold_bytes = process_reads(proc) - start_reads

    # Fixed inputs across policies. Warm extensions omit previously sampled outputs.
    # After the first cached peer, replace its entire history, then extend the replacement.
    long_history = histories[0] + sum(prompts, [])
    peer_history = histories[1] + short
    peer_runs = []
    before = process_reads(proc)
    with ThreadPoolExecutor(2) as pool:
        pending = pool.submit(complete, args.port, long_history, 8, 0)
        time.sleep(5)
        for turn in range(5):
            if turn == 1:
                peer_history = short + prompts[2][:64]
            elif turn > 1:
                peer_history = peer_history + short
            peer = complete(args.port, peer_history, 12, 1)
            ti = peer["timings"]
            if turn == 1:
                assert ti["cache_n"] <= 1, ti
            else:
                assert len(peer_history) - len(short) - 8 <= ti["cache_n"] <= len(peer_history) - len(short), ti
            peer_runs.append(peer)
        extended = pending.result()
    assert 65528 <= extended["timings"]["cache_n"] <= 65536
    return dict(cold=cold_runs, long=extended, peers=peer_runs, cold_read_bytes=cold_bytes,
                mixed_read_bytes=process_reads(proc)-before)


def workloads(args, prompts, short, proc):
    port = args.port
    if args.case == "two-chats":
        return two_chats(args, prompts, short, proc)
    if args.case == "long-quality":
        def excerpt(path, count):
            text = subprocess.check_output(["git", "show", "ce9b51fd:" + path], cwd=ROOT).decode()
            tokens = []
            for i in range(0, len(text), 8000):
                tokens.extend(encode(args.bin / "ds4.exe", args.model, text[i:i+8000]))
                if len(tokens) >= count:
                    return tokens[:count]
            raise ValueError(f"Insufficient tokens in {path}")

        history = sum(prompts, [])
        tail = excerpt("docs/prefill-decode-optimization-playbook.md", 8192 + 2048 + 128)
        assert tail[:8192] == prompts[1]
        history.extend(excerpt("ds4.c", args.history - len(history) - 2048))
        history.extend(tail[8192:-128])
        assert len(history) == args.history
        cached = 0
        # Bound the duration of each HTTP request on the slowest width.
        for end in range(32768, len(history), 32768):
            phase = complete(port, history[:end], 1, 0)["timings"]
            assert (phase["cache_n"], phase["prompt_n"]) == (cached, end-cached), phase
            cached = end
        scores = score_frontier(args, history, tail[-128:], cached)
        return dict(quality=scores, history_sha256=hashlib.sha256(json.dumps(history).encode()).hexdigest())
    if args.case in ("cache-pair", "long-answers"):
        return cache_pair(args, prompts, proc)
    if args.case == "quality":
        return {"quality": score_frontier(args, prompts[0] + prompts[1])}
    if args.case == "long":
        result = complete(port, prompts[0] + prompts[1], 12, 0)
        assert result["timings"]["prompt_n"] == 16384 and result["timings"]["cache_n"] == 0
        return {"long": result}
    if args.case == "four":
        ready = threading.Barrier(4)
        def one(i):
            ready.wait(timeout=30)
            time.sleep(0.004 * i)
            return complete(port, prompts[i][:4096], 8, i)
        with ThreadPoolExecutor(4) as pool:
            runs = list(pool.map(one, range(4)))
        assert all(r["timings"]["cache_n"] == 0 and r["timings"]["prompt_n"] == 4096 for r in runs)
        return {"four": runs}

    expected_cached = 0
    if args.cached_peer:
        peer = complete(port, prompts[2], 1, 1)
        assert peer["timings"]["cache_n"] == 0
        short = prompts[2] + short
        expected_cached = len(prompts[2])
    prefix = sum(prompts, [])
    long = prefix + sum(reversed(prompts), [])
    warm = complete(port, prefix, 1, 0)
    assert warm["timings"]["prompt_n"] == len(prefix) and warm["timings"]["cache_n"] == 0
    before = process_reads(proc)
    with ThreadPoolExecutor(2) as pool:
        pending = pool.submit(complete, port, long, 4, 0)
        time.sleep(5)
        other = complete(port, short, 4, 1)
        extended = pending.result()
    read_bytes = process_reads(proc) - before
    assert extended["start"] < other["start"] < extended["start"] + extended["elapsed"]
    assert extended["timings"]["cache_n"] >= len(prefix)-8
    assert abs(other["timings"]["cache_n"] - expected_cached) <= (8 if args.cached_peer else 0)
    follow = complete(port, long + extended["ids"] + short[-5:], 1, 0)
    assert follow["timings"]["cache_n"] >= len(long)-8
    return dict(prefix=warm, long=extended, short=other, follow=follow, mixed_read_bytes=read_bytes)


def monitor(proc, stop, path):
    """Sample device clocks and process I/O on the same timeline as the requests."""
    with path.open("w") as f:
        f.write("monotonic_s,process_read_bytes,sm_mhz,gpu_util_percent,gpu_used_mib\n")
        while not stop.is_set():
            read_bytes = process_reads(proc)
            gpu = subprocess.run(["nvidia-smi", "-i", "0",
                                  "--query-gpu=clocks.sm,utilization.gpu,memory.used",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                 creationflags=subprocess.CREATE_NO_WINDOW, timeout=10)
            if gpu.returncode == 0:
                f.write(f"{time.perf_counter()},{read_bytes},{gpu.stdout.strip()}\n")
                f.flush()
            stop.wait(2)


def check_admitted_rows(records, expected):
    # Sum by task to catch skipped or double-counted prompt rows across slices.
    counts = [{} for _ in expected]
    for slot, task, rows, _, _ in records:
        counts[slot][task] = counts[slot].get(task, 0) + rows
    assert [list(slot.values()) for slot in counts] == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--case", choices=("mixed", "four", "long", "quality", "cache-pair", "long-quality", "two-chats", "long-answers"), default="mixed")
    parser.add_argument("--history", type=int, choices=(65536, 131072), default=65536,
                        help="actual history scored by long-quality")
    parser.add_argument("--cached-peer", action="store_true", help="give the late request an 8K cached history")
    parser.add_argument("--admission-trace", action="store_true", help="save per-slot row admission counts")
    parser.add_argument("--bin", type=Path, default=ROOT / "target/n1x")
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--context", type=int, default=250000)
    parser.add_argument("--cache-mib", type=int, default=40960)
    parser.add_argument("--target-ms", type=int, default=0, help="zero uses fixed batches")
    parser.add_argument("--peer-delay-ms", type=int, default=0,
                        help="delay slot 1 in the two-chat cold pair to control arrival order")
    parser.add_argument("--port", type=int, default=18132)
    args = parser.parse_args()
    if args.peer_delay_ms < 0 or (args.peer_delay_ms and args.case != "two-chats"):
        parser.error("--peer-delay-ms takes a nonnegative delay for two-chats")
    args.out.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
    exe = args.bin / "ds4.exe"
    prompts = prepare(exe, args.model)
    short = encode(exe, args.model, "Paris is the capital of")
    env = dict(os.environ, DS4_N1X_PREFILL_ROWS=str(args.rows), LLAMA_ARG_MOE_CACHE_MIB=str(args.cache_mib))
    env.pop("DS4_N1X_PREFILL_TARGET_MS", None)
    if args.target_ms:
        env["DS4_N1X_PREFILL_TARGET_MS"] = str(args.target_ms)
    if args.admission_trace:
        env["LLAMA_ARG_LOG_VERBOSITY"] = "5"
    slots = 2 if args.case == "two-chats" else 4
    settings = dict(vars(args), slots=slots, model=str(args.model), out=str(args.out), bin=str(args.bin))
    with (args.out / "server.log").open("wb") as log:
        proc = subprocess.Popen([args.bin / "ds4-gguf-server.exe", args.model, "cuda",
                                 str(args.context), str(args.port), str(slots)], env=env,
                                stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)
        stop = threading.Event()
        sampler = threading.Thread(target=monitor, args=(proc, stop, args.out / "samples.csv"))
        sampler.start()
        try:
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited {proc.returncode}. See {log.name}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=1) as r:
                        if json.load(r)["status"] == "ok":
                            break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("Server startup")
            initial_reads = process_reads(proc)
            results = workloads(args, prompts, short, proc)
            results["process_read_bytes"] = process_reads(proc) - initial_reads
            if args.admission_trace:
                pattern = r"id\s+(\d+) \| task (\d+) \| N1X prefill admitted (\d+) rows, slot position (\d+), slice (\d+)"
                records = re.findall(pattern, (args.out / "server.log").read_text(errors="replace"))
                assert records, "missing admissions in the server log"
                admissions = [list(map(int, row)) for row in records]
                results["admissions_slot_task_rows_position_slice"] = admissions
                if args.case == "mixed":
                    check_admitted_rows(admissions, [
                        [results[name]["timings"]["prompt_n"] for name in ("prefix", "long", "follow")],
                        ([8192] if args.cached_peer else []) + [results["short"]["timings"]["prompt_n"]],
                    ])
                elif args.case == "two-chats":
                    tasks = [[results["cold"][0], results["long"]],
                             [results["cold"][1], *results["peers"]]]
                    check_admitted_rows(admissions, [[r["timings"]["prompt_n"] for r in slot] for slot in tasks])
            (args.out / "results.json").write_text(json.dumps(dict(settings=settings, **results), indent=2))
            print(args.case, args.target_ms, {k:round(v["elapsed"], 2) for k,v in results.items() if isinstance(v,dict)}, flush=True)
        finally:
            stop.set()
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
            sampler.join()


if __name__ == "__main__":
    main()
