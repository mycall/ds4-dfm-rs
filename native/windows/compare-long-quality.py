"""Compare the three N1X long-quality arms at one actual history length."""
import argparse
import array
import csv
import gzip
import json
import math
from pathlib import Path
import random
from statistics import mean


def frontier(path):
    scores = array.array("f")
    with gzip.open(path / "frontier.f32.gz", "rb") as f:
        scores.frombytes(f.read())
    assert len(scores) == 129280
    normalizer = math.log(math.fsum(map(math.exp, scores)))
    return [s - normalizer for s in scores]


def summarize(root, history):
    widths = [1024, 2048, 8192]
    arms, distributions = {}, {}
    for width in widths:
        path = root / f"{history}-{width}"
        result = json.loads((path / "results.json").read_text())
        settings = result["settings"]
        assert (settings["history"], settings["rows"]) == (history, width)
        assert settings["cache_mib"] == 40960 and settings["target_ms"] == 0
        assert settings["context"] == 250000
        rows = result["quality"]
        assert len(rows) == 128
        assert rows[0]["cache"] + rows[0]["prefill"] == history
        assert all(r["prefill"] == 1 and r["cache"] == history+i-1 for i,r in enumerate(rows) if i)
        with (path / "samples.csv").open() as f:
            peak = max(int(row["gpu_used_mib"]) for row in csv.DictReader(f))
        arms[width] = dict(history_sha256=result["history_sha256"], process_read_bytes=result["process_read_bytes"],
                           peak_gpu_mib=peak, mean_nll=mean(r["nll"] for r in rows),
                           top_correct=sum(r["target"] == r["top"] for r in rows), rows=rows)
        distributions[width] = frontier(path)
    assert len({a["history_sha256"] for a in arms.values()}) == 1
    base = arms[2048]["rows"]
    for w in widths:
        r = arms[w]["rows"]
        assert [s["target"] for s in r] == [s["target"] for s in base]
        arms[w]["top_agreement"] = sum(a["top"] == b["top"] for a,b in zip(r,base))
        arms[w]["mean_abs_nll_delta"] = mean(abs(a["nll"]-b["nll"]) for a,b in zip(r,base))
        arms[w]["frontier_kl_from_2048"] = sum(math.exp(a)*(a-b) for a,b in zip(distributions[2048], distributions[w]))

    # Resample aligned contiguous groups to preserve some within-passage dependence.
    # Positive values mean excess deterioration beyond the 1K-vs-2K control.
    blocks = []
    for start in range(0,128,8):
        block = []
        for i in range(start,start+8):
            lo,ref,hi = [arms[w]["rows"][i] for w in widths]
            block.append((lo["nll"]-ref["nll"], hi["nll"]-ref["nll"],
                          int(hi["top"] != ref["top"])-int(lo["top"] != ref["top"])))
        blocks.append(tuple(map(mean,zip(*block))))
    rng = random.Random(42)
    loss, disagreement = [], []
    for _ in range(5000):
        low, high, extra = map(mean,zip(*rng.choices(blocks,k=len(blocks))))
        loss.append(high-abs(low))
        disagreement.append(extra)
    def interval(values):
        values.sort()
        return [values[125],values[4874]]
    loss_ci, top_ci = interval(loss), interval(disagreement)
    return dict(history=history, arms=arms, excess_mean_nll_interval=loss_ci,
                excess_disagreement_fraction_interval=top_ci,
                clear_excess_deterioration=loss_ci[0]>0 or top_ci[0]>0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("history", type=int)
    args = parser.parse_args()
    print(json.dumps(summarize(args.root,args.history),indent=2))
