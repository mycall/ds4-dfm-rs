# Long-context output checks on N1X

Each width ran in a fresh server with four slots configured for 250,000 tokens each, the six-shard DeepSeek V4.1 UD-IQ2_XXS model, a 40 GiB expert cache, equal seeding, direct reads and fixed scheduling. One slot held the active history. The server binaries and host are identified in the [prefill report](README.md). The benchmark source baseline was f87f06dc.

Each history starts with the four pinned 8,192-token documentation excerpts, followed by enough distinct source tokens from ds4.c to reach the requested length after appending another 2,048 tokens from the optimization playbook. The next 128 playbook tokens supply the targets. Both lengths use the same suffix and reference tokens. Each arm prefills in 32,768-token requests, checks the actual KV reuse and accumulates exactly the requested history. Each continuation step after the first reuses the full preceding history and evaluates one new token. The test compares chunk widths within each history. Extending the input inserts additional source code before the shared suffix.

| Actual history | Rows | Mean reference-token NLL | Mean NLL change vs 2K | Mean absolute per-token NLL change | Top predictions matching 2K | Correct top predictions | First-position KL from 2K | Process reads (TB) | Peak framebuffer (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 65,536 | 1,024 | 2.02200 | +0.00772 | 0.10078 | 120/128 | 64/128 | 0.00032 | 4.416 | 58.35 |
| 65,536 | 2,048 | 2.01428 | +0.00000 | 0.00000 | 128/128 | 67/128 | 0.00000 | 2.640 | 64.29 |
| 65,536 | 8,192 | 2.02491 | +0.01062 | 0.11540 | 121/128 | 67/128 | 0.00008 | 0.883 | 90.19 |
| 131,072 | 1,024 | 2.07613 | +0.01031 | 0.11974 | 117/128 | 66/128 | 0.00006 | 9.046 | 58.26 |
| 131,072 | 2,048 | 2.06582 | +0.00000 | 0.00000 | 128/128 | 64/128 | 0.00000 | 5.338 | 63.92 |
| 131,072 | 8,192 | 2.04449 | -0.02133 | 0.10727 | 120/128 | 63/128 | 0.00030 | 1.695 | 91.76 |

The comparison resamples 16 aligned groups of eight successive scored positions, with replacement, 5,000 times. Each draw measures the signed 8K loss change relative to 2K minus the absolute 1K loss change relative to 2K. It also measures the excess 8K-vs-2K top disagreement rate over the 1K-vs-2K rate. A positive lower endpoint of either central 95% interval flags a clear deterioration on this passage and ends the sweep. These are descriptive within-passage intervals. They cannot establish quality across tasks or independent prompts.

At 65,536 tokens the excess-loss interval was [-0.0440, +0.0418] nats and the excess-disagreement interval was [-3.91, +2.34] percentage points. The comparison did not flag excess deterioration.
At 131,072 tokens the excess-loss interval was [-0.0621, -0.0088] nats and the excess-disagreement interval was [-7.81, +3.91] percentage points. The comparison did not flag excess deterioration.

The operator reported switching to performance mode during the 128K history, 1K-width control. The report arrived at approximately 13:42 Pacific, after 98,304 active tokens. The 64K arms had completed. Clock and elapsed-time comparisons across this transition were excluded. The exact switch instant was not logged.

Process reads are server I/O counters across prompt evaluation and all 128 scores. Each width ran once at each reported history. Peaks are sampled whole-device framebuffer usage. The CUDA backend reported 110.48 GiB total GPU memory and nvidia-smi reported 96 GiB framebuffer capacity. [Scores and counters](long-quality.json) / [Device samples](long-quality-samples.csv.gz)

## Reproduction

Set $model to the first shard and choose unused output directories. The 64K runs used width order 8K, 2K, 1K. The conditional 128K sequence reverses that order.

```powershell
$env:DS4_N1X_DIRECT_EXPERT_IO = '1'
$env:DS4_N1X_SEED_EXPERTS = 'equal'
foreach ($width in @(8192,2048,1024)) {
    python native/windows/bench-prefill.py --case long-quality --history 65536 --context 250000 --model $model --rows $width --out "scratch/n1x-long-quality/65536-$width"
}
python native/windows/compare-long-quality.py scratch/n1x-long-quality 65536
```
