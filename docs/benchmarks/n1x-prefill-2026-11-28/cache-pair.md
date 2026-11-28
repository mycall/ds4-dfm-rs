# Prefill width and expert-cache budget on N1X

Two matched pairs ran in A–B then B–A order. A used 8,192 rows and a 40 GiB expert cache. B used 4,096 rows and 57.25 GiB. The GPU fit projections were 88.46 GiB and 88.40 GiB respectively. Four slots were configured at 250,000 tokens each. One slot served all four turns. Each run started a fresh process with equal expert seeding, direct reads, fixed scheduling and no drafter. The six-shard model, pinned source, build hashes and reduced-clock host configuration are recorded in the [parent report](README.md).

The opening history consists of the two pinned 8,192-token excerpts from the long-prompt fixture. The three follow-up questions and four fixed answers are in the benchmark. Replay sends each successive reference token in a one-row cached append. Every append reused its full preceding history. The one-step figures include the HTTP request and process I/O for each replay step. This measures one-row evaluation with controlled token IDs. Normal generation uses server-side sampling and can follow different expert routes.

| Metric | A1 · 8K | B1 · 4K | B2 · 4K | A2 · 8K |
|---|---:|---:|---:|---:|
| Sampled peak framebuffer use (GiB) | 89.94 | 89.75 | 90.04 | 90.22 |
| Cold prompt reads (GB) | 238.89 | 344.60 | 344.60 | 238.89 |
| Three cached follow-ups, prompt reads (GB) | 13.67 | 8.19 | 8.19 | 13.67 |
| 120 one-row steps, reads (GB) | 29.42 | 15.23 | 15.23 | 29.42 |
| Whole conversation reads (GB) | 281.97 | 368.03 | 368.03 | 281.97 |
| Prompt calls, elapsed (s) | 126.4 | 187.8 | 172.0 | 129.1 |
| One-row calls, elapsed (s) | 28.2 | 20.5 | 20.5 | 28.7 |

The 8K configuration saved 86.06 GB (23.4%) over the measured session. Both arms repeated their byte totals exactly. The larger cache saved reads on each of the four continuations, with the saving per token ranging from about 84 to 158 MB across turns.

The break-even estimate divides the extra prompt reads at 4K across the cold and cached turns by the mean read saving per forced step at 4K. It projects the same prompt mix and average continuation cost beyond the 120 steps measured. More cached turns or different routing would change the result.

| Pair | Extra prompt reads at 4K | Read saving per forced step at 4K | Projected crossover | Matching next-token predictions |
|---|---:|---:|---:|---:|
| A1 / B1 | 100.24 GB | 118.20 MB | 848 steps | 111/120 |
| A2 / B2 | 100.24 GB | 118.20 MB | 848 steps | 111/120 |

Only the forced input history is held identical. Per-step predictions are included to make numerical differences visible. Byte totals are Windows process read counters. Sampled peaks use the 96 GiB framebuffer counter. The CUDA backend reported 110.48 GiB total GPU memory. The individual timings are included for context. [Raw measurements](cache-pair.json) · [Device samples](cache-pair-samples.csv.gz)

## Reproduction

Set $model to the first GGUF shard and start with unused output directories. Use the N1X server built at fea686dc. Run each command to completion before starting the next.

```powershell
$env:DS4_N1X_DIRECT_EXPERT_IO = '1'
$env:DS4_N1X_SEED_EXPERTS = 'equal'
$env:LLAMA_ARG_LOG_VERBOSITY = '3'
python native/windows/bench-prefill.py --case cache-pair --context 250000 --rows 8192 --cache-mib 40960 --model $model --out scratch/cache-pair-A1
python native/windows/bench-prefill.py --case cache-pair --context 250000 --rows 4096 --cache-mib 58624 --model $model --out scratch/cache-pair-B1
python native/windows/bench-prefill.py --case cache-pair --context 250000 --rows 4096 --cache-mib 58624 --model $model --out scratch/cache-pair-B2
python native/windows/bench-prefill.py --case cache-pair --context 250000 --rows 8192 --cache-mib 40960 --model $model --out scratch/cache-pair-A2
```
