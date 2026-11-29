# N1X prefill width and live scheduling

Windows ARM64 RTX Spark N1X, driver 621.24, CUDA 13.5.37. The six-shard DeepSeek-V4.1-Flash-1017 Unsloth UD-IQ2_XXS ran with direct expert reads, equal cache seeding and no drafter. The comparison uses the operator's reduced clock settings throughout. Device clocks varied with the work. Each arm started a fresh server with four slots and a 40 GiB expert cache. File and SSD caches followed their normal Windows behavior.

At server startup the CUDA backend reported 113,136 MiB (110.48 GiB) total GPU memory. On the same machine, nvidia-smi reported a 98,304 MiB (96 GiB) framebuffer. All sampled GPU peaks in this report use the framebuffer counter. The runs did not sample free CUDA allocation capacity at peak.

The two 2,048-row controls differed by 37.67 seconds with the same inputs, outputs and process read counts. Use seconds to describe these runs. Repeatable differences in bytes, row admissions and cache reuse carry more weight for the design decision.

## Static width

The CUDA server accepts a startup ceiling in `DS4_N1X_PREFILL_ROWS`. The default is 2,048. Valid ceilings are 1,024, 2,048, 4,096, 8,192 and 16,384 rows. The existing aggregate-context scaling still reduces the physical microbatch above 1,048,576 total context tokens. Above 524,288 total tokens the 16,384 preset uses an 8,192 ceiling before that scaling. Startup reports the requested, logical and physical widths. Budget the expert cache, scratch and KV together.

Four different 4,096-token prompts arrived together and generated eight greedy tokens each. The two fixed-width comparisons ran in opposite order. All four completions and every process read total repeated within each width.

| Rows | Process reads for all clients | All clients complete, two runs | Peak sampled GPU memory |
|---:|---:|---:|---:|
| 2,048 | 708.98 GB | 352.84, 315.17 s | about 64 GiB |
| 4,096 | 430.19 GB | 204.55, 201.03 s | about 73 GiB |

On one cold 16,384-token prompt with four slots configured, process reads fell from 402.97 GB at 4,096 rows to 242.65 GB at 8,192 and 149.26 GB at 16,384. The last width ran only with the smaller slot context. Reads include the 12-token generation. Peak memory below is sampled whole-device usage. The fit projection uses the pinned backend's no-allocation graph measurement with the same options.

| Requested tokens per slot | Rows | Prefill time | Peak GPU memory |
|---:|---:|---:|---:|
| 250,000 | 4,096 | 196.93 s | 72.81 GiB |
| 250,000 | 8,192 | 119.23 s | 90.21 GiB |
| 250,000 | 16,384 | Excluded by fit projection | 123.76 GiB projected |
| 32,768 | 4,096 | 178.83 s | 54.65 GiB |
| 32,768 | 8,192 | 117.40, 119.10 s | about 58 GiB |
| 32,768 | 16,384 | 84.46, 85.33 s | about 68 GiB |

Doubling width from 8K to 16K at the smaller slot context saved 38% of process read bytes. The fourfold jump from 4K to 16K roughly doubled prefill throughput in these runs. At the larger context, 8K left under 6 GiB of framebuffer headroom at the sampled peak. A different expert-cache size, drafter or competing GPU allocation changes that margin. At 32,768 tokens per slot, the reported decode phase for the 12-token continuations ranged from 2.30 to 2.80 seconds across widths. This short sample leaves long-generation performance open.

The [matched width and expert-cache comparison](cache-pair.md) trades prefill scratch for a larger cache at the same measured GPU footprint and breaks down reads across a four-turn replay.

## Output checks

On the same 16,384-token history, each width scored eight teacher-forced continuation tokens. The table compares each arm with 2,048 rows. KL uses the complete next-token distribution at the first position, normalized over 129,280 tokens. The NLL column averages the eight reference-token losses. The 1,024-row control gives a same-host reference for sensitivity to chunking.

| Rows | Frontier KL from 2K | Mean NLL | Change in mean NLL | Top tokens matching 2K |
|---:|---:|---:|---:|---:|
| 1,024 | 0.037894 | 1.60043 | +0.06400 | 8/8 |
| 2,048 | 0 | 1.53643 | +0.00000 | 8/8 |
| 4,096 | 0.012128 | 1.53608 | -0.00035 | 8/8 |
| 8,192 | 0.012758 | 1.43795 | -0.09848 | 8/8 |
| 16,384 | 0.0081447 | 1.45015 | -0.08628 | 8/8 |

All wider widths had lower frontier KL than the 1K control. Mean loss at 8K and 16K moved farther than the absolute control difference, in the direction of higher probability for the reference tokens. The 4K and 8K long-context greedy runs first differed at generated token seven. These eight teacher-forced positions measure a small local sample. Production defaults remain at 2,048 rows with fixed scheduling.

The [long-context output comparison](long-quality.md) extends the teacher-forced test to 128 scored positions at each measured active history.

## Live controller

The startup ceiling reserves GPU scratch. The optional Rust controller changes how many new text rows each slot may contribute to the next batch. It reads elapsed time and row counts from the server's existing synchronized prefill measurements. It takes a quarter-weight moving average of rows/ms for samples with at least 128 rows. A lone long prompt and competing long prefills retain the full width.

When a peer's remaining prompt fits its share of the configured time budget, the other slots can contribute up to that many rows. A decoding peer gets a turn with at most one prompt row per other slot. After eight consecutive narrow turns the controller allows a full-width turn. Before the first measured rate it uses 512 aggregate rows to classify a short peer. On a new turn, the previous slot length provides an optimistic reuse estimate for scheduling only. The existing server validates the actual prefix and owns token positions, checkpointing and KV updates.

The controller runs at batch boundaries. A new arrival can still wait for a large batch already in flight. The millisecond setting controls scheduling sensitivity. Speculation, media, adapters, shared parent/child work and unsplittable operations use the existing scheduler.

The tested high-context configuration can be started from PowerShell with the following settings.

```powershell
$env:LLAMA_ARG_MOE_CACHE_MIB = '40960'
$env:DS4_N1X_PREFILL_ROWS = '8192'
$env:DS4_N1X_PREFILL_TARGET_MS = '2000'
.\ds4-n1x.ps1 start -Context 250000 -MaxSeqs 4
```

Leave the target variable unset for fixed-width scheduling. Changes take effect on the next server start.

The late five-token request arrived during the first 8,192-row batch of a 32K-to-64K extension. In the revised controller's trace the long prompt reached position 40,960, advanced by 5, 4, 1, 1 and 1 rows while the peer was active, then resumed at 8,192 rows. The same sequence occurred when the five new tokens followed an 8,192-token cached peer history. In both cases the benchmark records the per-task row admissions alongside the API cache counts.

An earlier controller sized each narrow batch directly from the wide-batch rate. It advanced the long prompt by 608 rows while the short peer was active. Across the mixed requests its sampled process read increase was about 580 GB, against about 399 GB for fixed width. The retained policy advanced 12 rows during contention and read 410.06 GB across the cold-peer pair of requests. The original two sampled deltas omit up to one telemetry interval at either end. Small MoE batches amortize each expert read across fewer rows.

The cached-peer comparison ran live first and fixed second. Fixed scheduling had admitted 65,532 long-prompt rows by the time it first admitted the peer. Live scheduling admitted the peer alongside the next five long rows, at position 40,965. The peer got a turn 24,567 long-prompt rows earlier. Both configurations reused the same 32,768 long-prefix tokens, 8,192 peer tokens and 65,539 follow-up tokens. All three completions matched across policies.

| Cached-peer workload | Fixed 8K | Live, 8K ceiling |
|---|---:|---:|
| Process reads during overlapping requests | 400.03 GB | 406.79 GB |
| Time to peer's first token | 215.02 s | 53.31 s |
| Long request elapsed | 221.95 s | 229.00 s |

The live run used 1.69% more process read bytes. The cold-peer runs showed the same direction in observed time to first token (213.02 s fixed and 54.22 s live). On that prompt, two of the four short greedy output tokens changed. The long and follow-up completions matched. The cold and cached comparisons each have one retained controller run per condition. The controls verify the scheduler's effect on row admission and expose the latency/traffic tradeoff. Elapsed times describe these individual runs.

## Original N1X review

The serving executable and all twelve DLLs in its N1X release directory have PE machine type 0xAA64 (native ARM64). The compile commands for the server context, sampler, expert cache and GGML CPU backend specify /O2 and -mcpu=native. On this host Clang resolves native to cortex-x925 and defines RCpc, atomics, NEON, dot product, I8MM, SVE and SVE2. The ABI, build and compiler chapters apply to producing and checking those artifacts. The follow-up [compiler, read-overlap, concurrency and decode measurements](concurrent-and-decode.md) include explicit recompilation against the guide flags and a fixed-SVE sampler trial. [Windows on ARM](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/windowsarmosn1x.html), [ARM64 variants](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/arm64ecvsarm64.html), [porting choices](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/portingx86x64toarm64ec.html), [build systems](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/build.html), [compiler flags](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/compilerflags.html).

GetSystemCpuSetInformation returned efficiency class 0 for logical processors 0-4 and 10-14, and class 1 for 5-9 and 15-19. Thread counts of 8, 10 and 12 leave placement to Windows. The CPU review led to the thread-count control below. The deployed read ring stores an OVERLAPPED structure and a manual-reset event per slot, waits for GetOverlappedResult before upload, and waits for each CUDA copy event before reusing the pinned buffer. These ownership transfers use Windows and CUDA synchronization. The scheduling trial changes admission counts on the server thread. The earlier [sampler and CPU instruction trials](../n1x-cache-policies.md) measured the native SIMD paths. The running server loaded the ARM64 CUDA driver and the driver-provided nvapia64.dll and nvapia64_impl.dll. The serving EXE, llama-server-impl, llama and ggml-cuda have no direct NVAPI, Vulkan or OpenGL imports. The process module snapshot contained no Vulkan or OpenGL loader. The row-width and read-depth hypotheses came from the serving workload. [CPU details](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/cpuspecific.html), [SIMD](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/simd.html), [memory ordering](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/memorder.html), [Vulkan and OpenGL](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/vk-gl.html), [NVAPI](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/nvapi.html).

## Original review controls

**Expert reads.** With the 2,048-row baseline, three outstanding reads and four pinned staging slots used the same 708.98 GB of process reads as the existing two-read, three-slot ring. The deeper ring took 318.68 and 320.13 s, between the two baseline observations. In a separate two-deep instrumented build, the oldest of two staged reads was pending at 96,247 of 97,000 submission checks. At none of those checks was the newer event already signaled. These are instantaneous event polls. The production ring remains two deep.

To reproduce the depth experiment, build a separate checkout with `slots = 4` and `depth = 3` in `native/windows/ds41_expert_upload.hpp`, then run the four-client workload below at 2,048 rows. For the event counts, poll both manual-reset read events with zero timeout immediately before finishing the oldest read when both queued slots have staging data. The instrumented arm logged cumulative counts every 1,000 qualifying checks.

**CPU threads.** On the text probe, 8, 10 and 12 threads agreed on both top tokens. Mean next-token loss across those two positions was 7.283, 7.412 and 7.492 respectively. On a second, synthetic four-token prompt the 12-thread prefill selected token 28 and the other counts selected 200. All six runs selected token 200 after the teacher-forced append. The lower counts took less time in both phases, with identical scores on repeat runs at each count. These two short probes leave long-context CPU quality and throughput unqualified. The launcher retains 12 threads. The one-shot executable also accepts `--threads 8` or `--threads 10`.

## Reproduction

Use the first shard as `$model` and an empty output directory for each run. The fixtures use token-ID hashes from the [four-prefill manifest](../n1x-four-prefills/inputs.json). `four` takes the first 4,096 tokens of each source. `long` and `quality` concatenate the first two sources. `mixed` concatenates all four for a 32K prefix, then extends it to 64K. The late request starts five seconds after the extension starts. Each run owns and closes its test process.

```powershell
.\ds4-n1x.ps1 build
python native/windows/bench-prefill.py --model $model --case four --rows 2048 --out scratch/four-2k
python native/windows/bench-prefill.py --model $model --case four --rows 4096 --out scratch/four-4k
python native/windows/bench-prefill.py --model $model --case long --rows 8192 --context 250000 --out scratch/long-8k
python native/windows/bench-prefill.py --model $model --case quality --rows 8192 --context 32768 --out scratch/score-8k
python native/windows/bench-prefill.py --model $model --case mixed --rows 8192 --cached-peer --admission-trace --out scratch/fixed
python native/windows/bench-prefill.py --model $model --case mixed --rows 8192 --cached-peer --admission-trace --target-ms 2000 --out scratch/live
python native/windows/bench-cpu-threads.py --model $model --fixture text
python native/windows/bench-cpu-threads.py --model $model --fixture synthetic
```

The source baseline was `75742743`, with llama.cpp pinned at `244640b7`. The first width and queue sweeps used private binaries built from that baseline. Their fixtures, per-request observations, process and physical read deltas, and GPU telemetry are in the [measurements](measurements.json) and [raw samples](samples.csv.gz). Physical read deltas cover the Windows system's disks. GPU samples are nominally two seconds apart.
