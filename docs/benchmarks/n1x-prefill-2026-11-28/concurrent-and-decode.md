# Two active chats and long answers on N1X

All HTTP comparisons use the native ARM64 Windows server from afac4275, pinned llama.cpp 244640b7 and the six-shard DeepSeek V4.1 Flash UD-IQ2_XXS model. Each HTTP arm starts a fresh process with direct reads and equal expert seeding. The two-chat case loads four pinned 8K excerpts in different orders on each slot to build two 64K histories. The decode case uses the same corpus to hold continuation tokens fixed across cache sizes. Read counts come from the server process. Memory peaks are whole-device framebuffer samples. CUDA reported 110.48 GiB total GPU memory. Elapsed times describe the runs under the operator's power settings. [Build and fixture details](README.md)

## Two active chats

Two slots were each configured for 250,000 tokens. Both submitted a distinct cold 65,536-token history together and requested 32 greedy tokens. Both used the same 8,192-row total batch ceiling and 40 GiB expert cache. The second phase extended slot 0 by 32,768 tokens. Slot 1 sent a short cached request after five seconds, deliberately replaced its history on the next request, then extended the replacement three times. Each peer requested 12 tokens. The client awaited each peer before sending its successor. Each slot's traced prompt admissions sum to the prompt rows reported by the API for every task.

| Fixed / live / live / fixed | Fixed scheduling | Live, 2,000 ms |
|---|---:|---:|
| Reads for both cold chats | 1,660.93 GB | 1,668.21 GB |
| Reads for extension and five peer requests | 444.00 GB | 472.90 GB |
| Extension rows admitted before peer's first admission | 24,580 | 8,193 |
| Peers receiving a first token before extension completed | 1/5 | 2/5 |
| First peer time to first token | 149.52-152.08 s | 34.86-35.22 s |
| Extension elapsed | 158.22-160.87 s | 176.14-177.26 s |
| Peak framebuffer use | 87.36-87.39 GiB | 87.39-87.56 GiB |

Each scheduling policy repeated its byte counts exactly. Both 32-token cold outputs and the eight-token long extension matched across policies. The first two peers matched at eight and six of their twelve generated positions. The last three peers matched at all twelve. Both policies reused 65,532 rows on the first cached peer, zero on the deliberate miss, then 65, 70 and 75. With live scheduling the long request received a wide turn after eight narrow turns. With either policy, the first cold chat reached 65,532 rows by the time the other cold chat received its first four. Cold requests arrived together. The first user's decode steps shared turns with the second prefill.

A private Rust policy trial let each of two long prefills contribute up to 4,096 rows to the shared 8,192-row batch. At the first point when both chats had received rows, their counts were 4,096/8,192 and 4,096/4,096 in the two runs. Both saw their first tokens at 547-588 seconds. The retained live policy delivered the first chat's first token at 291-293 seconds and the second's at 581 seconds. Cold-pair reads changed from 1,668.21 GB to 1,660.62-1,660.97 GB. The split made partial progress visible to the scheduler earlier, but pushed the first user-visible reply much later and gave no consistent improvement to the last reply across the two runs. Keep the existing policy. For two long chats, keep the full 8K ceiling. The cache comparison below uses the memory saved by configuring two slots. Enable the live controller when short arrivals or decoding peers have priority.

The backend's no-allocation fit projection for two 250K slots and a 40 GiB cache was 85.34 GiB at 8K and 122.90 GiB at 16K. The 16K projection exceeds the 110.48 GiB CUDA total reported at startup.

## Recommended two-chat setting

For this model with two active long chats, use 8,192 rows, a 46 GiB GPU expert cache and a 2,000 ms controller budget when one chat may decode while another prefills. The best controlled comparison produced identical prompt admissions and tokens across these two cache budgets. Increasing the cache saved 140.02 GB of process reads (6.54%) across the full session at a cost of about 6 GiB more framebuffer usage.

| Matched live runs | 40 GiB cache | 46 GiB cache |
|---|---:|---:|
| Cold 64K pair | 1,668.21 GB | 1,567.08 GB |
| 32K extension and five peers | 472.90 GB | 434.00 GB |
| Total | 2,141.11 GB | 2,001.09 GB |
| Peak framebuffer use | 87.27 GiB | 93.25 GiB |
| Minimum sampled available Windows physical / commit memory | 8.75 / 46.94 GiB | 8.72 / 40.83 GiB |

Two independent simultaneous-arrival 46 GiB runs each read 1,995.34 GB, with framebuffer peaks of 93.29-93.31 GiB. In those runs the second slot received a full batch first. A final 40 GiB control reproduced the earlier 2,141.11 GB. For its 46 GiB partner we delayed slot 1 submission by 250 ms during the first wide batch. Both requests still overlapped. All 93 traced admissions then matched in slot, row count, position and slice. All 132 generated IDs matched, including the prefix miss and subsequent hits. Use 40 GiB if other applications need the additional framebuffer headroom. The framebuffer counter has a 96 GiB capacity on this machine. CUDA reports 110.48 GiB total GPU memory. [Windows memory samples](two-chat-host-memory.csv.gz)

```powershell
$env:LLAMA_ARG_MOE_CACHE_MIB = '47104'
$env:DS4_N1X_PREFILL_ROWS = '8192'
$env:DS4_N1X_PREFILL_TARGET_MS = '2000'
.\ds4-n1x.ps1 start -MaxSeqs 2 -Context 250000
```

## Long fixed continuations

Four fresh four-slot servers ran in wide / large cache / large cache / wide order. Each replayed the same 16,384-token cold prompt, three cached follow-up questions and four fixed 256-token continuations from the pinned document fixtures. Every one-row evaluation reused the complete preceding history. These are controlled continuation steps, with one HTTP call per step. The earlier 120-step replay used shorter, different answers. [Earlier matched pair](cache-pair.md)

| Four-turn session | 8K rows / 40 GiB cache | 4K rows / 57.25 GiB cache |
|---|---:|---:|
| All prompt reads | 261.58 GB | 359.36 GB |
| 1,024 continuation steps | 331.49 GB | 198.48 GB |
| Whole session reads | 593.08 GB | 557.84 GB |
| Peak framebuffer use | 90.49-90.51 GiB | 90.28 GiB |

The larger cache saved 35.23 GB over this workload (5.94%). Its cumulative read deficit at 256, 512 and 768 completed steps was 78.29, 43.56 and 0.91 GB. The fourth turn's cached prompt put the larger cache ahead before its continuation started. Both arms repeated their totals in reverse order. The earlier projected 848-step crossover depended on the prompt mix and the expert routes of its first 120 steps. The observed crossover here is a turn boundary.

The two cache configurations predicted the same top token on 986 of 1,024 fixed continuation steps.

## Long natural generation

The single-sequence native draft benchmark used the same six-shard target, a 68 GiB expert cache, learned seeding and 32K slot context. The prompt asked for a worked crash-safe write-ahead log tutorial. Each mode received the same 75 rendered input tokens and used its complete 1,024-token budget. Plain, DSpark and DFly2 ran in forward and reverse order in fresh processes. Both drafters verified at most five proposals per round. These process counters include initialization and inference. The separate 1,024-step cache comparison above measures request phases within the running HTTP server.

| Mode | Accepted / proposed | Verification or decode rounds | Process reads (GB) | Observed decode (s) |
|---|---:|---:|---:|---:|
| Plain | n/a | 1,023 | 186.13 | 87.13-88.61 |
| DSpark | 656 / 1,834 | 367 | 246.78 | 85.52-87.13 |
| DFly2 | 630 / 1,964 | 393 | 252.77-252.92 | 115.08-116.03 |

Each mode reproduced its output and acceptance on repeat. The two drafters produced the same 1,024 tokens. Both verified traces reproduced all 1,024 tokens and the accepted counts in target-only replay. Plain greedy decoding first differed at token 66, so its traffic reflects a different continuation. DSpark reduced target rounds but increased whole-process reads by 32.6% on this prompt. DFly2 spent 26.28-26.94 seconds drafting versus 2.69-2.73 for DSpark. Use plain decode for this prose workload when read traffic matters. The short-prompt code results give a separate workload where DSpark helped. [Draft benchmark and replay instructions](../../../native/windows/dfly2-bench/README.md) · [Raw runs, prompt, proposals and replays](long-draft-runs.json.gz)

## N1X compiler and API checks

Clang selected Cortex-X925 for both the deployed native setting and NVIDIA's explicit maximum-performance target. Recompiling the actual expert-cache and sampler translation units with -mcpu=cortex-x925+crypto produced identical bytes in all .text sections to the deployed -mcpu=native build. Fixing SVE width to 128 bits also left every expert-cache instruction unchanged. In the sampler, it changed two of 339 function sections: construction of the standard-library discrete distribution and sorting in the penalties backend. Greedy selection and top-k code bytes were identical. The earlier complete CUDA sampling test supplies the end-to-end evidence on NEON top-k. [CPU instruction tests](../n1x-cache-policies.md) and [NVIDIA guide review](README.md#original-n1x-review)

On six captured real full-vocabulary log-probability vectors from the 64K and 128K quality runs, the public llama distribution sampler drew from the top 40 candidates in each vector. Each fresh invocation made 300,000 seeded draws and every variant produced the same token checksum. Twelve matched pairs in stock/fixed/fixed/stock order gave median Windows thread cycle counts of 225.71 versus 225.46 per draw. Fixed 128-bit SVE won seven of twelve pairs. This test found no repeatable advantage large enough to justify a sampler flag change for serving. The compiler test kept arithmetic flags fixed. [Object code hashes and CPU samples](compiler-and-reads.json)

## Expert reads at 8K width

In a private build, NVTX ranges surrounded read submission, completion of the oldest staged read and synchronization before reusing a pinned copy slot. Nsight Systems 2026.5.2 captured CUDA and NVTX in a 25-second slice of the 16,384-token cold prompt, starting 28 seconds after launching the four-slot server. CPU sampling and context-switch tracing were disabled. Intersect the host ranges with gaps in the union of recorded kernels, copies and memsets for the same server PID. The overlap measures exposed host waits while this process had no recorded device work. It includes OS wake-up and scheduling costs. The two captures per depth are partial windows and contain different operation counts.

| In-flight reads | Pinned slots | Idle overlap during read completion | Idle overlap during read issue | Cold prefill, two unprofiled runs |
|---:|---:|---:|---:|---:|
| 2 | 3 | 13.11, 13.77 s | 0.78, 0.82 s | 76.39, 80.42 s |
| 3 | 4 | 13.84, 13.84 s | 0.91, 0.96 s | 76.50, 78.22 s |

The fresh unprofiled runs used depth 2 / 3 / 3 / 2 order, the same 40 GiB cache and 8K batch, and 12 greedy output tokens. All four read exactly 242,648,169,776 bytes and generated the same token IDs. The extra 16 MiB pinned staging slot did not consistently reduce exposed waits or complete the prompt earlier. Retain the two-read ring. Build the private depth-three variant by changing slots from three to four and depth from two to three in ds41_expert_upload.hpp. The [profiling patch](expert-read-nvtx.patch) adds the NVTX ranges. Apply with git apply --unidiff-zero in a disposable checkout and add the CUDA include directory to the C++ compiler search path. For the capture, launch the resulting server with nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --delay=28 --duration=25. Submit the 16K-token long fixture to slot 0 as soon as the health endpoint is ready. The unprofiled A/B uses the normal header with just those two constants varied. [Read counts, capture metrics and binary hashes](compiler-and-reads.json) and [raw interval data](read-window-intervals.csv.gz)

## Reproduction

Set `$model` to the first GGUF shard and use a fresh output directory for each arm. Two-chats configures two slots. Long-answers configures four. The gzip JSON contains the raw continuations, per-step read counts, request timings and per-slot trace records. [Measurements](concurrent-and-decode.json.gz) and [framebuffer, clock and I/O samples](concurrent-and-decode-samples.csv.gz)

```powershell
$env:DS4_N1X_DIRECT_EXPERT_IO = '1'
$env:DS4_N1X_SEED_EXPERTS = 'equal'
python native/windows/bench-prefill.py --case two-chats --model $model --rows 8192 --cache-mib 40960 --admission-trace --out scratch/two-fixed
python native/windows/bench-prefill.py --case two-chats --model $model --rows 8192 --cache-mib 40960 --target-ms 2000 --admission-trace --out scratch/two-live
python native/windows/bench-prefill.py --case two-chats --model $model --rows 8192 --cache-mib 47104 --target-ms 2000 --peer-delay-ms 250 --admission-trace --out scratch/two-live-46
python native/windows/bench-prefill.py --case long-answers --model $model --rows 8192 --cache-mib 40960 --out scratch/answers-wide
python native/windows/bench-prefill.py --case long-answers --model $model --rows 4096 --cache-mib 58624 --out scratch/answers-cache
```

To reproduce the speculative runs, set the target and sidecar paths as in the draft benchmark README. Use its run.ps1 with -Mode plain, dspark or dfly2, -Tokens 1024, -Repeats 1, -CacheMiB 69632, -DraftMax 5 and -Context 32768. Supply the following exact -Prompt value and reverse the order for the second pass. For each drafter use -Mode replay, -Tokens 1024 and its first-pass JSONL as -ReplayLog.

> Write a detailed 1,500-word engineering tutorial on implementing a crash-safe write-ahead log for a small database. Walk through transactions, group commit, fsync ordering, recovery, checkpoints, and testing. Use a concrete sequence of records, values, and crash points, with pseudocode and a worked recovery example.
