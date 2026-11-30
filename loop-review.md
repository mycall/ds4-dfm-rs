# Layer-loop review on N1X

**Decision:** Does repeating a block in DeepSeek-V4.1-Flash-1017 increase the fraction of tasks answered correctly within a given wall-clock deadline? Also report accuracy at a generous output cap, so the reader can distinguish better answers from faster completion. The primary target is the Windows ARM64 N1X DeepSeek path. Inkling VarLoop and the Qwen retrofit have different weights and execution paths.

## Start here

1. **For an evidence review**, read the historical baseline below and the section for the assigned question. Check its linked source and look for matching raw results. Label each conclusion **measured**, **inferred**, or **untested**. Deliver the short report at the end. A request to review the evidence can be answered without building or loading a model.
2. **For an experiment**, start with item 1 and the stock/plain pair in item 2. Use a development pilot to verify scoring, effective loop depth, cache behavior, and timing before spending a full run on a candidate. Run the selected comparison to completion and record where its evidence lives. Follow the repository’s task-specific instructions, including the pinned YoungAi reference for ds41 behavior, before changing the port. [Repository instructions](AGENTS.md)
3. **Choose the next item from the result.** Items 1–2 form the first round. Try item 3 when block placement is the open question. Choose item 4 when repeat cost limits a promising configuration, or item 5 when quality limits it and training is in scope. Items 6–8 answer separate drafting, deployment, and porting questions. This order avoids a sweep over every combination.

### Historical baseline

The November 26, 2026 depth sweep used UD-IQ2_XXS, one active slot, a 64 GiB GPU expert cache, and plain decoding. On AC, stock versus one repeat of layers 15–18 gave **75.17 versus 68.16 prefill tok/s** and **10.53 versus 9.57 decode tok/s**. At those decode rates, a looped answer needs about 9.1% fewer tokens to break even on generation time alone. Each depth had one timing run. Power changed during the 48-layer run, and the 52-layer run used battery. All depths scored 12/12 on ARC. Use these as historical observations for that artifact and workload. [N1X depth and context results](docs/benchmarks/n1x-cache-policies.md#repeated-deepseek-layers-and-active-context)

For a local audit, the original workspace has `scratch/n1x-loop-review/extended/loop-optimization-depth.csv` for workload timings and power, and `scratch/n1x-loop-review/arc-paired.csv` for item-level layer-range comparisons. Scratch data may be absent in another checkout. Use the tracked report for published numbers and identify any claim that needs the missing rows.

## 1. Establish the paired benchmark

**Input.** Select direct-answer tasks, verifiable reasoning problems, and long-context questions that require an earlier detail. On development items, choose the scorer, a wall-clock deadline, and tight and generous output-token caps. Freeze them before evaluating held-out items. Reuse the ARC scorer for its four-choice and cold-replay checks. Natural answers need a scorer that accepts complete responses. [Existing ARC scorer](native/windows/eval-layer-loop.py)

**Method.** Use the same item IDs, prompts, sampler settings, and per-item seeds for both arms. Alternate configurations across fresh starts on AC with the same build, weights, cache budget, warm-up, request order, and active slots. Record effective settings and artifact identifiers once per run. Keep two workloads separate.

| Workload | Record | Use |
|---|---|---|
| Natural completion | Item ID, cap, correctness, stop reason, output tokens, time to first token, total wall time | Fraction of **all** items correct by deadline, total accuracy, paired wins/losses, and cap hits. Include timeouts in the denominator. |
| Fixed token sequence | Prefill and decode times at identical token IDs and context lengths, absolute tok/s and repeat ranges | Estimate the engine cost without variation from different output lengths or continuations. |

**Decision.** Confirm the pilot produces comparable rows for both arms. Use fresh repeats to estimate timing variation and paired uncertainty over items for quality. If plausible outcomes include both a useful gain and a meaningful loss, report the result as inconclusive and identify which additional pairs would resolve it. [Measurement playbook](docs/prefill-decode-optimization-playbook.md)

## 2. Test LoopCD at the exit and whether it saves a pass

**Scope.** Use zero-based inclusive layers 15–18, ordinary attention, and plain decode. A *visit* includes the original execution. `DS4_N1X_LOOP_REPEATS` counts extra visits. Apply the range and repeat settings before model load and verify the effective depth in the log. [Loop controls](README.md#experimental-deepseek-layer-looping-on-n1x)

| Configuration | Range / extra repeats | Visits / logical layers | Comparison |
|---|---|---|---|
| Stock | Both settings unset | 1 / 40 | Serving baseline |
| Plain loop | 15–18 / 1 | 2 / 44 | Against stock for the value of replay |
| LoopCD | 15–18 / 1, proposed exit enabled | 2 / 44 | Against plain loop for the effect of the exit alone |
| Deeper plain loop | 15–18 / 2 | 3 / 48 | Against two-visit LoopCD to test saving a pass |

**Method.** Stock and both plain loops use existing controls. LoopCD requires implementation. First identify the residual state consumed by the next DeepSeek block. At the same block boundary and token position, test `h_final + ω × (h_final − h_previous)`. Check the zero-weight control and a known-state calculation, then check cold prefill against incremental decoding. Use the explicit-layer-copy fixture for ordinary replay. Tune a small positive weight on development items and freeze it for the comparison. The Qwen project's 0.15 at three visits is a reference value. [Loop fixture](native/windows/test_layer_loop.py) · [LoopCD paper](https://arxiv.org/abs/2610.02185) · [Qwen evaluations](https://blog.tiltastech.com/projects/looped-qwen38-recurrent-depth/)

**Decision.** Report three paired results separately: bare replay against stock, LoopCD against the same-depth plain loop, and two-visit LoopCD against the deeper plain loop. Include temporary memory and prefill cost. A same-depth quality gain justifies further study. A serving recommendation also needs the comparison with stock.

## 3. Select the layer range

**Method.** Inspect the historical range results first. On the new development tasks, compare a single extra visit over 11–14, 15–18, and 19–22 with the ordinary exit. Hold width and repeat count fixed and measure each range’s actual cost. Different blocks can have different attention and expert work.

**Decision.** Select a range on development data. Confirm it on fresh held-out items against stock and the original 15–18 range. If LoopCD helped in item 2, recheck its same-depth effect at the selected range. Repeated tuning on previously scored items turns those items into development data.

## 4. Profile repeat cost and choose one change

**Method.** Trace a representative request first. Separate prefill from decode and compare the first and second visits at short and long occupied contexts. Attribute time to indexing, attention, expert computation, and expert loads. Pick the row below with the largest measured opportunity.

| Evidence in the trace | Smallest useful comparison | Check for a tradeoff |
|---|---|---|
| A repeated block rebuilds costly sparse indices | Reuse the first visit’s positions for that block, keeping second-pass queries and KV | Time saved, overlap of selected positions, long-context retrieval quality |
| The next visit reloads recently evicted experts | Retain those weights through the repeat at the same cache budget | Reads saved, displacement elsewhere, whole-request time |
| Routed expert work dominates even with shared weights | On the repeat only, compare the checkpoint’s normal expert count with one smaller fixed count. Specify which router weights are retained and how they are scaled. | Actual reduction in expert time and bytes, routing stability, held-out quality. Consider a token-dependent count only if fixed-count data show a useful tradeoff. |
| Compressed global KV dominates memory or bandwidth | Share first-pass global KV while retaining the repeated visit’s local KV | Peak memory per context, long-frontier retrieval accuracy, end-to-end time |

**Decision.** Keep each A/B to one policy change. Weight residency can preserve model arithmetic. Reusing attention or reducing routed experts changes the model’s predictions. For those changes, compare teacher-forced loss on identical continuations and task quality, including long frontiers. Measure the host’s numerical noise floor for arithmetic changes. Remeasure end-to-end without the profiler and report both costs and gains before selecting another change. [N1X expert-cache results](docs/benchmarks/n1x-cache-policies.md#repeated-deepseek-layers-and-active-context) · [GLM attention design](https://z.ai/blog/glm-5.4?lang=en)

## 5. Train a re-entry adapter if quality is the limit

**Method.** Freeze the base checkpoint and keep stock and bare replay as controls. At the selected interval, compare a learned gate with a mixer that also receives the saved state from the block entrance. Initialize the adapter to reproduce bare replay. Give the trained variants identical data and training budgets.

**Decision.** Select on development data and score the fixed adapter on held-out items. Report accuracy, natural answer length, time to a correct answer, and memory cost. This question involves training DeepSeek-specific weights. [Frozen Qwen retrofit](https://github.com/jasontitus/loopedqwen) · [GLM gated updates](https://z.ai/blog/glm-5.4?lang=en)

## 6. Test speculative throughput after choosing the target

**Method.** Fix target weights, loop depth, and exit. Compare plain decode with a compatible drafter on the same tasks. Record proposed and accepted tokens, draft and verification time, and delivered tok/s. If low acceptance explains a material loss, calibrate the draft head on looped outputs and compare at the same draft depth.

**Decision.** Check the target sampling contract with greedy and sampled requests. Judge the drafter by whole-request time at the selected target quality. [Speculative sampling contract](docs/speculative-sampling.md) · [Qwen calibration](https://blog.tiltastech.com/projects/looped-qwen38-recurrent-depth/)

## 7. Compare precision and depth for a deployment choice

**Method.** Use two available quantizations of the same checkpoint. On each, run stock and the selected loop. Hold context, sampler, and cache budget fixed. Record resident memory, expert reads, fixed-continuation loss, and task outcomes.

**Decision.** Compare the smaller looped artifact directly with the larger stock artifact. If extra memory could improve expert caching, measure the increased cache budget as a separate run. [Qwen low-bit experiments](https://github.com/jasontitus/loopedqwen)

## 8. Reproduce Qwen when reviewing a Qwen port

**Method.** Pin the Qwen base, adapter, tokenizer, and reference runtime. Save prompt IDs and frontier logits for one, two, and three visits. Toggle LoopCD at fixed depth. Include prompt processing and incremental decoding.

**Decision.** Use those fixtures to identify the first divergence in a ds4 Qwen implementation before comparing task scores or speed. Qwen reproduction has the highest priority when the assignment is validating that port. [Reference implementation](https://github.com/jasontitus/loopedqwen) · [Released adapter](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B)

## Report and handoff

Keep one short record per comparison. Another reviewer should be able to resume from the raw rows without rereading the full campaign.

| Field | What to record |
|---|---|
| Question and scope | Item number, target artifact/build, baseline, variant, and single changed variable |
| Evidence | Source or raw-results path, paired item count, missing rows, power and cache conditions |
| Outcome | Measured absolute rates and ranges, correct counts by deadline, paired wins/losses, and observed costs |
| Decision | Keep, drop, or inconclusive for the specified workload. Label unmeasured ideas as untested and explain any inference. |
| Resume point | Smallest remaining comparison that could change the decision, plus the input or implementation it needs |
