# DFlash block drafting

## Applicability and state

Match the sidecar to the target's hidden taps, projection layout, vocabulary, mask token and position scheme. Beam DFlash2 projects five target layers into one FP16 context ring per draft layer. MiMo DFlash has a separate implementation. Use the artifact contract for accepted widths and lanes. [Beam DFlash2](../../models/beam-vq.md#dflash2-speculative-decoding) · [MiMo VQ](../../models/mimo2-vq.md)

## Prefill and decode

Populate the tapped context during target forwards. Beam embeds the anchor and masks, attends bidirectionally within the block and to recent context, then verifies the proposed prefix in the target. Uncommitted ring rows above Beam's frontier are overwritten before a read. Preserve stop/control boundaries and check continuation after every possible cut.

## Validated and rejected techniques

Beam's selector margin can shorten an expensive verify. In 521 ungated trials, proposals below margin 1 were accepted 33% of the time, above margin 6 at 98%. On five chat prompts at `391b0bf1`, draft 7 with margin 2 reached 32.03 tok/s against 26.23 without the drafter. Misses clustered too weakly for a back-off policy, which lost 7% on chat. Raw prose also gave a different tradeoff. [Measurements and limits](../../models/beam-vq.md)

On Windows N1X, Qwen Flash Next replay moves three of DFlash2's five feature captures. An isolated build remapped them to the original block boundaries. Draft width two on that replay accepted 81.8% at temperature zero and 74.0% at 0.7 and cut wall time by 39.6% on six pilot requests. Stock gained 35.8% from drafting on the same requests. All arms returned the correct final answers, with changed greedy reasoning on both targets. Matched-prefix probes found token divergence on both targets. All 24 extending-request probes matched the cold next token, including warm continuations that reused accepted drafts. The instrumented pilot measured 53.08 ms per target verification forward for stock and 58.74 ms for replay. The cause of token divergence remains open. [Pilot, artifact and build](../../evidence/experiments/n1x-layer-loop-2026-11-30.md#qwen-flash-next)

## Numerical constraints and performance bound

Compare committed tokens against target rows at the same width, then score the generated sequence with a teacher-forced one-row target against its own measured numerical variability. Measure the extra tap cost during prefill. At `dab8bd75`, Beam's 12–15 ms draft plus 70–130 ms verify had to amortize against an ordinary ~44 ms step. Verify cost rises with the union of routed experts. [Beam gate and timing](../../models/beam-vq.md)

## Implementation and evidence

[Beam draft layout](../../../crates/ds4-core/src/beam_vq/dflash2.rs) · [Beam gate](../../../crates/ds4-cli/examples/beam_mtp_gate.rs) · [MiMo draft forward](../../../ds4_mimo2_dflash.inc) · [MiMo attention test](../../../tests/mimo2_dflash_attn.cu) · [Sampled coverage](../../serving/speculative-sampling.md#validation)
