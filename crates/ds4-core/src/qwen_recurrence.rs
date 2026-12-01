//! FP32 workspace operators for the dense Qwen v3.1 recurrent adapter.

use crate::minimax_h3::safetensors::{read_shard, Dtype, Shard};
use crate::qwen35::{LIN_HEAD_DIM, LIN_K_HEAD, LIN_V_HEAD};
use std::path::Path;

const HIDDEN: usize = 5120;
const RANK: usize = 128;
const CORE_LAYERS: usize = 16;
const CORE_START: usize = 24;
const BASE_LAYERS: usize = 64;
const TRAINED_PASSES: usize = 4;
const LORA_RANK: usize = 16;
const LORA_SCALE: f32 = 32.0 / LORA_RANK as f32;
const GDN_KEY_HEADS: usize = LIN_K_HEAD as usize;
const GDN_VALUE_HEADS: usize = LIN_V_HEAD as usize;
const GDN_HEAD_DIM: usize = LIN_HEAD_DIM as usize;

type Result<T> = std::result::Result<T, String>;

pub struct Adapter {
    weights: Shard,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Visit {
    physical_layer: usize,
    cache_slot: usize,
    pass: usize,
}

impl Visit {
    pub fn physical_layer(self) -> usize {
        self.physical_layer
    }

    pub fn cache_slot(self) -> usize {
        self.cache_slot
    }

    /// Recurrent pass zero is the original decoder, including the prelude and coda.
    pub fn pass(self) -> usize {
        self.pass
    }
}

pub struct VisitPlan {
    total: usize,
}

impl VisitPlan {
    pub fn new(total: usize) -> Result<Self> {
        if !(1..=TRAINED_PASSES).contains(&total) {
            return Err("unsupported Qwen visit count".into());
        }
        Ok(Self { total })
    }

    /// Inference order. Every visit gets a separate recurrent state or KV slot.
    pub fn visits(&self) -> impl Iterator<Item = Visit> + '_ {
        let end = CORE_START + CORE_LAYERS;
        (0..end)
            .map(|layer| (layer, 0))
            .chain(
                (1..self.total)
                    .flat_map(move |pass| (CORE_START..end).map(move |layer| (layer, pass))),
            )
            .chain((end..BASE_LAYERS).map(|layer| (layer, 0)))
            .enumerate()
            .map(|(cache_slot, (physical_layer, pass))| Visit {
                physical_layer,
                cache_slot,
                pass,
            })
    }
}

impl Adapter {
    pub fn open(path: &Path) -> Result<Self> {
        let weights = read_shard(path).map_err(|e| e.to_string())?;
        if weights.tensors.len() != 682 || weights.tensors.iter().any(|t| t.dtype != Dtype::F32) {
            return Err("expected the dense Qwen v3.1 FP32 adapter inventory".into());
        }
        Ok(Self { weights })
    }

    /// Provide workspace weights in GGML dimension order for a selected visit count.
    /// Projection and normalization weights are shared across visits.
    pub fn workspace_weights(
        &self,
        total: usize,
        mut upload: impl FnMut(&str, &[usize], &[f32]) -> Result<()>,
    ) -> Result<()> {
        VisitPlan::new(total)?;
        for pass in 1..total {
            let entry = self.entry(pass, total)?;
            if pass == 1 {
                upload("entry.norm_state", &[HIDDEN], &entry.norm_state)?;
                upload("entry.norm_anchor", &[HIDDEN], &entry.norm_anchor)?;
                upload("entry.a", &[2 * HIDDEN, RANK], &entry.projection.a)?;
                upload("entry.b", &[RANK, HIDDEN], &entry.projection.b)?;
            }
            upload(
                &format!("entry.{pass}.state_gain"),
                &[HIDDEN],
                &entry.state_gain,
            )?;
            upload(
                &format!("entry.{pass}.mix_gain"),
                &[HIDDEN],
                &entry.mix_gain,
            )?;

            for layer in 0..CORE_LAYERS {
                let mixer = self.mixer(layer, pass, total)?;
                if pass == 1 {
                    upload(&format!("mix.{layer}.norm"), &[HIDDEN], &mixer.norm)?;
                    upload(
                        &format!("mix.{layer}.a"),
                        &[HIDDEN, RANK],
                        &mixer.projection.a,
                    )?;
                    upload(
                        &format!("mix.{layer}.b"),
                        &[RANK, HIDDEN],
                        &mixer.projection.b,
                    )?;
                }
                upload(&format!("mix.{layer}.{pass}.gain"), &[HIDDEN], &mixer.gain)?;
                upload(
                    &format!("mix.{layer}.{pass}.residual_gain"),
                    &[HIDDEN],
                    &mixer.residual_gain,
                )?;
            }
        }
        Ok(())
    }

    /// Upload conditioned LoRA matrices using logical decoder layer names.
    /// The base visit stays stock. Coda weights are shared across all exits.
    pub fn lora_weights(
        &self,
        total: usize,
        mut upload: impl FnMut(&str, &[usize], &[f32]) -> Result<()>,
    ) -> Result<()> {
        let schedule = VisitPlan::new(total)?;
        if total == 1 {
            return Ok(());
        }
        for visit in schedule.visits() {
            let physical = visit.physical_layer();
            let pass = visit.pass();
            let (family, layer, conditioning) = if pass > 0 {
                ("core_steps", physical - CORE_START, Some((pass, total)))
            } else if physical >= CORE_START + CORE_LAYERS {
                ("coda", physical - CORE_START - CORE_LAYERS, None)
            } else {
                continue;
            };
            let prefix = format!("{family}.{layer}.");
            for tensor in &self.weights.tensors {
                let Some(key) = tensor.name.strip_suffix(".lora_a") else {
                    continue;
                };
                let Some(projection) = key.strip_prefix(&prefix) else {
                    continue;
                };
                let projection = projection.strip_prefix("layer.").unwrap_or(projection);
                let mut lora = self.lora(key, conditioning)?;
                lora.remap_gdn(projection)?;
                for (suffix, (shape, weights)) in ["a", "b"].into_iter().zip(lora.weights()) {
                    upload(
                        &format!("layer.{}.{projection}.{suffix}", visit.cache_slot()),
                        &shape,
                        weights,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Prepare the anchor mixer for a zero-based recurrent pass.
    pub fn entry(&self, pass: usize, total: usize) -> Result<WorkspaceEntry> {
        let (pass, remaining) = pass_slots(pass, total)?;
        let prefix = "workspace_entry.";
        let gain = self.condition(
            prefix,
            ["g_state_base", "g_state_pass", "g_state_rem"],
            pass,
            remaining,
        )?;
        Ok(WorkspaceEntry {
            norm_state: self.tensor("workspace_entry.norm_s.weight", &[HIDDEN])?,
            norm_anchor: self.tensor("workspace_entry.norm_a.weight", &[HIDDEN])?,
            projection: self.projection(prefix, "entry", 2 * HIDDEN)?,
            state_gain: gain.into_iter().map(f32::tanh).collect(),
            mix_gain: self.condition(
                prefix,
                ["g_mix_base", "g_mix_pass", "g_mix_rem"],
                pass,
                remaining,
            )?,
        })
    }

    pub fn mixer(&self, layer: usize, pass: usize, total: usize) -> Result<CrossPassMixer> {
        if layer >= CORE_LAYERS {
            return Err("core layer index outside the adapter".into());
        }
        let (pass, remaining) = pass_slots(pass, total)?;
        let prefix = format!("core_steps.{layer}.mixer.");
        Ok(CrossPassMixer {
            norm: self.tensor(&format!("{prefix}norm.weight"), &[HIDDEN])?,
            projection: self.projection(&prefix, "mix", HIDDEN)?,
            gain: self.condition(
                &prefix,
                ["gamma", "gamma_pass", "gamma_rem"],
                pass,
                remaining,
            )?,
            residual_gain: self.condition(
                &prefix,
                ["delta_kappa", "dkappa_pass", "dkappa_rem"],
                pass,
                remaining,
            )?,
        })
    }

    /// Prepare a BF16 LoRA projection. Coda projections have no pass conditioning.
    pub fn lora(&self, key: &str, pass: Option<(usize, usize)>) -> Result<LoRA> {
        let a_name = format!("{key}.lora_a");
        let b_name = format!("{key}.lora_b");
        let dimension = |name: &str, axis| {
            self.weights
                .find(name)
                .and_then(|t| t.shape.get(axis).copied())
                .filter(|d| (1..=17408).contains(d))
                .map(|d| d as usize)
                .ok_or_else(|| format!("invalid LoRA dimensions for {name}"))
        };
        let input = dimension(&a_name, 1)?;
        let output = dimension(&b_name, 0)?;
        let mut a = self.tensor(&a_name, &[LORA_RANK, input])?;
        let mut b = self.tensor(&b_name, &[output, LORA_RANK])?;
        let mut gate = [1.0; LORA_RANK];
        if let Some((pass, total)) = pass {
            let (pass, remaining) = pass_slots(pass, total)?;
            for (name, index) in [("pass_delta", pass), ("rem_delta", remaining)] {
                let values = self.tensor(&format!("{key}.{name}"), &[7, LORA_RANK])?;
                for (gain, &value) in gate.iter_mut().zip(&values[index * LORA_RANK..]) {
                    *gain += value;
                }
            }
        }
        a.iter_mut().for_each(|x| *x = bf16_round(*x));
        for row in b.chunks_exact_mut(LORA_RANK) {
            for (x, gain) in row.iter_mut().zip(gate) {
                *x = bf16_round(*x * (gain * LORA_SCALE));
            }
        }
        Ok(LoRA {
            input,
            projection: Projection { a, b },
        })
    }

    fn tensor(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let tensor = self
            .weights
            .find(name)
            .ok_or_else(|| format!("missing adapter tensor {name}"))?;
        if !tensor
            .shape
            .iter()
            .copied()
            .eq(shape.iter().map(|&d| d as u64))
        {
            return Err(format!("invalid adapter tensor shape for {name}"));
        }
        let mut bytes = vec![0; tensor.bytes() as usize];
        self.weights
            .read_data(tensor, &mut bytes)
            .map_err(|e| e.to_string())?;
        Ok(bytes
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect())
    }

    fn condition(
        &self,
        prefix: &str,
        names: [&str; 3],
        pass: usize,
        remaining: usize,
    ) -> Result<Vec<f32>> {
        let [base, by_pass, by_remaining] = names.map(|name| format!("{prefix}{name}"));
        let mut gain = self.tensor(&base, &[HIDDEN])?;
        for (name, slot) in [(&by_pass, pass), (&by_remaining, remaining)] {
            let slots = self
                .weights
                .find(name)
                .and_then(|t| t.shape.first())
                .copied()
                .unwrap_or(0) as usize;
            if slots == 0 || slots > 8 {
                return Err(format!("invalid conditioning slots for {name}"));
            }
            let weights = self.tensor(name, &[slots, HIDDEN])?;
            let offset = slot.min(slots - 1) * HIDDEN;
            for (gain, &weight) in gain.iter_mut().zip(&weights[offset..]) {
                *gain += weight;
            }
        }
        Ok(gain)
    }

    fn projection(&self, prefix: &str, name: &str, width: usize) -> Result<Projection> {
        Ok(Projection {
            a: self.tensor(&format!("{prefix}{name}_a"), &[RANK, width])?,
            b: self.tensor(&format!("{prefix}{name}_b"), &[HIDDEN, RANK])?,
        })
    }
}

fn pass_slots(pass: usize, total: usize) -> Result<(usize, usize)> {
    if pass == 0 || pass >= total || total > TRAINED_PASSES {
        return Err("invalid recurrent pass for this checkpoint".into());
    }
    Ok((pass - 1, total - 1 - pass))
}

struct Projection {
    a: Vec<f32>,
    b: Vec<f32>,
}

impl Projection {
    fn forward(&self, input: &[f32]) -> Vec<f32> {
        project(&self.b, &project(&self.a, input))
    }
}

fn project(matrix: &[f32], input: &[f32]) -> Vec<f32> {
    matrix
        .chunks_exact(input.len())
        .map(|row| row.iter().zip(input).map(|(&w, &v)| w * v).sum())
        .collect()
}

fn bf16_round(value: f32) -> f32 {
    let bits = value.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

pub struct LoRA {
    input: usize,
    projection: Projection,
}

impl LoRA {
    // The GGUF converter transposes grouped V heads into tiled broadcast order.
    // Apply the same permutation on the adapter's affected matrix axis.
    fn remap_gdn(&mut self, name: &str) -> Result<()> {
        let qk = 2 * GDN_KEY_HEADS * GDN_HEAD_DIM;
        let values = GDN_VALUE_HEADS * GDN_HEAD_DIM;
        let (offset, head_dim, axis) = match name {
            "linear_attn.in_proj_qkv" => (qk, GDN_HEAD_DIM, &mut self.projection.b),
            "linear_attn.in_proj_a" | "linear_attn.in_proj_b" => (0, 1, &mut self.projection.b),
            "linear_attn.out_proj" => {
                if self.input != values {
                    return Err("invalid GDN output-projection width".into());
                }
                for row in self.projection.a.chunks_exact_mut(values) {
                    let original = row.to_vec();
                    for (dst, src) in gdn_permutation(GDN_HEAD_DIM).enumerate() {
                        row[dst] = original[src];
                    }
                }
                return Ok(());
            }
            _ => return Ok(()),
        };
        if axis.len() != (offset + GDN_VALUE_HEADS * head_dim) * LORA_RANK {
            return Err("invalid GDN input-projection width".into());
        }
        let tail = &mut axis[offset * LORA_RANK..];
        let original = tail.to_vec();
        for (dst, src) in gdn_permutation(head_dim).enumerate() {
            tail[dst * LORA_RANK..(dst + 1) * LORA_RANK]
                .copy_from_slice(&original[src * LORA_RANK..(src + 1) * LORA_RANK]);
        }
        Ok(())
    }

    /// GGML dimensions for the folded BF16 matrices, with values represented as FP32.
    pub fn weights(&self) -> [([usize; 2], &[f32]); 2] {
        [
            ([self.input, LORA_RANK], &self.projection.a),
            (
                [LORA_RANK, self.projection.b.len() / LORA_RANK],
                &self.projection.b,
            ),
        ]
    }

    /// Reference BF16 delta before adding to the base projection.
    pub fn delta(&self, values: &[f32]) -> Result<Vec<f32>> {
        if values.len() != self.input {
            return Err("LoRA input width must match its projection".into());
        }
        let input: Vec<_> = values.iter().copied().map(bf16_round).collect();
        let mut low_rank = project(&self.projection.a, &input);
        low_rank.iter_mut().for_each(|x| *x = bf16_round(*x));
        Ok(project(&self.projection.b, &low_rank)
            .into_iter()
            .map(bf16_round)
            .collect())
    }
}

fn gdn_permutation(head_dim: usize) -> impl Iterator<Item = usize> {
    let repeats = GDN_VALUE_HEADS / GDN_KEY_HEADS;
    (0..GDN_VALUE_HEADS * head_dim).map(move |dst| {
        let tiled_head = dst / head_dim;
        let grouped_head = tiled_head % GDN_KEY_HEADS * repeats + tiled_head / GDN_KEY_HEADS;
        grouped_head * head_dim + dst % head_dim
    })
}

fn rms(row: &[f32], eps: f32) -> f32 {
    (row.iter().map(|&x| x * x).sum::<f32>() / row.len() as f32 + eps).sqrt()
}

fn norm(row: &[f32], weights: &[f32]) -> Vec<f32> {
    let scale = rms(row, 1e-5).recip();
    row.iter()
        .zip(weights)
        .map(|(&x, &w)| x * scale * w)
        .collect()
}

pub struct WorkspaceEntry {
    norm_state: Vec<f32>,
    norm_anchor: Vec<f32>,
    projection: Projection,
    state_gain: Vec<f32>,
    mix_gain: Vec<f32>,
}

impl WorkspaceEntry {
    // Pinned reference layers.py:315; casting to the model activation dtype belongs to the caller.
    pub fn forward(&self, anchor: &[f32], state: &[f32]) -> Result<Vec<f32>> {
        if anchor.len() != HIDDEN || state.len() != HIDDEN {
            return Err("workspace input width must match the adapter".into());
        }
        let mut input = norm(state, &self.norm_state);
        let scale = rms(anchor, 1e-6) / rms(&input, 1e-6);
        input.extend(norm(anchor, &self.norm_anchor));
        let mut delta = self.projection.forward(&input);
        for i in 0..HIDDEN {
            delta[i] = anchor[i]
                + self.state_gain[i] * (input[i] * scale - anchor[i])
                + self.mix_gain[i] * delta[i];
        }
        Ok(delta)
    }
}

pub struct CrossPassMixer {
    norm: Vec<f32>,
    projection: Projection,
    gain: Vec<f32>,
    residual_gain: Vec<f32>,
}

/// RMS-matched previous-visit extrapolation for the v3.1 evaluation.
/// Pass zero weight for the plain exit or for positions outside thinking.
pub fn loopcd_exit(last: &mut [f32], previous: &[f32], omega: f32) -> Result<()> {
    if last.len() != HIDDEN || previous.len() != HIDDEN || !omega.is_finite() {
        return Err("invalid dense Qwen LoopCD inputs".into());
    }
    if omega == 0.0 {
        return Ok(());
    }
    let target = rms(last, 1e-6);
    for (value, &prior) in last.iter_mut().zip(previous) {
        *value += omega * (*value - prior);
    }
    let scale = target / rms(last, 1e-6);
    last.iter_mut().for_each(|value| *value *= scale);
    Ok(())
}

impl CrossPassMixer {
    // Pinned reference layers.py:387.
    pub fn forward(&self, current: &[f32], previous: &[f32]) -> Result<Vec<f32>> {
        if current.len() != HIDDEN || previous.len() != HIDDEN {
            return Err("mixer input width must match the adapter".into());
        }
        let mut delta = self.projection.forward(&norm(previous, &self.norm));
        for i in 0..HIDDEN {
            delta[i] = current[i] + self.residual_gain[i] * current[i] + self.gain[i] * delta[i];
        }
        Ok(delta)
    }
}
