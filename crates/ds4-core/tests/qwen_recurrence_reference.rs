// Keep the host-only reference runnable on Windows without linking the CUDA backends.
#[path = "../src/file_at.rs"]
mod file_at;
#[path = "../src/minimax_h3/safetensors.rs"]
pub mod safetensors;
mod minimax_h3 {
    pub use crate::safetensors;
}
#[allow(dead_code)]
#[path = "../src/qwen35.rs"]
mod qwen35;
#[path = "../src/qwen_recurrence.rs"]
mod qwen_recurrence;

use qwen_recurrence::{loopcd_exit, Adapter, VisitPlan};
use serde::Deserialize;
use std::{collections::HashSet, env, fs, path::Path};

#[derive(Deserialize)]
struct Case {
    total: usize,
    visit: usize,
    layer: usize,
    entry: Vec<f32>,
    mixer: Vec<f32>,
    core_lora: Vec<f32>,
    coda_lora: Vec<f32>,
    exit: Vec<f32>,
}

#[test]
fn allocates_visits_independently() {
    let dense = VisitPlan::new(1).unwrap();
    assert_eq!(dense.visits().count(), 64);
    let repeat = VisitPlan::new(3).unwrap();
    let schedule: Vec<_> = repeat
        .visits()
        .map(|visit| (visit.physical_layer(), visit.cache_slot(), visit.pass()))
        .collect();
    assert_eq!(schedule.len(), 96);
    assert_eq!(schedule[24], (24, 24, 0));
    assert_eq!(schedule[40], (24, 40, 1));
    assert_eq!(schedule[56], (24, 56, 2));
    assert_eq!(schedule[72], (40, 72, 0));
    assert_eq!(schedule[95], (63, 95, 0));
}

#[test]
#[ignore = "requires the pinned trained adapter"]
fn prepares_all_trained_passes() {
    let directory = env::var("DS4_QWEN_WORKSPACE_REFERENCE").unwrap();
    let path = Path::new(&directory).join("native-adapter.safetensors");
    let adapter = Adapter::open(&path).unwrap();
    let shard = safetensors::read_shard(&path).unwrap();
    let mut core = Vec::new();
    let mut coda = Vec::new();
    for key in shard
        .tensors
        .iter()
        .filter_map(|tensor| tensor.name.strip_suffix(".lora_a"))
    {
        if key.starts_with("core_steps.") {
            core.push(key);
        } else {
            assert!(key.starts_with("coda."));
            coda.push(key);
        }
    }
    assert_eq!(core.len(), 96);
    assert_eq!(coda.len(), 72);
    for total in 2..=4 {
        let mut names = HashSet::new();
        adapter
            .workspace_weights(total, |name, shape, values| {
                assert!(names.insert(name.to_owned()));
                assert_eq!(shape.iter().product::<usize>(), values.len());
                assert!(values.iter().all(|x| x.is_finite()));
                Ok(())
            })
            .unwrap();
        assert_eq!(names.len(), 52 + 34 * (total - 1));
        let mut projections = HashSet::new();
        adapter
            .lora_weights(total, |name, shape, values| {
                let layer = name.split('.').nth(1).unwrap().parse::<usize>().unwrap();
                assert!((40..40 + 16 * (total - 1) + 12).contains(&layer));
                assert!(projections.insert(name.to_owned()));
                assert_eq!(shape.iter().product::<usize>(), values.len());
                Ok(())
            })
            .unwrap();
        assert_eq!(
            projections.len(),
            2 * (core.len() * (total - 1) + coda.len())
        );
    }
}

#[test]
#[ignore = "requires the pinned trained adapter"]
fn tiling_matches_base_conversion() {
    let directory = env::var("DS4_QWEN_WORKSPACE_REFERENCE").unwrap();
    let path = Path::new(&directory).join("native-adapter.safetensors");
    let adapter = Adapter::open(&path).unwrap();
    let names = ["in_proj_a", "in_proj_b", "in_proj_qkv", "out_proj"];
    let originals = names.map(|name| {
        adapter
            .lora(
                &format!("core_steps.0.layer.linear_attn.{name}"),
                Some((1, 2)),
            )
            .unwrap()
    });
    let mut seen = 0;
    adapter
        .lora_weights(2, |name, shape, tiled| {
            let Some(name) = name.strip_prefix("layer.40.linear_attn.") else {
                return Ok(());
            };
            let (name, side) = name.rsplit_once('.').unwrap();
            let slot = names.iter().position(|&x| x == name).unwrap();
            let index = usize::from(side == "b");
            let (expected_shape, grouped) = originals[slot].weights()[index];
            assert_eq!(shape, expected_shape);
            let grouped_head = |head: usize| (head % 16) * 3 + head / 16;
            for (offset, &actual) in tiled.iter().enumerate() {
                let expected = match (name, side) {
                    ("in_proj_a" | "in_proj_b", "b") => {
                        grouped[grouped_head(offset / 16) * 16 + offset % 16]
                    }
                    ("in_proj_qkv", "b") if offset / 16 >= 4096 => {
                        let v = offset / 16 - 4096;
                        grouped[(4096 + grouped_head(v / 128) * 128 + v % 128) * 16 + offset % 16]
                    }
                    ("out_proj", "a") => {
                        let v = offset % 6144;
                        grouped[offset - v + grouped_head(v / 128) * 128 + v % 128]
                    }
                    _ => grouped[offset],
                };
                assert_eq!(actual, expected);
            }
            seen += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(seen, 8);
}

#[test]
#[ignore = "optional export for the native graph parity probe"]
fn stage_native_weights() {
    use std::io::{BufWriter, Write};

    let Ok(output) = env::var("DS4_QWEN_NATIVE_WEIGHTS") else {
        return;
    };
    let directory = env::var("DS4_QWEN_WORKSPACE_REFERENCE").unwrap();
    let source = Path::new(&directory).join("native-adapter.safetensors");
    let adapter = Adapter::open(&source).unwrap();
    for total in [2, 3] {
        let path = Path::new(&output).join(format!("adapter-t{total}.f32"));
        let mut weights = BufWriter::new(fs::File::create_new(path).unwrap());
        let mut index = serde_json::Map::new();
        let mut offset = 0_u64;
        let mut emit = |name: &str, shape: &[usize], values: &[f32]| {
            assert_eq!(shape.iter().product::<usize>(), values.len());
            assert!(index
                .insert(
                    name.to_owned(),
                    serde_json::json!({ "shape": shape, "offset": offset })
                )
                .is_none());
            let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            weights.write_all(&bytes).map_err(|e| e.to_string())?;
            offset += bytes.len() as u64;
            Ok(())
        };
        adapter.workspace_weights(total, &mut emit).unwrap();
        adapter.lora_weights(total, &mut emit).unwrap();
        weights.flush().unwrap();
        let path = Path::new(&output).join(format!("adapter-t{total}.json"));
        serde_json::to_writer(fs::File::create_new(path).unwrap(), &index).unwrap();
    }
}

#[test]
#[ignore = "requires the pinned trained adapter and generated reference rows"]
fn matches_trained_workspace() {
    let directory = env::var("DS4_QWEN_WORKSPACE_REFERENCE").unwrap();
    let directory = Path::new(&directory);
    let adapter = Adapter::open(&directory.join("native-adapter.safetensors")).unwrap();
    let cases: Vec<Case> =
        serde_json::from_slice(&fs::read(directory.join("workspace-reference.json")).unwrap())
            .unwrap();
    assert_eq!(cases.len(), 3);
    let anchor: Vec<_> = (0..5120).map(|i| (i % 33 - 16) as f32 / 32.0).collect();
    let previous: Vec<_> = (0..5120).map(|i| (i % 57 - 28) as f32 / 32.0).collect();
    for case in cases {
        let mut exit = anchor.clone();
        loopcd_exit(&mut exit, &previous, 0.15).unwrap();
        assert_eq!(exit.len(), case.exit.len());
        assert!(exit
            .iter()
            .zip(&case.exit)
            .all(|(a, b)| (a - b).abs() < 2e-5));
        for (key, pass, expected) in [
            (
                "core_steps.0.layer.linear_attn.in_proj_a",
                Some((case.visit, case.total)),
                case.core_lora,
            ),
            ("coda.0.linear_attn.in_proj_a", None, case.coda_lora),
        ] {
            let actual = adapter.lora(key, pass).unwrap().delta(&anchor).unwrap();
            assert_eq!(actual.len(), expected.len());
            let max = actual
                .iter()
                .zip(expected)
                .map(|(a, e)| (a - e).abs())
                .fold(0.0, f32::max);
            println!("{key} max_abs={max}");
            assert!(max < 2e-5);
        }
        let entry = adapter
            .entry(case.visit, case.total)
            .unwrap()
            .forward(&anchor, &previous)
            .unwrap();
        let mixer = adapter
            .mixer(case.layer, case.visit, case.total)
            .unwrap()
            .forward(&anchor, &previous)
            .unwrap();
        for (actual, expected) in [(entry, case.entry), (mixer, case.mixer)] {
            assert_eq!(actual.len(), expected.len());
            let max = actual
                .iter()
                .zip(expected)
                .map(|(a, e)| (a - e).abs())
                .fold(0.0, f32::max);
            println!(
                "visits={} pass={} layer={} max_abs={max}",
                case.total, case.visit, case.layer
            );
            assert!(max < 2e-5);
        }
    }
}
