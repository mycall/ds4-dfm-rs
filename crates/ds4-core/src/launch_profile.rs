use crate::{
    minimax_h3::safetensors::{read_shard_with_types, Dtype, Shard},
    GgufFile,
};
use serde_json::Value;
use std::{
    fs::File,
    path::{Path, PathBuf},
    str::FromStr,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchProfile {
    Ds41f,
    Qwen38fnBest,
}

impl FromStr for LaunchProfile {
    type Err = String;
    fn from_str(name: &str) -> Result<Self, String> {
        match name {
            "ds41f" => Ok(Self::Ds41f),
            "qwen38fn-best" => Ok(Self::Qwen38fnBest),
            _ => Err(format!(
                "unknown profile {name:?}; choose ds41f or qwen38fn-best"
            )),
        }
    }
}

impl LaunchProfile {
    pub fn default_model(self) -> Result<PathBuf, String> {
        let root = std::env::home_dir()
            .ok_or("cannot locate home directory; supply -m MODEL")?
            .join("models");
        Ok(root.join(match self {
            Self::Ds41f => "deepseek-ai/DeepSeek-V4.1-Flash-1017/unsloth/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf",
            Self::Qwen38fnBest => "Qwen3.8-Flash-Next-W4A16-AutoRound-hybrid",
        }))
    }

    pub fn check_target(self, model: &Path) -> Result<(), String> {
        match self {
            Self::Ds41f => {
                let gguf = GgufFile::open(model).map_err(|e| format!("ds41f: {e}"))?;
                if gguf.get_string("general.architecture") != Some(b"deepseek41") {
                    return Err("ds41f requires the deepseek41 GGUF".into());
                }
            }
            Self::Qwen38fnBest if model.is_file() => {
                let gguf = GgufFile::open(model).map_err(|e| e.to_string())?;
                if gguf.get_string("general.architecture") != Some(b"qwen4exp")
                    || gguf.get_string("ds4.profile") != Some(b"qwen38fn-best")
                {
                    return Err("expected a native qwen38fn-best target GGUF".into());
                }
            }
            Self::Qwen38fnBest => {
                let config = read_config(model, "config.json")?;
                let quant = read_config(model, "quantization_config.json")?;
                let active = &config["quantization_config"];
                if active["quant_method"] != "gptq"
                    || active["bits"] != 4
                    || active["group_size"] != 128
                    || active["sym"] != true
                    || active["desc_act"] != false
                    || active["dynamic"]["+:.*lm_head$"]["bits"] != 8
                    || config["model_type"] != "qwen4_exp"
                    || quant["bits"] != 4
                    || quant["group_size"] != 128
                    || quant["sym"] != true
                    || quant["quant_method"] != "auto-round"
                    || quant["packing_format"] != "auto_round:auto_gptq"
                {
                    return Err("qwen38fn-best requires the symmetric group-128 AutoRound W4 Qwen3.8 Flash Next checkpoint".into());
                }
                let index = crate::minimax_h3::safetensors::read_index(
                    &model.join("model.safetensors.index.json"),
                )
                .map_err(|e| e.to_string())?;
                let shards: std::collections::BTreeSet<&str> =
                    index.weight_map.values().map(String::as_str).collect();
                let mut expected: Vec<String> = (1..=67)
                    .map(|i| format!("model-{i:05}-of-00067.safetensors"))
                    .collect();
                expected.push("model_extra_tensors.safetensors".into());
                if shards.len() != expected.len()
                    || expected.iter().any(|name| !shards.contains(name.as_str()))
                {
                    return Err(
                        "qwen38fn-best requires the 67 indexed W4 shards and MTP extras".into(),
                    );
                }
                for name in expected {
                    let path = model.join(name);
                    if !path.is_file() {
                        return Err(format!("missing indexed weight file {}", path.display()));
                    }
                }
            }
        }
        Ok(())
    }
}

fn read_config(dir: &Path, name: &str) -> Result<Value, String> {
    let path = dir.join(name);
    let file = File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_reader(file).map_err(|e| format!("{}: {e}", path.display()))
}

/// Inspect each indexed byte range without mapping weight payloads into RAM.
pub fn qwen_inventory(model: &Path) -> Result<String, String> {
    use crate::minimax_h3::safetensors::read_index;
    use std::collections::{BTreeMap, BTreeSet};

    if model.is_file() {
        let gguf = GgufFile::open(model).map_err(|e| e.to_string())?;
        let inv = crate::TensorInventory::from_file(model, &gguf).map_err(|e| e.to_string())?;
        return Ok(format!(
            "profile=qwen38fn-best gguf_tensors={} file_bytes={}",
            inv.tensors.len(),
            gguf.as_bytes().len()
        ));
    }
    let index =
        read_index(&model.join("model.safetensors.index.json")).map_err(|e| e.to_string())?;
    let files: BTreeSet<_> = index.weight_map.values().collect();
    let mut types = BTreeMap::new();
    let mut count = 0;
    let mut bytes = 0;
    for name in &files {
        if Path::new(name).file_name().and_then(|s| s.to_str()) != Some(name.as_str()) {
            return Err(format!("invalid shard name {name}"));
        }
        let shard = qwen_shard(&model.join(name))?;
        for t in shard.tensors {
            if index.weight_map.get(&t.name) != Some(*name) {
                return Err(format!("index disagrees with {name} for {}", t.name));
            }
            *types.entry(t.dtype.name()).or_insert(0u64) += 1;
            bytes += t.bytes();
            count += 1;
        }
    }
    if count != index.weight_map.len() {
        return Err(format!(
            "found {count} tensors for {} index entries",
            index.weight_map.len()
        ));
    }
    Ok(format!(
        "profile=qwen38fn-best shards={} tensors={count} weight_bytes={bytes} dtypes={types:?}",
        files.len()
    ))
}

fn qwen_shard(path: &Path) -> Result<Shard, String> {
    read_shard_with_types(path, |dtype| match dtype {
        "F8_E4M3" => Some(Dtype::F8E4m3),
        _ => Dtype::parse(dtype),
    })
    .map_err(|e| format!("{}: {e}", path.display()))
}

/// Repack the publisher's FP8 tensor payloads into the native page-cache layout.
pub fn prepare_ple(source: &Path, destination: &Path) -> Result<(), Box<dyn std::error::Error>> {
    use crate::minimax_h3::safetensors::Tensor;
    use std::{
        collections::BTreeMap,
        fs,
        io::{Read, Seek, SeekFrom, Write},
    };

    const PREFIX: &str = "model.language_model.layers.1.ple.ple_embedding.";
    let manifest = crate::ple::fp8_manifest();
    let mut parts: BTreeMap<usize, (PathBuf, Tensor)> = BTreeMap::new();
    let mut controls = BTreeMap::new();
    for i in 5..=37 {
        let path = source.join(format!("model-{i:05}-of-00131.safetensors"));
        let shard = qwen_shard(&path)?;
        for tensor in &shard.tensors {
            let Some(name) = tensor.name.strip_prefix(PREFIX) else {
                continue;
            };
            if let Some(id) = name
                .strip_prefix("ngram_embedding.shard_")
                .and_then(|s| s.strip_suffix(".weight"))
            {
                let id: usize = id.parse()?;
                if id >= 128
                    || tensor.dtype != Dtype::F8E4m3
                    || tensor.shape != [2_500_012, 160]
                    || parts.insert(id, (path.clone(), tensor.clone())).is_some()
                {
                    return Err(format!("invalid or duplicate PLE tensor {}", tensor.name).into());
                }
            } else {
                let (dtype, len) = match name {
                    "layer_multipliers" => (Dtype::I64, 3),
                    "ngram_heads_offsets" | "ngram_heads_vocab_sizes" => (Dtype::I64, 16),
                    "ngram_embedding.weight_scale" => (Dtype::Bf16, 1),
                    _ => continue,
                };
                if tensor.dtype != dtype || tensor.shape != [len] {
                    return Err(format!("invalid PLE control {}", tensor.name).into());
                }
                let mut data = vec![0; tensor.bytes() as usize];
                shard.read_data(tensor, &mut data)?;
                if controls.insert(name.to_owned(), data).is_some() {
                    return Err(format!("duplicate PLE control {name}").into());
                }
            }
        }
    }
    if parts.len() != 128 {
        return Err("incomplete FP8 PLE table".into());
    }
    for (source_key, manifest_key) in [
        ("layer_multipliers", "layer_multipliers"),
        ("ngram_heads_offsets", "per_head_offsets"),
        ("ngram_heads_vocab_sizes", "per_head_vocabulary_sizes"),
    ] {
        let expected: Vec<u8> = manifest[manifest_key]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|n| n.as_u64().unwrap().to_le_bytes())
            .collect();
        if controls.get(source_key) != Some(&expected) {
            return Err(format!("unexpected {source_key}").into());
        }
    }
    let scale = controls
        .get("ngram_embedding.weight_scale")
        .ok_or("missing FP8 scale")?;
    if scale != &[0x51, 0x39] {
        return Err("unexpected FP8 scale".into());
    }
    if destination.exists() {
        return Err(format!("destination already exists: {}", destination.display()).into());
    }
    let mut tmp_name = destination.as_os_str().to_os_string();
    tmp_name.push(format!(".partial-{}", std::process::id()));
    let staging = PathBuf::from(tmp_name);
    fs::create_dir(&staging)?;
    let write = || -> Result<(), Box<dyn std::error::Error>> {
        for f in manifest["physical_files"].as_array().unwrap() {
            let i = f["index"].as_u64().unwrap() as usize;
            let mut output = File::create_new(staging.join(f["path"].as_str().unwrap()))?;
            for id in i * 32..(i + 1) * 32 {
                let (path, tensor) = &parts[&id];
                let mut input = File::open(path)?;
                input.seek(SeekFrom::Start(tensor.file_offset))?;
                output.seek(SeekFrom::Start(
                    manifest["logical_parts"][id]["file_offset"]
                        .as_u64()
                        .unwrap(),
                ))?;
                let n = std::io::copy(&mut input.take(tensor.bytes()), &mut output)?;
                if n != tensor.bytes() {
                    return Err(format!("short read on {}", tensor.name).into());
                }
            }
            output.set_len(f["file_bytes"].as_u64().unwrap())?;
            output.flush()?;
        }
        fs::write(staging.join("ple-fp8-weight-scale.bf16.bin"), scale)?;
        fs::write(
            staging.join("ple-manifest.json"),
            serde_json::to_vec_pretty(&manifest)?,
        )?;
        fs::rename(&staging, destination)?;
        Ok(())
    };
    let result = write();
    if result.is_err() {
        fs::remove_dir_all(staging)?;
    }
    result
}

#[cfg(all(target_os = "windows", target_arch = "aarch64"))]
pub fn qwen_command(
    model: &Path,
    override_draft: Option<&str>,
    width: Option<u32>,
    backend: crate::Backend,
    one_shot: bool,
) -> Result<std::process::Command, String> {
    use crate::Backend;
    let target = if model.is_file() {
        model.to_owned()
    } else {
        LaunchProfile::Qwen38fnBest.check_target(model)?;
        model
            .parent()
            .ok_or("invalid model directory")?
            .join("qwen38fn-best-native/target.gguf")
    };
    let gguf = GgufFile::open(&target).map_err(|e| {
        format!(
            "{}: {e}; prepare the native Qwen GGUF first",
            target.display()
        )
    })?;
    if gguf.get_string("general.architecture") != Some(b"qwen4exp")
        || gguf.get_string("ds4.profile") != Some(b"qwen38fn-best")
    {
        return Err("qwen38fn-best requires the GGUF prepared from the W4A16 hybrid target".into());
    }
    let inventory = crate::TensorInventory::from_file(&target, &gguf)
        .map_err(|e| format!("{}: {e}", target.display()))?;
    let check = |name: &str, typ: u32, dims: &[u64]| -> Result<(), String> {
        if inventory
            .find(name)
            .is_some_and(|t| t.typ == typ && &t.dim[..t.ndim as usize] == dims)
        {
            Ok(())
        } else {
            Err(format!("unexpected or missing Qwen target tensor {name}"))
        }
    };
    check("output.weight", 8, &[2560, 248320])?;
    check("per_layer_token_embd.weight", 43, &[160, 320001536])?;
    let ple = inventory.find("per_layer_token_embd.weight").unwrap();
    // Type 43 in the N1X backend is one E4M3 byte per value. The ds41
    // engine's own type table gives this ID a different block size.
    if !ple
        .abs_offset
        .checked_add(ple.elements)
        .is_some_and(|end| end <= gguf.as_bytes().len() as u64)
    {
        return Err("truncated Qwen FP8 PLE table".into());
    }
    for layer in 0..48 {
        for (proj, dims) in [
            ("up", [2560, 640, 512]),
            ("gate", [2560, 640, 512]),
            ("down", [640, 2560, 512]),
        ] {
            check(&format!("blk.{layer}.ffn_{proj}_exps.weight"), 2, &dims)?;
        }
    }
    drop(gguf);
    let draft = override_draft
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| target.with_file_name("dflash2.gguf"));

    let mut cmd = std::process::Command::new(
        std::env::current_exe()
            .map_err(|e| e.to_string())?
            .with_file_name("ds4-gguf-server.exe"),
    );
    cmd.arg(if one_shot {
        "--native-one-shot"
    } else {
        "--native-profile"
    })
    .arg(std::process::id().to_string())
    .arg("-m")
    .arg(&target);
    if let Some(width) = width {
        if !(1..=7).contains(&width) {
            return Err("Qwen DFlash2 requires 1..7 draft tokens".into());
        }
        let g = GgufFile::open(&draft).map_err(|e| format!("{}: {e}", draft.display()))?;
        let layers = g
            .get_array("dflash.target_layers")
            .and_then(|a| g.array_le_u32s(&a).ok());
        if g.get_string("general.architecture") != Some(b"dflash")
            || g.get_u32("dflash.embedding_length") != Some(2560)
            || layers.as_deref() != Some(&[6, 16, 26, 36, 46])
        {
            return Err("drafter is incompatible with Qwen3.8 Flash Next DFlash2".into());
        }
        crate::TensorInventory::from_file(&draft, &g)
            .map_err(|e| format!("{}: {e}", draft.display()))?;
        cmd.arg("-md").arg(&draft).args([
            "--spec-type",
            "draft-dflash2",
            "--spec-draft-n-max",
            &width.to_string(),
        ]);
    }
    match backend {
        Backend::Cuda => {
            cmd.args([
                "-ngl",
                "all",
                "-ot",
                r"per_layer_token_embd\.weight=CPU",
                "-fa",
                "on",
                "-ctk",
                "f8_e4m3",
                "-ctv",
                "f8_e4m3",
            ]);
        }
        Backend::Cpu => {
            cmd.args(["--device", "none", "-ngl", "0", "--spec-draft-ngl", "0"]);
        }
        _ => return Err("Qwen on N1X supports CUDA or CPU".into()),
    }

    Ok(cmd)
}
