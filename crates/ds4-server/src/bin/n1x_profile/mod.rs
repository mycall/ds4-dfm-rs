use ds4_core::{Backend, MaxSeqs, MtpMode, ServingRequest};
use ds4_server::ServerConfig;
use std::path::Path;

pub(super) fn serve(
    model: &Path,
    cfg: &ServerConfig,
    req: &ServingRequest,
    backend: Backend,
    flags: &[String],
    threads: i32,
    override_draft: Option<&str>,
) -> Result<i32, String> {
    for flag in flags {
        if !matches!(
            flag.as_str(),
            "--profile"
                | "-m"
                | "--model"
                | "--model-id"
                | "--host"
                | "--port"
                | "--listen"
                | "--backend"
                | "--cuda"
                | "-c"
                | "--ctx"
                | "--max-seqs"
                | "--mtp"
                | "--mtp-mode"
                | "--mtp-draft"
                | "-t"
                | "--threads"
                | "--check-config"
                | "--no-update-check"
        ) {
            return Err(format!(
                "{flag} is unsupported by the native N1X Qwen serving profile"
            ));
        }
    }
    let width = req.mtp_draft.unwrap_or(3);
    let context = if flags.iter().any(|f| matches!(f.as_str(), "-c" | "--ctx")) {
        cfg.ctx
    } else {
        262144
    };
    let slots = match req.max_seqs {
        MaxSeqs::Auto => 8,
        MaxSeqs::Off => 1,
        MaxSeqs::Fixed(n) => n,
    };
    if !(1..=262144).contains(&context) || !(1..=8).contains(&slots) || !(1..=7).contains(&width) {
        return Err("Qwen expects context 1..262144, slots 1..8 and draft tokens 1..7".into());
    }
    let mut cmd = ds4_core::launch_profile::qwen_command(
        model,
        override_draft,
        (req.mtp_mode != MtpMode::Off).then_some(width as u32),
        backend,
        false,
    )?;
    let id = if flags.iter().any(|f| f == "--model-id") {
        &cfg.model_id
    } else {
        "qwen/qwen38fn-best"
    };
    cmd.args([
        "--alias",
        id,
        "--host",
        &cfg.listen_host,
        "--port",
        &cfg.listen_port.to_string(),
        "-c",
        &context.to_string(),
        "-np",
        &slots.to_string(),
        "--kv-unified",
        "--kv-unified-per-slot",
        &context.to_string(),
        "-t",
        &(if threads > 0 { threads } else { 12 }).to_string(),
        "-b",
        "8192",
        "-ub",
        "512",
        "--fit",
        "off",
        "--no-repack",
        "--load-mode",
        "mmap",
        "--cache-prompt",
        "--jinja",
        "--offline",
        "--no-warmup",
        "--no-ui",
        "--cors-origins",
        "localhost",
        "--timeout",
        "3600",
    ]);
    eprintln!(
        "qwen38fn-best: target={} slots={slots} shared_context={context} draft={:?} width={width}",
        model.display(),
        req.mtp_mode
    );
    if req.check_config {
        return Ok(0);
    }
    cmd.status()
        .map_err(|e| format!("native N1X server: {e}"))?
        .code()
        .ok_or("native N1X server terminated".into())
}

pub(super) fn serve_ds41(
    model: &Path,
    cfg: &ServerConfig,
    req: &ServingRequest,
    backend: Backend,
    flags: &[String],
) -> Result<i32, String> {
    if let Some(flag) = flags.iter().find(|f| {
        !matches!(
            f.as_str(),
            "--profile"
                | "-m"
                | "--model"
                | "--backend"
                | "--cuda"
                | "--port"
                | "--host"
                | "--listen"
                | "-c"
                | "--ctx"
                | "--max-seqs"
                | "--check-config"
        )
    }) {
        return Err(format!("{flag} is unsupported by the N1X ds41f profile"));
    }
    if cfg.listen_host != "127.0.0.1" && cfg.listen_host != "localhost" {
        return Err("the N1X ds41f endpoint binds to localhost".into());
    }
    let context = if flags.iter().any(|s| s == "-c" || s == "--ctx") {
        cfg.ctx
    } else {
        250000
    };
    let slots = match req.max_seqs {
        MaxSeqs::Auto => 4,
        MaxSeqs::Off => 1,
        MaxSeqs::Fixed(n) => n,
    };
    let device = match backend {
        Backend::Cuda => "cuda",
        Backend::Cpu => "cpu",
        _ => return Err("N1X requires CUDA or CPU".into()),
    };
    if req.check_config {
        return Ok(0);
    }
    let exe = std::env::current_exe()
        .map_err(|e| e.to_string())?
        .with_file_name("ds4-gguf-server.exe");
    std::process::Command::new(exe)
        .arg("--ds41f")
        .arg(std::process::id().to_string())
        .arg(model)
        .args([
            device,
            &context.to_string(),
            &cfg.listen_port.to_string(),
            &slots.to_string(),
        ])
        .status()
        .map_err(|e| e.to_string())?
        .code()
        .ok_or("native ds41f server terminated".into())
}
