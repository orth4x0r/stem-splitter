//! Headless companion to the GUI: split a file or URL from the command line.
//!
//! ```text
//! stem-cli list                       # models and GPUs
//! stem-cli split <file-or-url> [--model mdx-inst-hq3] [--device auto|cpu|<n>] [--out DIR]
//! stem-cli bench <file> --model ID [--model-file PATH] [--device auto|cpu|<n>] [--seconds 60]
//!                [--variants default,fusion,serial,batch1,batch4] [--runs 2] [--report FILE]
//! ```
//!
//! `bench` times model load and each run for every engine variant and compares each variant's
//! stems with the first variant's (SNR in dB), so a speed-up that changes the output shows.
//!
//! Shares the GUI's data folder, so models and the ONNX runtime are downloaded once for both.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use stem_audio::WavFormat;
use stem_fetch::{FetchProgress, Fetcher};
use stem_models::{Device, LoadOptions, ModelManager, Progress};

fn data_dir() -> PathBuf {
    directories::ProjectDirs::from("com", "orth4x0r", "Stem Splitter")
        .map(|d| d.data_local_dir().to_path_buf())
        .unwrap_or_else(|| std::env::temp_dir().join("stem-splitter"))
}

fn usage() -> ! {
    eprintln!(
        "usage:\n  stem-cli list\n  stem-cli split <file-or-url> [--model ID] [--device auto|cpu|N] [--out DIR]\n  stem-cli bench <file> --model ID [--model-file PATH] [--device auto|cpu|N] [--seconds S] [--variants a,b,..] [--runs N] [--report FILE]"
    );
    std::process::exit(2)
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .with_writer(std::io::stderr)
        .init();

    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("list") => list(),
        Some("split") => split(&args[1..]),
        Some("bench") => bench(&args[1..]),
        _ => usage(),
    }
}

fn list() -> Result<()> {
    let manager = ModelManager::new(data_dir());
    println!("Models (data folder: {}):", data_dir().display());
    for m in stem_models::registry() {
        let stems: Vec<_> = m.stems.iter().map(|s| s.label()).collect();
        let have = if manager.is_downloaded(&m) {
            "downloaded"
        } else {
            ""
        };
        println!(
            "  {:<16} {:<28} [{}] {}",
            m.id,
            m.name,
            stems.join(", "),
            have
        );
    }
    println!("Devices:");
    for (d, name) in stem_models::list_devices() {
        println!("  {d:?}: {name}");
    }
    Ok(())
}

fn parse_device(s: Option<&str>) -> Result<Device> {
    Ok(match s {
        Some("auto") => Device::Auto,
        Some("cpu") => Device::Cpu,
        Some(n) => Device::DirectMl(
            n.parse()
                .context("--device expects auto, cpu or a number")?,
        ),
        None => usage(),
    })
}

/// An engine configuration `bench` can try.
fn variant_options(name: &str) -> Result<LoadOptions> {
    let mut o = LoadOptions::default();
    for part in name.split('+') {
        match part {
            "default" => {}
            "fusion" => o.graph_fusion = Some(true),
            "serial" => o.pipelined = Some(false),
            "pipelined" => o.pipelined = Some(true),
            p if p.starts_with("batch") => {
                o.batch_size = Some(p[5..].parse().context("batchN expects a number")?)
            }
            p if p.starts_with("overlap") => {
                o.overlap = Some(p[7..].parse().context("overlapX expects a number")?)
            }
            p => bail!(
                "unknown variant {p:?} (default, fusion, serial, pipelined, batchN, overlapX, joined with +)"
            ),
        }
    }
    Ok(o)
}

/// SNR of `x` against `reference`, in dB (both summed over channels).
fn snr_db(reference: &stem_audio::AudioBuffer, x: &stem_audio::AudioBuffer) -> f64 {
    let (mut sig, mut err) = (0.0f64, 0.0f64);
    for (r, y) in reference.channels.iter().zip(&x.channels) {
        for (&a, &b) in r.iter().zip(y) {
            sig += (a as f64).powi(2);
            err += (a as f64 - b as f64).powi(2);
        }
    }
    if err == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (sig.max(1e-20) / err).log10()
    }
}

fn bench(args: &[String]) -> Result<()> {
    let mut input = None;
    let mut model_id = None;
    let mut model_file = None;
    let mut device = Device::Auto;
    let mut seconds = 60.0f64;
    let mut variants = vec!["default".to_string()];
    let mut runs = 2usize;
    let mut report_path = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().unwrap_or_else(|| usage());
        match a.as_str() {
            "--model" => model_id = Some(val()),
            "--model-file" => model_file = Some(PathBuf::from(val())),
            "--device" => device = parse_device(Some(&val()))?,
            "--seconds" => seconds = val().parse().context("--seconds")?,
            "--variants" => variants = val().split(',').map(str::to_owned).collect(),
            "--runs" => runs = val().parse::<usize>().context("--runs")?.max(1),
            "--report" => report_path = Some(PathBuf::from(val())),
            _ if input.is_none() => input = Some(PathBuf::from(a)),
            _ => usage(),
        }
    }
    let (Some(input), Some(model_id)) = (input, model_id) else {
        usage()
    };
    let Some(info) = stem_models::find_model(&model_id) else {
        bail!("unknown model {model_id:?}; run `stem-cli list`")
    };
    let opts: Vec<(String, LoadOptions)> = variants
        .iter()
        .map(|v| Ok((v.clone(), variant_options(v)?)))
        .collect::<Result<_>>()?;

    let mix = stem_audio::decode_file(&input).context("decode failed")?;
    let end = ((seconds * mix.sample_rate as f64) as usize).min(mix.frames());
    let mix = mix.slice(0, end);
    let data = data_dir();
    let manager = ModelManager::new(data);
    manager
        .ensure_runtime(&mut |_| {})
        .context("onnx runtime setup failed")?;
    let cancel = AtomicBool::new(false);
    let model_path = match model_file {
        Some(p) => p,
        None => manager
            .download(&info, &mut |_| {}, &cancel)
            .context("model download failed")?,
    };

    let mut report = format!(
        "# {} on {:?}\n\nmodel file: {}\nclip: {} ({:.1} s)\n\n\
         | variant | device | load s | run s (first) | run s (best of rest) | x realtime | SNR vs `{}` (dB, per stem) | note |\n\
         |---|---|---|---|---|---|---|---|\n",
        info.id,
        device,
        model_path.display(),
        input.display(),
        mix.duration_secs(),
        opts[0].0
    );
    let mut reference: Option<Vec<(stem_models::StemKind, stem_audio::AudioBuffer)>> = None;
    for (name, o) in &opts {
        eprintln!("== {name}");
        let t = Instant::now();
        let mut sep = match stem_models::load_with(&info, &model_path, device, o) {
            Ok(s) => s,
            Err(e) => {
                report.push_str(&format!(
                    "| {name} | - | - | - | - | - | - | load failed: {e} |\n"
                ));
                continue;
            }
        };
        let load = t.elapsed().as_secs_f64();
        let mut times = Vec::new();
        let mut note = String::new();
        let mut stems = None;
        for _ in 0..runs {
            let t = Instant::now();
            let r = sep.separate(
                &mix,
                &mut |p| {
                    if let Progress::RetryingOnCpu(why) = p {
                        note = format!("fell back to CPU: {why}");
                    }
                },
                &cancel,
            );
            times.push(t.elapsed().as_secs_f64());
            match r {
                Ok(s) => stems = Some(s),
                Err(e) => {
                    note = format!("failed: {e}");
                    break;
                }
            }
        }
        let first = times[0];
        let best = times[1..].iter().copied().fold(f64::NAN, f64::min);
        let best = if best.is_nan() { first } else { best };
        let snr = match (&reference, &stems) {
            (Some(r), Some(s)) => r
                .iter()
                .zip(s)
                .map(|((k, a), (_, b))| format!("{} {:.1}", k.label(), snr_db(a, b)))
                .collect::<Vec<_>>()
                .join(", "),
            (None, Some(_)) => "reference".into(),
            _ => "-".into(),
        };
        if let Some(problem) = stems
            .as_ref()
            .and_then(|s| stem_models::output_problem(&mix, s))
        {
            note.push_str(&format!(" broken output: {problem}"));
        }
        report.push_str(&format!(
            "| {name} | {:?} | {load:.2} | {first:.2} | {best:.2} | {:.1} | {snr} | {note} |\n",
            sep.active_device(),
            mix.duration_secs() / best.max(1e-3),
        ));
        eprintln!("{name}: load {load:.2}s, runs {times:.2?}");
        if reference.is_none() {
            reference = stems;
        }
        drop(sep);
    }
    println!("{report}");
    if let Some(p) = report_path {
        std::fs::write(&p, &report).with_context(|| p.display().to_string())?;
    }
    Ok(())
}

fn split(args: &[String]) -> Result<()> {
    let mut input = None;
    let mut model_id = "mdx-inst-hq3".to_string();
    let mut device = Device::Auto;
    let mut out = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--model" => model_id = it.next().cloned().unwrap_or_else(|| usage()),
            "--device" => {
                device = match it.next().map(String::as_str) {
                    Some("auto") => Device::Auto,
                    Some("cpu") => Device::Cpu,
                    Some(n) => Device::DirectMl(
                        n.parse()
                            .context("--device expects auto, cpu or a number")?,
                    ),
                    None => usage(),
                }
            }
            "--out" => out = Some(PathBuf::from(it.next().cloned().unwrap_or_else(|| usage()))),
            _ if input.is_none() => input = Some(a.clone()),
            _ => usage(),
        }
    }
    let Some(input) = input else { usage() };
    let Some(info) = stem_models::find_model(&model_id) else {
        bail!("unknown model {model_id:?}; run `stem-cli list`")
    };

    let data = data_dir();
    let cancel = AtomicBool::new(false);
    let t0 = Instant::now();

    // Fetch.
    let fetcher = Fetcher::new(data.join("tools"), data.join("downloads"));
    let mut last = -1i32;
    let fetched = fetcher
        .fetch(
            &input,
            &mut |p| match p {
                FetchProgress::Preparing(s) => eprintln!("preparing: {s}"),
                FetchProgress::Downloading {
                    fraction: Some(f), ..
                } => {
                    let pct = (f * 100.0) as i32;
                    if pct / 10 != last / 10 {
                        eprintln!("downloading {pct}%");
                        last = pct;
                    }
                }
                FetchProgress::Downloading { .. } => {}
                FetchProgress::Converting => eprintln!("converting"),
            },
            &cancel,
        )
        .context("fetch failed")?;
    eprintln!("got {:?} ({})", fetched.title, fetched.path.display());

    // Decode.
    let t = Instant::now();
    let mix = stem_audio::decode_file(&fetched.path).context("decode failed")?;
    eprintln!(
        "decoded {:.1}s of audio, {} ch @ {} Hz in {:.2}s",
        mix.duration_secs(),
        mix.n_channels(),
        mix.sample_rate,
        t.elapsed().as_secs_f32()
    );

    // Runtime + model.
    let manager = ModelManager::new(data.clone());
    let mut last = -1i32;
    let mut report = |p: Progress| {
        if let Progress::Downloading { fraction: Some(f) } = p {
            let pct = (f * 100.0) as i32;
            if pct / 10 != last / 10 {
                eprintln!("downloading {pct}%");
                last = pct;
            }
        }
    };
    manager
        .ensure_runtime(&mut report)
        .context("onnx runtime setup failed")?;
    let model_path = manager
        .download(&info, &mut report, &cancel)
        .context("model download failed")?;

    let t = Instant::now();
    let mut sep = stem_models::load(&info, &model_path, device).context("model load failed")?;
    eprintln!(
        "loaded {} on {:?} in {:.2}s",
        info.name,
        sep.active_device(),
        t.elapsed().as_secs_f32()
    );

    // Separate.
    let t = Instant::now();
    let mut last_pct = -1i32;
    let stems = sep
        .separate(
            &mix,
            &mut |p| match p {
                Progress::Separating(f) => {
                    let pct = (f * 100.0) as i32;
                    if pct / 10 != last_pct / 10 {
                        eprintln!("separating {pct}%");
                        last_pct = pct;
                    }
                }
                Progress::RetryingOnCpu(why) => {
                    eprintln!("{why}; retrying on the CPU");
                    last_pct = -1;
                }
                _ => {}
            },
            &cancel,
        )
        .context("separation failed")?;
    let secs = t.elapsed().as_secs_f32();
    eprintln!(
        "separated in {secs:.2}s ({:.1}x realtime)",
        mix.duration_secs() as f32 / secs.max(1e-3)
    );

    // Write.
    let out = out
        .unwrap_or_else(|| PathBuf::from(".").join(stem_fetch::sanitize_file_stem(&fetched.title)));
    std::fs::create_dir_all(&out)?;
    for (kind, buf) in &stems {
        let path = out.join(format!(
            "{}.wav",
            kind.label().to_lowercase().replace(' ', "_")
        ));
        stem_audio::write_wav(&path, buf, WavFormat::Pcm24)?;
        println!("{}", path.display());
    }
    eprintln!("done in {:.1}s total", t0.elapsed().as_secs_f32());
    Ok(())
}
