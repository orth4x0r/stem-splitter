//! Source separation.
//!
//! * [`registry`] lists the models we know how to run and where to download them.
//! * [`ModelManager`] downloads/caches model files and the ONNX Runtime library.
//! * [`load`] builds a [`Separator`] for a downloaded model on a [`Device`].
//! * [`transcribe`] turns audio into MIDI notes (Spotify Basic Pitch) and writes `.mid` files.
//!
//! Module map:
//!
//! | module      | job |
//! |-------------|-----|
//! | `catalog`   | the model table behind [`registry`] |
//! | `manager`   | [`ModelManager`]: model downloads and `ensure_runtime` |
//! | `runtime`   | locating / downloading onnxruntime, `ort` initialisation, session building |
//! | `devices`   | DXGI adapter enumeration (Windows) and [`Device`] resolution |
//! | `download`  | resumable-safe HTTP download (`.part` + rename, sha256, cancel) |
//! | `network`   | the tiny "run a graph" abstraction the separators use (ORT or a test stub) |
//! | `dsp`       | windows, overlap-add, stereo / rate helpers |
//! | `mdx`       | UVR MDX-Net separator |
//! | `demucs`    | HTDemucs (STFT outside the graph) separator |
//! | `roformer`  | complex-spectrogram separators: Mel-/BS-RoFormer, SCNet and MDX23C (STFT outside the graph) |
//! | `mdx23c`    | MDX23C (TFC-TDF v3) geometry and export contract: drum parts, de-reverb |
//! | `basic_pitch` | audio -> note posteriorgrams -> notes (Basic Pitch port), behind [`transcribe`] |
//! | `midi_file` | notes -> Standard MIDI File, quantisation, behind [`transcribe`] |

mod basic_pitch;
mod catalog;
mod demucs;
mod devices;
mod download;
mod dsp;
mod manager;
mod mdx;
mod mdx23c;
mod midi_file;
mod network;
mod roformer;
mod runtime;

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use stem_audio::AudioBuffer;

pub use catalog::{find_model, registry};
pub use devices::{GpuAdapter, gpu_adapters, list_devices};

/// What `device` means on this machine right now: [`Device::Auto`] becomes the DirectML adapter
/// it would use (or the CPU), and DirectML off Windows becomes the CPU.
pub fn resolve_device(device: Device) -> Device {
    devices::resolve(device)
}
pub use download::DownloadStatus;
pub use runtime::{DIRECTML_VERSION, ORT_VERSION};

/// Audio to MIDI: [`transcribe::BasicPitch`] runs the model, [`transcribe::notes`] turns its
/// posteriorgrams into notes (cheap, so re-run it whenever a threshold changes), and
/// [`transcribe::write_midi`] / [`transcribe::quantize`] make the `.mid` file. The model file
/// comes from [`ModelManager::download_transcriber`] with [`transcribe::BASIC_PITCH`].
pub mod transcribe {
    pub use crate::basic_pitch::{
        ANNOTATIONS_FPS, BASIC_PITCH, BasicPitch, FFT_HOP, FrameNote, MIDI_OFFSET, N_CONTOUR_BINS,
        N_NOTES, Note, NoteOptions, Posteriorgrams, SAMPLE_RATE, TranscriberInfo, frame_times,
        model_input, notes, notes_in_frames,
    };
    pub use crate::midi_file::{
        Beats, MidiOptions, PPQ, Quantize, QuantizeGrid, quantize, seconds_to_ticks, write_midi,
    };
}

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("download: {0}")]
    Download(String),
    #[error("onnx runtime: {0}")]
    Runtime(String),
    #[error("audio: {0}")]
    Audio(#[from] stem_audio::AudioError),
    #[error("cancelled")]
    Cancelled,
}

pub type Result<T> = std::result::Result<T, ModelError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum StemKind {
    Vocals,
    Instrumental,
    Drums,
    Bass,
    Guitar,
    Piano,
    Other,
    Dialogue,
    Music,
    Effects,
    /// Lead (main) vocal, from karaoke models.
    LeadVocals,
    /// What a karaoke model leaves after removing the lead vocal: the backing vocals, plus the
    /// instrumental when it was fed a full mix rather than a vocal stem.
    BackingVocals,
    /// Drum parts, from drum separation models run on a drums stem.
    Kick,
    Snare,
    Toms,
    HiHat,
    Ride,
    Crash,
    /// A vocal (or any source) with the reverb and echo taken out, from de-reverb models.
    Dry,
    /// What a de-reverb / de-echo model removed: the reverb tail and echoes.
    Reverb,
    /// A source with the noise taken out, from denoise models.
    Clean,
    /// What a denoise model removed.
    Noise,
}

impl StemKind {
    pub fn label(self) -> &'static str {
        match self {
            StemKind::Vocals => "Vocals",
            StemKind::Instrumental => "Instrumental",
            StemKind::Drums => "Drums",
            StemKind::Bass => "Bass",
            StemKind::Guitar => "Guitar",
            StemKind::Piano => "Piano",
            StemKind::Other => "Other",
            StemKind::Dialogue => "Dialogue",
            StemKind::Music => "Music",
            StemKind::Effects => "Effects",
            StemKind::LeadVocals => "Lead vocals",
            StemKind::BackingVocals => "Backing vocals",
            StemKind::Kick => "Kick",
            StemKind::Snare => "Snare",
            StemKind::Toms => "Toms",
            StemKind::HiHat => "Hi-hat",
            StemKind::Ride => "Ride",
            StemKind::Crash => "Crash",
            StemKind::Dry => "Dry",
            StemKind::Reverb => "Reverb",
            StemKind::Clean => "Clean",
            StemKind::Noise => "Noise",
        }
    }

    /// The pieces of a drum kit that drum separation models output.
    pub const DRUM_PARTS: [StemKind; 6] = [
        StemKind::Kick,
        StemKind::Snare,
        StemKind::Toms,
        StemKind::HiHat,
        StemKind::Ride,
        StemKind::Crash,
    ];

    /// One of [`StemKind::DRUM_PARTS`].
    pub fn is_drum_part(self) -> bool {
        Self::DRUM_PARTS.contains(&self)
    }
}

/// How to drive a model's network; parameters come from the model's published config.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ModelArch {
    /// UVR MDX-Net: STFT in Rust, network predicts one stem's complex spectrogram.
    ///
    /// The network predicts the *primary* stem, which is `ModelInfo::stems[0]`; the second stem
    /// is `mix - primary`. Parameters map to UVR's `model_data.json` as `n_fft =
    /// mdx_n_fft_scale_set`, `dim_f = mdx_dim_f_set`, `dim_t = 2^mdx_dim_t_set`, `hop = 1024`.
    MdxNet {
        n_fft: usize,
        hop: usize,
        dim_f: usize,
        dim_t: usize,
        compensate: f32,
    },
    /// HTDemucs exported with the STFT outside the graph (inputs: waveform + spectrogram).
    /// See `tools/export_htdemucs_onnx.py`. `ModelInfo::stems` lists the sources in the
    /// network's output order.
    HtDemucs { segment_samples: usize },
    /// Mel-Band / BS-RoFormer exported with the STFT outside the graph (audiojs/mel-roformer,
    /// silverdaw/bs-roformer-rhythm-onnx contracts; see `roformer.rs`): periodic Hann window,
    /// unnormalised, centred reflect STFT; segments of `segment_samples` overlap-added as
    /// Music-Source-Separation-Training's `demix()` does. `overlap` is the default fraction of
    /// a segment shared with the next (`1 - 1/num_overlap`), overridable by
    /// [`LoadOptions::overlap`]. `ModelInfo::stems` lists the network's sources in output
    /// order, plus optionally one last stem computed as `mix - sum(predicted)`.
    RoFormer {
        n_fft: usize,
        hop: usize,
        segment_samples: usize,
        overlap: f32,
    },
    /// SCNet exported with the STFT outside the graph (audiojs/scnet contract, same I/O as
    /// [`ModelArch::RoFormer`]'s `mix_spec` graphs): rectangular window, `normalized=True`
    /// STFT, input standardised by its mono mean/std, segments padded as `SCNet.forward` pads
    /// them.
    Scnet {
        n_fft: usize,
        hop: usize,
        segment_samples: usize,
        overlap: f32,
    },
    /// MDX23C (TFC-TDF v3, ZFTurbo's Music-Source-Separation-Training) exported with the STFT
    /// outside the graph (`tools/export_mdx23c_onnx.py`, see `mdx23c.rs`): the RoFormer STFT and
    /// `demix()` chunking, but the graph sees only the lowest `dim_f` bins (`mix_spec
    /// [1, 4, dim_f, T]` -> `stems_spec [1, S, 4, dim_f, T]`) and the bins above are zero
    /// coming out. `segment_samples` is the config's `chunk_size`; `overlap` is
    /// `1 - 1/num_overlap`.
    Mdx23c {
        n_fft: usize,
        hop: usize,
        dim_f: usize,
        segment_samples: usize,
        overlap: f32,
    },
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ModelInfo {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    /// Stems this model outputs (complements like "instrumental" included).
    /// For MDX-Net the first entry is the stem the network predicts.
    pub stems: Vec<StemKind>,
    pub sample_rate: u32,
    pub arch: ModelArch,
    pub url: &'static str,
    /// Hex sha256, or `None` until we pin one.
    pub sha256: Option<&'static str>,
    pub size_bytes: u64,
    pub license: &'static str,
    /// The weights are under a non-commercial licence (CC BY-NC and the like) or under no
    /// stated licence at all: offered as a "personal use" extra, downloaded only when picked.
    #[serde(default)]
    pub non_commercial: bool,
}

impl ModelInfo {
    /// File name under `<root>/models/` (the last path segment of [`ModelInfo::url`]).
    pub fn file_name(&self) -> &'static str {
        self.url.rsplit('/').next().unwrap_or(self.id)
    }

    /// True when [`ModelInfo::url`] is not hosted yet and the file has to be exported by hand
    /// (see `tools/`) and dropped into the models folder.
    pub fn needs_manual_export(&self) -> bool {
        self.url.starts_with(catalog::UNHOSTED_URL_PREFIX)
    }

    /// A short note for the UI about how this model behaves on the GPU / CPU, if worth saying.
    pub fn device_note(&self) -> Option<&'static str> {
        match self.arch {
            ModelArch::RoFormer { .. } => Some(
                "Large transformer: runs one 8 s segment at a time and needs over 1 GB \
                 of GPU memory on DirectML. On the CPU expect several minutes per song.",
            ),
            ModelArch::Scnet { .. } => Some(
                "Small int8 model: quick on DirectML and still usable on the CPU, so pick the \
                 CPU if the GPU gives trouble.",
            ),
            ModelArch::Mdx23c { .. } => Some(
                "Convolutional U-Net: about 1 GB of GPU memory on DirectML. On the CPU a \
                 three-minute stem takes a few minutes.",
            ),
            ModelArch::HtDemucs { .. } | ModelArch::MdxNet { .. } => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum Device {
    /// DirectML on Windows if available, otherwise CPU.
    #[default]
    Auto,
    Cpu,
    /// DirectML adapter index (0 is usually the discrete GPU on laptops, but not always).
    /// This is the DXGI `EnumAdapters1` index, which is what onnxruntime's `device_id` means.
    DirectMl(u32),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Progress {
    Downloading {
        fraction: Option<f32>,
    },
    LoadingModel,
    /// Fraction of the audio processed so far.
    Separating(f32),
    /// The GPU run failed (an error, or broken output such as NaN or peaks far above full
    /// scale) and the separation starts over on the CPU. The text says what went wrong.
    RetryingOnCpu(String),
}

/// Downloads and caches models and the ONNX Runtime library under `root`.
///
/// Layout: `<root>/models/<file>.onnx`, `<root>/runtime/onnxruntime.dll` (+ `DirectML.dll`).
#[derive(Debug, Clone)]
pub struct ModelManager {
    pub root: PathBuf,
}

pub trait Separator: Send {
    fn info(&self) -> &ModelInfo;
    /// Separate a full track. Input at any rate/channel count; output stems match the input's
    /// sample rate and length, stereo.
    fn separate(
        &mut self,
        mix: &AudioBuffer,
        progress: &mut dyn FnMut(Progress),
        cancel: &AtomicBool,
    ) -> Result<Vec<(StemKind, AudioBuffer)>>;
    /// The device the model actually runs on ([`Device::Cpu`] after a DirectML fallback).
    fn active_device(&self) -> Device {
        Device::Cpu
    }
}

/// Tuning knobs for [`load_with`]. `None` means "the model's default".
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LoadOptions {
    /// Fraction of each chunk that overlaps the next (MDX default 0.25, HTDemucs 0.25).
    /// Clamped to `[0, 0.95]`.
    pub overlap: Option<f32>,
    /// Chunks per inference call. Default: 2 on DirectML, 1 on CPU (CPU gains nothing from
    /// batching). Only used when the graph has a dynamic batch dimension. RoFormer / SCNet
    /// always run one segment at a time.
    pub batch_size: Option<usize>,
    /// ONNX Runtime intra-op threads for CPU runs (default: ORT's choice, all physical cores).
    pub cpu_threads: Option<usize>,
    /// DirectML graph fusion. Default off: it miscompiles HTDemucs on RDNA2. Only for
    /// benchmarking and for models verified to survive it.
    pub graph_fusion: Option<bool>,
    /// Prepare the next chunk and stitch the previous one while the GPU runs the current one.
    /// Default: on for GPUs, off for the CPU.
    pub pipelined: Option<bool>,
}

/// Build a separator for an already-downloaded model.
pub fn load(info: &ModelInfo, model_path: &Path, device: Device) -> Result<Box<dyn Separator>> {
    load_with(info, model_path, device, &LoadOptions::default())
}

/// [`load`] with explicit [`LoadOptions`].
///
/// On a GPU, a separation that fails (out of video memory, common on iGPUs with a few hundred MB
/// of dedicated memory, or any other runtime error) or returns broken output (see
/// [`output_problem`]) is retried on the CPU instead of failing; the retry is announced with
/// [`Progress::RetryingOnCpu`].
pub fn load_with(
    info: &ModelInfo,
    model_path: &Path,
    device: Device,
    options: &LoadOptions,
) -> Result<Box<dyn Separator>> {
    let inner = load_on(info, model_path, device, options)?;
    if inner.active_device() == Device::Cpu {
        return Ok(inner);
    }
    Ok(Box::new(GpuFallback {
        inner,
        model_path: model_path.to_path_buf(),
        options: options.clone(),
    }))
}

/// True for ONNX Runtime / DirectML errors that mean the device ran out of memory.
pub fn is_out_of_memory(err: &ModelError) -> bool {
    let ModelError::Runtime(msg) = err else {
        return false;
    };
    let m = msg.to_ascii_lowercase();
    m.contains("8007000e")
        || m.contains("not enough memory")
        || m.contains("out of memory")
        || m.contains("e_outofmemory")
        || m.contains("bad_alloc")
}

/// True when every sample of every stem is a finite number.
pub fn all_finite(stems: &[(StemKind, AudioBuffer)]) -> bool {
    stems
        .iter()
        .all(|(_, b)| b.channels.iter().all(|c| c.iter().all(|v| v.is_finite())))
}

/// A stem peaking above this many times the input's peak (and above [`MIN_BROKEN_PEAK`]) is
/// taken as broken GPU output. Real stems can top the mix a little where sources cancel, never
/// by 18 dB; the DirectML fusion bug this guards against gave peaks around 1e5.
pub const BROKEN_PEAK_RATIO: f32 = 8.0;
/// Floor for the broken-output peak limit, so a near-silent input doesn't flag normal stems.
pub const MIN_BROKEN_PEAK: f32 = 2.0;

/// Why separated `stems` of `mix` look broken (NaN / Inf, or peaks far above full scale), or
/// `None` if they look like audio.
pub fn output_problem(mix: &AudioBuffer, stems: &[(StemKind, AudioBuffer)]) -> Option<String> {
    if !all_finite(stems) {
        return Some("output contained NaN/Inf".to_owned());
    }
    let limit = (BROKEN_PEAK_RATIO * mix.peak()).max(MIN_BROKEN_PEAK);
    stems
        .iter()
        .map(|(k, b)| (k, b.peak()))
        .find(|(_, p)| *p > limit)
        .map(|(k, p)| {
            format!(
                "{} peaks at {:+.0} dBFS (input {:+.0} dBFS)",
                k.label(),
                20.0 * p.log10(),
                20.0 * mix.peak().max(1e-9).log10()
            )
        })
}

/// Wraps a GPU separator and redoes the whole separation on the CPU if the GPU run fails or
/// returns broken output.
struct GpuFallback {
    inner: Box<dyn Separator>,
    model_path: PathBuf,
    options: LoadOptions,
}

impl Separator for GpuFallback {
    fn info(&self) -> &ModelInfo {
        self.inner.info()
    }

    fn separate(
        &mut self,
        mix: &AudioBuffer,
        progress: &mut dyn FnMut(Progress),
        cancel: &AtomicBool,
    ) -> Result<Vec<(StemKind, AudioBuffer)>> {
        let on_gpu = self.inner.active_device() != Device::Cpu;
        let result = self.inner.separate(mix, progress, cancel);
        if !on_gpu || cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return result;
        }
        let why = match result {
            Err(ModelError::Cancelled) => return Err(ModelError::Cancelled),
            Err(e) if is_out_of_memory(&e) => format!("GPU ran out of memory ({e})"),
            Err(e) => format!("GPU run failed ({e})"),
            // DirectML has operator bugs on some shapes (e.g. InstanceNormalization in MDX23C
            // on RDNA2, graph fusion in HTDemucs) that yield NaN or huge values with no error;
            // never hand silent garbage to the user.
            Ok(stems) => match output_problem(mix, &stems) {
                Some(p) => format!("GPU {p}"),
                None => return Ok(stems),
            },
        };
        tracing::warn!("{why}; retrying on the CPU");
        progress(Progress::RetryingOnCpu(why));
        let info = self.inner.info().clone();
        self.inner = load_on(&info, &self.model_path, Device::Cpu, &self.options)?;
        self.inner.separate(mix, progress, cancel)
    }

    fn active_device(&self) -> Device {
        self.inner.active_device()
    }
}

fn load_on(
    info: &ModelInfo,
    model_path: &Path,
    device: Device,
    options: &LoadOptions,
) -> Result<Box<dyn Separator>> {
    if !model_path.is_file() {
        return Err(ModelError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("model file not found: {}", model_path.display()),
        )));
    }
    let batch_hint = match info.arch {
        // Big fixed-batch-1 graphs: one segment per call, also on DirectML.
        ModelArch::RoFormer { .. } | ModelArch::Scnet { .. } | ModelArch::Mdx23c { .. } => 1,
        _ => options.batch_size.unwrap_or(match device {
            Device::Cpu => 1,
            _ => 2,
        }),
    };
    let session = runtime::build_session(model_path, device, options, batch_hint)?;
    match &info.arch {
        ModelArch::MdxNet { .. } => Ok(Box::new(mdx::MdxSeparator::new(
            info.clone(),
            Box::new(session),
            options,
        )?)),
        ModelArch::HtDemucs { .. } => Ok(Box::new(demucs::HtDemucsSeparator::new(
            info.clone(),
            Box::new(session),
            options,
        )?)),
        ModelArch::RoFormer { .. } | ModelArch::Scnet { .. } | ModelArch::Mdx23c { .. } => {
            Ok(Box::new(roformer::SpecSeparator::new(
                info.clone(),
                Box::new(session),
                options,
            )?))
        }
    }
}

#[cfg(test)]
mod oom_tests {
    use super::*;

    #[test]
    fn out_of_memory_errors_are_recognised() {
        let rt = |m: &str| ModelError::Runtime(m.into());
        assert!(is_out_of_memory(&rt(
            "Non-zero status code returned while running Gemm node. 8007000E Not enough memory resources"
        )));
        assert!(is_out_of_memory(&rt("std::bad_alloc")));
        assert!(!is_out_of_memory(&rt("invalid input shape")));
        assert!(!is_out_of_memory(&ModelError::Cancelled));
    }

    #[test]
    fn non_finite_output_is_detected() {
        let buf = |v: f32| AudioBuffer {
            sample_rate: 44_100,
            channels: vec![vec![0.1, v], vec![0.0, 0.0]],
        };
        assert!(all_finite(&[(StemKind::Drums, buf(0.5))]));
        assert!(!all_finite(&[
            (StemKind::Drums, buf(0.5)),
            (StemKind::Bass, buf(f32::NAN))
        ]));
        assert!(!all_finite(&[(StemKind::Drums, buf(f32::INFINITY))]));
    }

    #[test]
    fn broken_output_is_detected() {
        let buf = |v: f32| AudioBuffer {
            sample_rate: 44_100,
            channels: vec![vec![0.1, v], vec![0.0, -v]],
        };
        let mix = buf(0.9);
        assert_eq!(output_problem(&mix, &[(StemKind::Vocals, buf(1.3))]), None);
        assert!(
            output_problem(&mix, &[(StemKind::Vocals, buf(f32::NAN))])
                .unwrap()
                .contains("NaN")
        );
        let huge = output_problem(&mix, &[(StemKind::Drums, buf(1e5))]).unwrap();
        assert!(huge.starts_with("Drums peaks at +100 dBFS"), "{huge}");
        // A near-silent input: the floor keeps ordinary stems from being flagged.
        let quiet = buf(0.01);
        assert_eq!(output_problem(&quiet, &[(StemKind::Bass, buf(0.5))]), None);
        assert!(output_problem(&quiet, &[(StemKind::Bass, buf(3.0))]).is_some());
    }
}
