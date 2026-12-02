#!/usr/bin/env python3
"""Export starrytong's SCNet / SCNet-large to float ONNX (fp32, and fp16 compute) with the
STFT/iSTFT *outside* the graph, in the audiojs/scnet contract that stem-models'
`ModelArch::Scnet` runs (crates/stem-models/src/roformer.rs, "stacked" layout). The files are
drop-in replacements for the catalog's int8 audiojs exports (`scnet.int8.onnx`,
`scnet-large.int8.onnx`): same input / output names and shapes.

Models (MIT, starrytong/SCNet weights as republished in ZFTurbo's MSST releases):

    scnet        "SCNet Small (by starrytong)", MSST v.1.0.6
                 -> scnet_fp32.onnx, scnet_fp16.onnx               (registry id "scnet")
    scnet-large  "SCNet Large (by starrytong)", MSST v1.0.9
                 -> scnet_large_fp32.onnx, scnet_large_fp16.onnx   (registry id "scnet-large")

Graph contract:

    input   mix_spec    float32 [1, 4, 2049, 476]    L.re, L.im, R.re, R.im of the STFT
    output  stems_spec  float32 [1, 16, 2049, 476]   (source, channel, re/im): drums, bass,
                                                     other, vocals; each L.re, L.im, R.re, R.im

STFT: n_fft 4096, hop 1024, no window (ones), center=True, reflect pad, normalized=True
(x 1/sqrt(4096)). One segment is 485100 samples (11 s), zero-padded to 486400 as
`SCNet.forward` pads it (an odd number of hops, so 476 frames: the separation network's rFFT
over time needs an even frame count). The input is the STFT of the mix standardised by its mono
mean / std (done in Rust). SCNet predicts the sources' spectrograms directly (no mask): the
output is the decoder's 16 channels as they go into `torch.istft`.

The graph is `SCNet.forward` between `torch.stft` and `torch.istft`. The separation network's
`FeatureConversion` (an orthonormal rFFT / irFFT over the 476 frames, on complex tensors) is
rewritten as two real matmuls against constant DFT matrices, and `GroupNorm(1, C)` is written
out as ReduceMean ops (`--norm reduce`, see `PreciseGroupNorm`; `--norm instance` keeps torch's
InstanceNormalization export); everything else is MSST's own modules. The traced graph keeps
PyTorch's shape arithmetic (Shape / Gather / Mod ...) and an unknown output shape;
onnx-simplifier (Apache-2.0, a tool, nothing of it ends up in the file) folds that away
(constant folding only), leaving a static graph, which suits DirectML. The fp16
file computes in float16 with float32 inputs / outputs (onnxconverter-common's
`convert_float_to_float16(keep_io_types=True)`, through tools/convert_roformer_fp16.py).

Usage:

    pip install torch onnx onnxruntime onnxsim pyyaml numpy
    pip install --no-deps onnxconverter-common
    python tools/export_scnet_onnx.py scnet out/
    python tools/export_scnet_onnx.py scnet-large out/
    ... --ckpt file.ckpt --config file.yaml        # offline
    ... --no-fp16                                  # fp32 only
    ... --fp16-block-list ''                       # fp16 with nothing kept in fp32

The checkpoint is sha256-checked. The script checks the wrapper against `model(audio)` and the
ONNX graphs against PyTorch, then prints each file's size and sha256. Copy the .onnx into the
app's models folder.

The model classes come from ZFTurbo/Music-Source-Separation-Training (`models/scnet`, MIT,
Copyright (c) 2024 Roman Solovyev; SCNet itself by starrytong, MIT), loaded through
msst_models.py. `core()` below re-states `SCNet.forward` / `SeparationNet.forward` without the
STFT and with real-valued DFTs.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import msst_models as mm  # noqa: E402

MSST_RELEASE = "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/"

MODELS = {
    "scnet": {
        "out": "scnet",
        "ckpt": "scnet_checkpoint_musdb18.ckpt",
        "sha256": "1bc0d1abb20bfdf966dcd07637bafd03e4bc13653d09ef18bc9b3e342eafe2aa",
        "urls": [MSST_RELEASE + "v.1.0.6/scnet_checkpoint_musdb18.ckpt"],
        "config_urls": [MSST_RELEASE + "v.1.0.6/config_musdb18_scnet.yaml"],
    },
    "scnet-large": {
        "out": "scnet_large",
        "ckpt": "SCNet-large_starrytong_fixed.ckpt",
        "sha256": "65900dfa07d6b6e5d784c0f143920200a4bd281d6e78a806c549d0b912d5885e",
        "urls": [MSST_RELEASE + "v1.0.9/SCNet-large_starrytong_fixed.ckpt"],
        "config_urls": [MSST_RELEASE + "v1.0.9/config_musdb18_scnet_large_starrytong.yaml"],
    },
}

# stem-models' `SCNET` arch (crates/stem-models/src/catalog.rs).
REGISTRY = {"n_fft": 4096, "hop": 1024, "segment": 485_100}
STEMS = ["drums", "bass", "other", "vocals"]


def scnet_frames(segment, hop):
    """roformer.rs `scnet_frames`: SCNet.forward's padding gives an odd number of hops."""
    pad = hop - segment % hop
    if (segment + pad) // hop % 2 == 0:
        pad += hop
    return (segment + pad) // hop + 1


def core(model, frames, norm="reduce"):
    """`SCNet.forward` between the STFT and the iSTFT, for `frames` STFT frames, on a copy of
    `model`. `norm="reduce"` swaps every `GroupNorm(1, C)` for `PreciseGroupNorm`."""
    import copy

    import torch

    class PreciseGroupNorm(torch.nn.Module):
        """`GroupNorm(1, C)` as ReduceMean ops: the mean of per-row means, then the variance
        of the centred values the same way. torch exports GroupNorm as one
        InstanceNormalization over all C·F·T values, which onnxruntime's CPU kernel sums in a
        single float32 pass: on the separation net's [1, 128, 57, 476] activations that alone
        caps the output at ~66 dB SNR (and the whole graph at ~44 dB against PyTorch on some
        stems); this form stays above 140 dB."""

        def __init__(self, gn):
            super().__init__()
            if gn.num_groups != 1:
                raise SystemExit(f"GroupNorm with {gn.num_groups} groups: not handled")
            self.weight, self.bias, self.eps = gn.weight, gn.bias, gn.eps

        def forward(self, x):
            dims = list(range(1, x.dim()))
            mu = x.mean(dim=-1, keepdim=True).mean(dim=dims, keepdim=True)
            d = x - mu
            var = (d * d).mean(dim=-1, keepdim=True).mean(dim=dims, keepdim=True)
            shape = [1, -1] + [1] * (x.dim() - 2)
            return d * torch.rsqrt(var + self.eps) * self.weight.view(shape) + self.bias.view(shape)

    def swap_norms(mod):
        for name, child in mod.named_children():
            if isinstance(child, torch.nn.GroupNorm):
                setattr(mod, name, PreciseGroupNorm(child))
            else:
                swap_norms(child)

    model = copy.deepcopy(model)
    if norm == "reduce":
        swap_norms(model)

    class DftConversion(torch.nn.Module):
        """`FeatureConversion` as matmuls: rfft(x, dim=3, norm="ortho") -> cat([re, im], 1),
        and back with irfft (imaginary parts of the DC and Nyquist bins are ignored, as
        irfft does)."""

        def __init__(self, n, inverse):
            super().__init__()
            self.inverse = inverse
            k = n // 2 + 1
            ang = 2 * np.pi * np.outer(np.arange(n), np.arange(k)) / n  # [n, k]
            if inverse:
                w = np.full(k, 2.0)
                w[0] = 1.0
                if n % 2 == 0:
                    w[-1] = 1.0
                mat = np.concatenate([w * np.cos(ang), -w * np.sin(ang)], axis=1).T  # [2k, n]
            else:
                mat = np.concatenate([np.cos(ang), -np.sin(ang)], axis=1)  # [n, 2k]
            mat = torch.from_numpy((mat / np.sqrt(n)).astype(np.float32))
            self.register_buffer("mat", mat, persistent=False)
            self.k = k

        def forward(self, x):
            if self.inverse:
                c = x.shape[1] // 2
                x = torch.cat([x[:, :c], x[:, c:]], dim=3)  # [B, C, F, 2k]
                return torch.matmul(x, self.mat)
            y = torch.matmul(x, self.mat)  # [B, C, F, 2k]
            return torch.cat([y[..., : self.k], y[..., self.k :]], dim=1)

    class Core(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            sep = m.separation_net
            convs, t = [], frames
            for i, fc in enumerate(sep.feature_conversion):
                if fc.inverse:
                    t = 2 * (t - 1)
                    convs.append(DftConversion(t, True))
                else:
                    convs.append(DftConversion(t, False))
                    t = t // 2 + 1
            if t != frames:
                raise SystemExit(f"separation net ends at {t} frames, not {frames}")
            self.convs = torch.nn.ModuleList(convs)

        def forward(self, mix_spec):
            m = self.m
            x = mix_spec
            save_skip, save_lengths, save_original_lengths = [], [], []
            for sd_layer in m.encoder:
                x, skip, lengths, original_lengths = sd_layer(x)
                save_skip.append(skip)
                save_lengths.append(lengths)
                save_original_lengths.append(original_lengths)
            sep = m.separation_net
            for i in range(sep.num_layers):
                x = sep.dp_modules[i](x)
                x = self.convs[i](x)
            for fusion_layer, su_layer in m.decoder:
                x = fusion_layer(x, save_skip.pop())
                x = su_layer(x, save_lengths.pop(), save_original_lengths.pop())
            # [B, dims[0] * S, F, T]; SCNet.forward's view / reshape before the iSTFT keeps
            # this memory order: channel = 4·source + 2·audio_channel + (re, im).
            return x

    return Core(model)


def pad_amount(model, n):
    hop = model.hop_length
    padding = hop - n % hop
    if (n + padding) // hop % 2 == 0:
        padding += hop
    return padding


def stft_stacked(model, x):
    """The Rust side's input for audio `x` [B, C, L] (L = one segment)."""
    import torch
    import torch.nn.functional as F

    b, ch, n = x.shape
    x = F.pad(x, (0, pad_amount(model, n)))
    spec = torch.stft(x.reshape(b * ch, -1), **model.stft_config, return_complex=True)
    spec = torch.view_as_real(spec)  # (b ch) f t c
    f, t = spec.shape[1], spec.shape[2]
    return spec.reshape(b, ch, f, t, 2).permute(0, 1, 4, 2, 3).reshape(b, 2 * ch, f, t)


def istft_stacked(model, spec, length):
    import torch

    b, cc, f, t = spec.shape
    s = spec.reshape(-1, 2, f, t).permute(0, 2, 3, 1).contiguous()
    y = torch.istft(torch.view_as_complex(s), **model.stft_config)
    return y.reshape(b, cc // 4, 2, -1)[..., :length]


def build(scnet, cfg):
    model = scnet.SCNet(**dict(cfg["model"]))
    model.eval()
    return model


def check_config(cfg):
    m = cfg["model"]
    got = {"n_fft": m.get("nfft"), "hop": m.get("hop_size"), "segment": cfg["audio"]["chunk_size"]}
    if got != REGISTRY or m.get("win_size") != got["n_fft"] or not m.get("normalized") \
            or m.get("audio_channels") != 2 or list(m.get("sources", [])) != STEMS:
        sys.exit(f"config {got} {m.get('sources')} does not match the registry's SCNet "
                 f"geometry {REGISTRY} / stems {STEMS}")


def music(n, sr=44100, seed=0):
    """A music-like stereo test mix: kick, snare/hats, bass line, chords and a vibrato lead."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / sr
    bpm = 112
    beat = 60 / bpm
    out = np.zeros((2, n))

    def hits(period, offset, length, fn, gain, pan):
        for start in np.arange(offset, n / sr, period):
            i = int(start * sr)
            m = min(length, n - i)
            if m <= 0:
                continue
            seg = fn(np.arange(m) / sr) * gain
            out[0, i : i + m] += seg * (1 - pan)
            out[1, i : i + m] += seg * (1 + pan)

    snare_noise = rng.standard_normal(sr)
    hat_noise = np.diff(rng.standard_normal(sr + 1))

    def kick(tt):
        return np.sin(2 * np.pi * (50 * tt + 60 * (1 - np.exp(-tt * 30)) / 30)) * np.exp(-tt * 9)

    def snare(tt):
        return (snare_noise[: len(tt)] * 0.7 + np.sin(2 * np.pi * 190 * tt)) * np.exp(-tt * 18)

    def hat(tt):
        return hat_noise[: len(tt)] * np.exp(-tt * 60)

    hits(beat, 0, sr // 2, kick, 0.8, 0.0)
    hits(2 * beat, beat, sr // 3, snare, 0.35, 0.05)
    hits(beat / 2, beat / 4, sr // 10, hat, 0.12, 0.3)
    # Bass: a saw-ish line on the root of each bar's chord.
    roots = [41.2, 49.0, 55.0, 36.7]  # E1 G1 A1 D1
    bar = 4 * beat
    f0 = np.array([roots[int(x // bar) % 4] for x in t])
    phase = 2 * np.pi * np.cumsum(f0) / sr
    bass = sum(np.sin(k * phase) / k for k in range(1, 8)) * 0.25
    bass *= 0.6 + 0.4 * np.exp(-((t % (beat / 2)) * 8))
    out += bass
    # Chords: harmonic pads.
    for mult in (4, 5, 6):
        ph = 2 * np.pi * np.cumsum(f0 * mult) / sr
        pad = sum(np.sin(k * ph) * 0.5 ** k for k in range(1, 6)) * 0.05
        out[0] += pad * 1.2
        out[1] += pad * 0.8
    # Lead "voice": vibrato, formant-ish harmonics, phrases.
    melody = [329.6, 392.0, 440.0, 493.9, 440.0, 392.0, 329.6, 293.7]
    fl = np.array([melody[int(x // beat) % len(melody)] for x in t])
    fl *= 1 + 0.01 * np.sin(2 * np.pi * 5.5 * t)
    ph = 2 * np.pi * np.cumsum(fl) / sr
    lead = sum(np.sin(k * ph) * (1.0 if k in (2, 3) else 0.4) / k for k in range(1, 10)) * 0.12
    lead *= (np.sin(2 * np.pi * t / (2 * bar)) > -0.3)
    out += lead
    out += 0.003 * rng.standard_normal(out.shape)
    out /= np.abs(out).max() / 0.9
    return out.astype(np.float32)


def snr(ref, got):
    ref, got = np.asarray(ref, np.float64), np.asarray(got, np.float64)
    return 10 * np.log10((ref ** 2).sum() / max(((ref - got) ** 2).sum(), 1e-30))


def verify(model, wrapper, chunk):
    """Wrapper vs model(audio) on a standardised music-like segment. Returns example inputs
    (random, music) and the wrapper's outputs for them."""
    import torch

    x = torch.from_numpy(music(chunk, seed=1))[None]
    mono = x.mean(1)
    x = (x - mono.mean()) / mono.std()
    with torch.no_grad():
        ref = model(x)
        spec = stft_stacked(model, x)
        out = wrapper(spec)
        y = istft_stacked(model, out, chunk)
        torch.manual_seed(0)
        rnd = torch.randn(spec.shape)
        rnd_out = wrapper(rnd)
    err = float((y - ref).abs().max())
    peak = float(ref.abs().max())
    print(f"wrapper vs model(audio): max err {err:.3g} (output peak {peak:.3g}), "
          f"SNR {snr(ref.numpy(), y.numpy()):.1f} dB")
    if err > 1e-3 * max(peak, 1e-3):
        sys.exit("the spectrogram wrapper does not reproduce the model")
    return [("random", rnd, rnd_out), ("music", spec, out)]


def check(path, examples):
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed: skipped the ONNX check")
        return
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for name, x, want in examples:
        got = sess.run(None, {"mix_spec": x.numpy()})[0]
        want = want.numpy()
        per = [snr(want[:, 4 * s : 4 * s + 4], got[:, 4 * s : 4 * s + 4]) for s in range(4)]
        print(f"  {Path(path).name} vs torch ({name}): max err {np.abs(got - want).max():.3g}, "
              f"SNR {snr(want, got):.1f} dB ("
              + ", ".join(f"{s} {v:.1f}" for s, v in zip(STEMS, per)) + ")")


def simplify(path):
    """Fold the traced shape arithmetic into constants (static shapes for DirectML)."""
    try:
        import onnx
        import onnxsim
    except ImportError:
        print("onnxsim not installed: the graph keeps its dynamic shape ops (pip install onnxsim)")
        return
    # Constant folding and shape inference only: onnxsim's optimizer passes merge
    # PreciseGroupNorm's two ReduceMeans back into one (same maths, but onnxruntime's CPU
    # ReduceMean over 3.5M values in one float32 pass drops the graph to ~58 dB vs PyTorch).
    m, ok = onnxsim.simplify(onnx.load(str(path)), perform_optimization=False)
    if not ok:
        sys.exit("onnxsim could not validate the simplified graph")
    m = slim(m)
    onnx.checker.check_model(m)
    onnx.save_model(m, str(path), save_as_external_data=False)
    print(f"  simplified to {len(m.graph.node)} nodes")


def slim(m):
    """Constant nodes -> initializers, identical constants stored once (the DFT matrices are
    the same in every conversion), and the folded all-zero LSTM initial states dropped (the
    inputs are optional and default to zero): about 13 MB less for SCNet."""
    import hashlib

    from onnx import numpy_helper

    g = m.graph
    consts = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    kept = []
    for n in g.node:
        if n.op_type == "Constant" and len(n.attribute) == 1 and n.attribute[0].name == "value":
            consts[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
        else:
            kept.append(n)
    zero_states = 0
    for n in kept:
        if n.op_type == "LSTM":
            for k in (5, 6):  # initial_h, initial_c
                if len(n.input) > k and n.input[k] in consts and not consts[n.input[k]].any():
                    n.input[k] = ""
                    zero_states += 1
    used = {x for n in kept for x in n.input} | {o.name for o in g.output}
    canon, rename, inits = {}, {}, []
    for name, a in consts.items():
        if name not in used:
            continue
        key = (a.dtype.str, a.shape, hashlib.sha256(a.tobytes()).hexdigest())
        if key in canon:
            rename[name] = canon[key]
            continue
        canon[key] = name
        inits.append(numpy_helper.from_array(a, name))
    for n in kept:
        for k, x in enumerate(n.input):
            if x in rename:
                n.input[k] = rename[x]
    del g.node[:]
    g.node.extend(kept)
    del g.initializer[:]
    g.initializer.extend(inits)
    print(f"  {zero_states} zero LSTM states dropped, {len(rename)} duplicate constants merged")
    return m


def to_fp16(src, dst, block_list):
    import convert_roformer_fp16 as crf
    import onnx
    from onnxconverter_common import float16

    m = onnx.load(str(src))
    m = crf.drop_redundant_float_casts(crf.fold_weight_casts(m))
    kw = {} if block_list is None else {"op_block_list": block_list}
    m = float16.convert_float_to_float16(m, keep_io_types=True, **kw)
    onnx.save_model(m, str(dst), save_as_external_data=False)
    return dst


def load_config(spec, args):
    import yaml

    path = Path(args.config) if args.config else mm.fetch(
        spec["config_urls"], Path(args.out_dir) / "checkpoints" / (spec["out"] + ".yaml"))
    with open(path) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=list(MODELS))
    ap.add_argument("out_dir")
    ap.add_argument("--ckpt", help="use this checkpoint instead of downloading it")
    ap.add_argument("--config", help="use this MSST yaml config instead of downloading it")
    ap.add_argument("--msst", help="a Music-Source-Separation-Training clone to import the model from")
    ap.add_argument("--allow-unpinned", action="store_true",
                    help="use MSST model files that differ from the tested ones")
    ap.add_argument("--no-fp16", action="store_true", help="write the fp32 file only")
    ap.add_argument("--norm", choices=["reduce", "instance"], default="reduce",
                    help="GroupNorm as ReduceMean ops (default, precise) or torch's stock "
                         "InstanceNormalization export (one fused op, less precise on ORT CPU)")
    ap.add_argument("--fp16-block-list", default=None,
                    help="comma-separated ops to keep in fp32 (default: onnxconverter-common's "
                         "list; '' converts every op)")
    args = ap.parse_args()
    scnet = mm.scnet_class(args.msst, args.allow_unpinned)
    spec = MODELS[args.model]
    cfg = load_config(spec, args)
    check_config(cfg)
    ckpt = Path(args.ckpt) if args.ckpt else mm.fetch(
        spec["urls"], Path(args.out_dir) / "checkpoints" / spec["ckpt"], spec["sha256"])
    if args.ckpt and mm.sha256(ckpt) != spec["sha256"]:
        print(f"warning: {ckpt} is not the tested checkpoint (sha256 {spec['sha256']})")
    model = build(scnet, cfg)
    mm.load_state_dict(model, ckpt)
    chunk = cfg["audio"]["chunk_size"]
    wrapper = core(model, scnet_frames(chunk, cfg["model"]["hop_size"]), args.norm)
    wrapper.eval()
    examples = verify(model, wrapper, chunk)
    out = Path(args.out_dir)
    fp32 = mm.export_onnx(wrapper, examples[1][1], out / f"{spec['out']}_fp32.onnx",
                          "mix_spec", "stems_spec")
    simplify(fp32)
    check(fp32, examples)
    paths = [fp32]
    if not args.no_fp16:
        block = None if args.fp16_block_list is None else \
            [s for s in args.fp16_block_list.split(",") if s]
        fp16 = to_fp16(fp32, out / f"{spec['out']}_fp16.onnx", block)
        check(fp16, examples)
        paths.append(fp16)
    for p in paths:
        mm.report(p)


if __name__ == "__main__":
    main()
