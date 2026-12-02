#!/usr/bin/env python3
"""Test for dequantize_int8_onnx.py (no pytest needed: `python tools/test_dequantize_int8_onnx.py`).

Builds a small float model with SCNet-like ops (Conv1d, Conv2d, GroupNorm written out as
ReduceMean / Pow / Sqrt, LayerNormalization, GELU, SiLU, MatMul + bias, Gemm, a bidirectional
LSTM, an activation x activation MatMul + Softmax), quantizes it with onnxruntime in several
ways, runs the script on each and compares on CPU onnxruntime:

  * float  - the original float model
  * int8   - the quantized model
  * ref    - the float model with every weight replaced by its int8-rounded value, built
             directly from the quantized model's `<w>_quantized` / `<w>_scale` initializers.
             The dequantized fp32 model must match this almost exactly.
  * deq32 / deq16 - the script's output without / with --fp16

Needs: pip install onnx onnxruntime numpy && pip install --no-deps onnxconverter-common
Pass a directory as the first argument to keep the generated models there.
"""

import os
import subprocess
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "dequantize_int8_onnx.py")
C, T = 4, 256  # input channels, frames (T = 16 * 16 for the Conv2d reshape)


def build_model(path: str) -> None:
    rng = np.random.default_rng(1)
    inits, nodes = [], []

    def w(name, *shape, scale=None):
        fan_in = int(np.prod(shape[1:])) if len(shape) > 1 else shape[0]
        s = scale if scale is not None else 1.0 / np.sqrt(fan_in)
        inits.append(
            numpy_helper.from_array((rng.standard_normal(shape) * s).astype(np.float32), name)
        )
        return name

    def c(name, value, dtype=np.float32):
        inits.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def n(op, ins, outs, **kw):
        nodes.append(helper.make_node(op, ins, outs, name=outs[0] + "_" + op, **kw))
        return outs[0]

    def gelu(x, tag):
        e = n("Div", [x, c(tag + "_sqrt2", np.sqrt(2.0))], [tag + "_d"])
        e = n("Erf", [e], [tag + "_erf"])
        e = n("Add", [e, c(tag + "_one", 1.0)], [tag + "_p1"])
        e = n("Mul", [x, e], [tag + "_xm"])
        return n("Mul", [e, c(tag + "_half", 0.5)], [tag])

    # Conv1d 4 -> 16, k=3 (+bias)
    x = n(
        "Conv",
        ["mix", w("conv1_w", 16, C, 3), w("conv1_b", 16, scale=0.1)],
        ["conv1"],
        pads=[1, 1],
        kernel_shape=[3],
    )
    # GroupNorm(4 groups) written out the way torch exports it
    g = n("Reshape", [x, c("gn_shape", [1, 4, -1], np.int64)], ["gn_r"])
    mu = n("ReduceMean", [g], ["gn_mu"], axes=[2], keepdims=1)
    d = n("Sub", [g, mu], ["gn_d"])
    var = n(
        "ReduceMean", [n("Pow", [d, c("gn_two", 2.0)], ["gn_sq"])], ["gn_var"], axes=[2], keepdims=1
    )
    sd = n("Sqrt", [n("Add", [var, c("gn_eps", 1e-5)], ["gn_ve"])], ["gn_sd"])
    g = n("Reshape", [n("Div", [d, sd], ["gn_n"]), c("gn_back", [1, 16, T], np.int64)], ["gn_b"])
    g = n("Mul", [g, w("gn_gamma", 16, 1, scale=0.2)], ["gn_g"])
    g = n("Add", [g, w("gn_beta", 16, 1, scale=0.1)], ["gn_out"])
    x = gelu(g, "gelu1")
    # Conv2d 16 -> 8 on a 16x16 grid, SiLU
    x = n("Reshape", [x, c("to2d", [1, 16, 16, 16], np.int64)], ["x2d"])
    x = n(
        "Conv",
        [x, w("conv2_w", 8, 16, 3, 3), w("conv2_b", 8, scale=0.1)],
        ["conv2"],
        pads=[1, 1, 1, 1],
        kernel_shape=[3, 3],
    )
    x = n("Mul", [x, n("Sigmoid", [x], ["silu_s"])], ["silu"])
    x = n("Reshape", [x, c("to1d", [1, 8, T], np.int64)], ["x1d"])
    x = n("Transpose", [x], ["btc"], perm=[0, 2, 1])  # [1, T, 8]
    # Linear 8 -> 32, LayerNorm, GELU
    x = n("MatMul", [x, w("lin1_w", 8, 32)], ["lin1_mm"])
    x = n("Add", [x, w("lin1_b", 32, scale=0.1)], ["lin1"])
    x = n(
        "LayerNormalization",
        [x, w("ln_g", 32, scale=0.2), w("ln_b", 32, scale=0.1)],
        ["ln"],
        axis=-1,
        epsilon=1e-5,
    )
    x = gelu(x, "gelu2")
    # Bidirectional LSTM, hidden 16
    s = n("Transpose", [x], ["seq"], perm=[1, 0, 2])  # [T, 1, 32]
    h = 16
    lstm_w = w("lstm_w", 2, 4 * h, 32)
    lstm_r = w("lstm_r", 2, 4 * h, h)
    lstm_b = w("lstm_b", 2, 8 * h, scale=0.1)
    n("LSTM", [s, lstm_w, lstm_r, lstm_b], ["lstm_y"], hidden_size=h, direction="bidirectional")
    y = n("Transpose", ["lstm_y"], ["lstm_t"], perm=[2, 0, 1, 3])  # [1, T, 2, h]
    y = n("Reshape", [y, c("lstm_flat", [T, 2 * h], np.int64)], ["lstm_f"])
    # Gemm 32 -> 16 (transB), back to [1, T, 16]
    y = n("Gemm", [y, w("gemm_w", 16, 32), w("gemm_b", 16, scale=0.1)], ["gemm"], transB=1)
    y = n("Reshape", [y, c("gemm_back", [1, T, 16], np.int64)], ["gemm_r"])
    # activation x activation MatMul + Softmax (attention-like mixing over time)
    k = n("Transpose", [y], ["keys"], perm=[0, 2, 1])
    sc = n("Mul", [n("MatMul", [y, k], ["scores"]), c("att_temperature", 0.25)], ["scores_s"])
    a = n("Softmax", [sc], ["att"], axis=-1)
    v = n("Mul", [y, c("att_v", 0.5)], ["values"])
    y = n("Add", [y, n("MatMul", [a, v], ["mixed"])], ["res"])
    # Linear 16 -> 4 + bias, back to [1, C, T]
    y = n("MatMul", [y, w("out_w", 16, C)], ["out_mm"])
    y = n("Add", [y, w("out_b", C, scale=0.1)], ["out_lin"])
    n("Transpose", [y], ["out"], perm=[0, 2, 1])

    graph = helper.make_graph(
        nodes,
        "scnet_like",
        [helper.make_tensor_value_info("mix", TensorProto.FLOAT, [1, C, T])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, C, T])],
        inits,
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    onnx.checker.check_model(m, full_check=True)
    onnx.save(m, path)


def inputs(seed: int) -> dict:
    t = np.arange(T) / 44.1
    rng = np.random.default_rng(seed)
    sig = np.stack([np.sin(t * (k + 1) * 3.1 + k) for k in range(C)]) * 0.5
    sig = sig + rng.standard_normal((C, T)) * 0.3
    return {"mix": sig[None].astype(np.float32)}


class Reader(CalibrationDataReader):
    def __init__(self):
        self.it = iter([inputs(s) for s in range(100, 108)])

    def get_next(self):
        return next(self.it, None)


def run(path: str, feed: dict) -> np.ndarray:
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    return sess.run(None, feed)[0].astype(np.float64)


def snr(ref: np.ndarray, x: np.ndarray) -> float:
    err = np.sum((x - ref) ** 2)
    return float("inf") if err == 0 else 10 * np.log10(np.sum(ref**2) / err)


def weight_rounded_reference(float_path: str, q_path: str, out_path: str) -> int:
    """Float model with each weight W replaced by (W_quantized - W_zero_point) * W_scale,
    read straight from the quantized model's initializers (onnxruntime's naming)."""
    fm, qm = onnx.load(float_path), onnx.load(q_path)
    q = {i.name: numpy_helper.to_array(i) for i in qm.graph.initializer}
    users = {}
    for nd in fm.graph.node:
        for k, x in enumerate(nd.input):
            users.setdefault(x, (nd, k))
    count = 0
    for init in fm.graph.initializer:
        name = init.name
        qa = q.get(name + "_quantized")
        if qa is None or qa.dtype not in (np.int8, np.uint8):
            continue
        s = q[name + "_scale"].astype(np.float64)
        z = q.get(name + "_zero_point", np.zeros(())).astype(np.float64)
        orig = numpy_helper.to_array(init)
        nd, _ = users[name]
        if nd.op_type == "LSTM":
            # DynamicQuantizeLSTM stores [dirs, in, 4h] with scales per dir or per (dir, 4h).
            s = s.reshape(s.shape[0], 1, -1) if s.size > 1 else s
            z = z.reshape(z.shape[0], 1, -1) if z.size > 1 else z
            wf = ((qa - z) * s).transpose(0, 2, 1)
        else:
            # MatMul B: per column. Conv: per output channel. quantize_dynamic rewrites Gemm as
            # MatMul with a transposed weight (stored under the same name); QGemm keeps transB.
            transposed = qa.shape != orig.shape
            trans_b = any(a.name == "transB" and a.i for a in nd.attribute)
            axis = 0 if nd.op_type == "Conv" or (trans_b and not transposed) else qa.ndim - 1
            shape = [1] * qa.ndim
            if s.size > 1:
                shape[axis] = s.size
            wf = (qa - z.reshape(shape if z.size > 1 else ())) * s.reshape(
                shape if s.size > 1 else ()
            )
            if transposed:
                wf = wf.T
        assert wf.shape == orig.shape, (name, wf.shape, orig.shape)
        init.CopyFrom(numpy_helper.from_array(wf.astype(np.float32), name))
        count += 1
    onnx.save(fm, out_path)
    return count


def dequant(src: str, dst: str, *extra: str) -> str:
    r = subprocess.run(
        [sys.executable, SCRIPT, src, dst, *extra], check=False, capture_output=True, text=True
    )
    print("    | " + r.stdout.strip().replace("\n", "\n    | "))
    if r.returncode != 0:
        print(r.stderr)
        raise SystemExit(f"dequantize_int8_onnx.py failed on {src}")
    return dst


def op_types(path: str) -> set:
    return {nd.op_type for nd in onnx.load(path).graph.node}


def main(work: str) -> int:
    f32 = os.path.join(work, "float.onnx")
    build_model(f32)
    feeds = [inputs(s) for s in range(3)]
    ref_float = [run(f32, f) for f in feeds]

    def p(name):
        return os.path.join(work, name)

    variants = {}
    quantize_dynamic(f32, p("dyn.onnx"), weight_type=QuantType.QInt8, per_channel=False)
    variants["dynamic, per-tensor, default ops"] = p("dyn.onnx")
    quantize_dynamic(f32, p("dyn_pc.onnx"), weight_type=QuantType.QInt8, per_channel=True)
    variants["dynamic, per-channel, default ops"] = p("dyn_pc.onnx")
    quantize_dynamic(
        f32,
        p("dyn_u8.onnx"),
        weight_type=QuantType.QUInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul", "Conv", "Gemm"],
        extra_options={"MatMulConstBOnly": True},
    )
    variants["dynamic, uint8, per-channel, MatMul+Conv+Gemm, const B only"] = p("dyn_u8.onnx")
    quantize_dynamic(
        f32,
        p("dyn_mm.onnx"),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul"],
        extra_options={"MatMulConstBOnly": False},
    )
    variants["dynamic, MatMul only, also activation x activation"] = p("dyn_mm.onnx")
    # onnxruntime-optimized dynamic model: fused com.microsoft ops (MatMulIntegerToFloat,
    # DynamicQuantizeMatMul, DynamicQuantizeLSTM).
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    so.optimized_model_filepath = p("dyn_pc_ortopt.onnx")
    ort.InferenceSession(p("dyn_pc.onnx"), so, providers=["CPUExecutionProvider"])
    variants["dynamic per-channel, onnxruntime-optimized (fused ops)"] = p("dyn_pc_ortopt.onnx")
    so.optimized_model_filepath = p("dyn_mm_ortopt.onnx")
    ort.InferenceSession(p("dyn_mm.onnx"), so, providers=["CPUExecutionProvider"])
    variants["dynamic MatMul + activation x activation, onnxruntime-optimized"] = p(
        "dyn_mm_ortopt.onnx"
    )
    quantize_static(
        f32,
        p("st_qop.onnx"),
        Reader(),
        quant_format=QuantFormat.QOperator,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    variants["static QOperator, per-channel"] = p("st_qop.onnx")
    quantize_static(
        f32,
        p("st_qdq.onnx"),
        Reader(),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    variants["static QDQ, per-channel"] = p("st_qdq.onnx")

    failed = []
    rows = []
    # com.microsoft MatMulIntegerToFloat (per-column uint8 weights, bias), built by hand since
    # onnxruntime 1.29's optimizer prefers DynamicQuantizeMatMul.
    rng = np.random.default_rng(5)
    bq = rng.integers(0, 256, (16, 8)).astype(np.uint8)
    bzp = rng.integers(120, 136, (8,)).astype(np.uint8)
    bs = (rng.random(8) * 0.01 + 0.002).astype(np.float32)
    bias = rng.standard_normal(8).astype(np.float32)
    g = helper.make_graph(
        [
            helper.make_node("DynamicQuantizeLinear", ["x"], ["xq", "xs", "xzp"]),
            helper.make_node(
                "MatMulIntegerToFloat",
                ["xq", "bq", "xs", "bs", "xzp", "bzp", "bias"],
                ["y"],
                domain="com.microsoft",
            ),
        ],
        "mitf",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 32, 16])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 32, 8])],
        [
            numpy_helper.from_array(v, k)
            for k, v in (("bq", bq), ("bzp", bzp), ("bs", bs), ("bias", bias))
        ],
    )
    mm = helper.make_model(
        g, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)]
    )
    mm.ir_version = 8
    onnx.save(mm, p("mitf.onnx"))
    print("\n== hand-built MatMulIntegerToFloat")
    dequant(p("mitf.onnx"), p("mitf_deq32.onnx"))
    xin = {"x": rng.standard_normal((1, 32, 16)).astype(np.float32)}
    want = xin["x"].astype(np.float64) @ ((bq.astype(np.float64) - bzp) * bs) + bias
    s_ref, s_q = snr(want, run(p("mitf_deq32.onnx"), xin)), snr(want, run(p("mitf.onnx"), xin))
    print(f"    SNR dB: deq32 vs exact float {s_ref:.1f}, int8 vs exact float {s_q:.1f}")
    if s_ref < 90 or "MatMulIntegerToFloat" in op_types(p("mitf_deq32.onnx")):
        failed.append("MatMulIntegerToFloat was not dequantized correctly")
    # An int8 graph input that is only dequantized cannot be turned into float: the script
    # must fail unless --allow-leftover is given.
    g = helper.make_graph(
        [helper.make_node("DequantizeLinear", ["q", "s"], ["y"])],
        "leftover",
        [helper.make_tensor_value_info("q", TensorProto.INT8, [4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
        [numpy_helper.from_array(np.array(0.5, np.float32), "s")],
    )
    lm = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    lm.ir_version = 8
    onnx.save(lm, p("leftover.onnx"))
    for extra, want in (([], 1), (["--allow-leftover"], 0)):
        rc = subprocess.run(
            [sys.executable, SCRIPT, p("leftover.onnx"), p("leftover_out.onnx"), *extra],
            check=False,
            capture_output=True,
            text=True,
        ).returncode
        print(f"leftover DequantizeLinear {' '.join(extra) or '(strict)'}: exit {rc}")
        if rc != want:
            failed.append(f"leftover model {extra}: exit {rc}, want {want}")
    for label, qpath in variants.items():
        print(f"\n== {label}")
        qops = sorted(
            op_types(qpath)
            & {
                "DynamicQuantizeLinear",
                "MatMulInteger",
                "ConvInteger",
                "DynamicQuantizeMatMul",
                "MatMulIntegerToFloat",
                "DynamicQuantizeLSTM",
                "QLinearMatMul",
                "QLinearConv",
                "QGemm",
                "QLinearAdd",
                "QLinearMul",
                "QLinearSigmoid",
                "QLinearSoftmax",
                "QuantizeLinear",
                "DequantizeLinear",
                "QLinearConcat",
                "QLinearLeakyRelu",
                "QLinearGlobalAveragePool",
            }
        )
        print(f"    quantized ops: {', '.join(qops)}")
        base = qpath[:-5]
        d32 = dequant(qpath, base + "_deq32.onnx")
        d16 = dequant(qpath, base + "_deq16.onnx", "--fp16")
        nref = weight_rounded_reference(f32, qpath, base + "_ref.onnx")
        left = op_types(d32) & {
            "DynamicQuantizeLinear",
            "MatMulInteger",
            "ConvInteger",
            "QuantizeLinear",
            "DequantizeLinear",
        }
        res = {k: [] for k in ("q_f", "d_f", "d_q", "d_ref", "h_f", "h_d")}
        for feed, rf in zip(feeds, ref_float):
            q, d, h, r = (
                run(qpath, feed),
                run(d32, feed),
                run(d16, feed),
                run(base + "_ref.onnx", feed),
            )
            res["q_f"].append(snr(rf, q))
            res["d_f"].append(snr(rf, d))
            res["d_q"].append(snr(q, d))
            res["d_ref"].append(snr(r, d))
            res["h_f"].append(snr(rf, h))
            res["h_d"].append(snr(d, h))
        m = {k: min(v) for k, v in res.items()}
        print(f"    {nref} weights rounded in ref; SNR dB (min over {len(feeds)} inputs):")
        print(
            f"      int8  vs float {m['q_f']:6.1f}   deq32 vs float {m['d_f']:6.1f}   "
            f"deq32 vs int8 {m['d_q']:6.1f}"
        )
        print(
            f"      deq32 vs ref   {m['d_ref']:6.1f}   deq16 vs float {m['h_f']:6.1f}   "
            f"deq16 vs deq32 {m['h_d']:6.1f}"
        )
        rows.append((label, m))
        checks = [
            (not left, f"quant ops left in fp32 output: {left}"),
            (m["d_ref"] > 90, "deq32 does not match the weight-rounded float model"),
            (m["d_f"] > m["q_f"] - 1.0, "deq32 is further from float than int8 is"),
            (m["d_q"] > 30, "deq32 is far from the int8 model"),
            (m["h_d"] > 40, "fp16 output is far from fp32"),
        ]
        for ok, msg in checks:
            if not ok:
                failed.append(f"{label}: {msg}")
                print(f"    FAIL: {msg}")

    print("\nsummary (min SNR dB): int8/float  deq32/float  deq32/int8  deq32/ref  deq16/float")
    for label, m in rows:
        print(
            f"  {m['q_f']:6.1f} {m['d_f']:12.1f} {m['d_q']:11.1f} {m['d_ref']:10.1f} "
            f"{m['h_f']:11.1f}   {label}"
        )
    if failed:
        print("\nFAILED:\n  " + "\n  ".join(failed))
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1:
        os.makedirs(sys.argv[1], exist_ok=True)
        sys.exit(main(sys.argv[1]))
    with tempfile.TemporaryDirectory() as d:
        sys.exit(main(d))
