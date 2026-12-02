#!/usr/bin/env python3
"""Turn an int8-quantized ONNX model back into a plain float graph (optionally fp16 compute).

The hosted SCNet exports (scnet.int8.onnx, scnet-large.int8.onnx) were made with onnxruntime's
`quantize_dynamic`. On DirectML (RX 6700S) the integer ops it emits (DynamicQuantizeLinear ->
MatMulInteger / ConvInteger -> Cast -> Mul) are much slower than float MatMul / Conv, so this
script folds every quantized weight back to float, `w = (w_int8 - zero_point) * scale`, and
rewires the graph to run float ops. The weights keep their int8 rounding (so the output matches
the int8 model's intent), but activations are no longer quantized, which usually makes the
result *closer* to the original float model than the int8 model was.

Handled patterns (main graph):

* onnxruntime dynamic quant (IntegerOps): `DynamicQuantizeLinear(x)` -> `MatMulInteger` /
  `ConvInteger` -> `Cast(to=float)` -> `Mul(_, a_scale * w_scale)`, per-tensor or per-channel
  weight scales, constant or dynamic (activation x activation) B, the shared `*_scales_mul`
  nodes, and the Conv bias `Reshape` + `Add` (folded back into the Conv's bias input).
* com.microsoft fused ops written by an onnxruntime-optimized model: `DynamicQuantizeMatMul`,
  `MatMulIntegerToFloat` (with optional bias) and `DynamicQuantizeLSTM` (-> float `LSTM`).
* static QOperator quant: `QLinearMatMul`, `QLinearConv` (int32 bias), com.microsoft `QGemm`,
  `QLinearAdd`, `QLinearMul`, `QLinearSigmoid`, `QLinearLeakyRelu`, `QLinearConcat`,
  `QLinearAveragePool`, `QLinearGlobalAveragePool` (NCHW only), `QLinearSoftmax`.
* QDQ: `DequantizeLinear` on constant initializers (per-tensor, per-axis and blocked) is folded
  into a float initializer; `QuantizeLinear` / `DynamicQuantizeLinear` -> (layout ops such as
  Transpose / Reshape / Gather / MaxPool) -> `DequantizeLinear` pairs are removed and the
  layout ops replayed on the float tensor.

Afterwards dead nodes / initializers are dropped, inputs and outputs keep their names, types
and shapes, and the model goes through onnx.checker. Any quantized op that is still left makes
the script exit with status 1 unless `--allow-leftover` is given.

`--fp16` then converts to fp16 compute with fp32 inputs / outputs (onnxconverter-common
`convert_float_to_float16(keep_io_types=True)`, after the Cast clean-up from
convert_roformer_fp16.py). Ops in `--fp16-block` stay fp32; the default keeps the norm
statistics (ReduceMean / Pow / Sqrt), Softmax and the recurrent ops in fp32. Note that for the
RoFormers keeping norms in fp32 cost the whole speed-up, so measure: `--fp16-block none` uses
only onnxconverter-common's own block list.

Usage (onnxconverter-common is MIT; install it with --no-deps, its pins downgrade protobuf):

    pip install onnx numpy && pip install --no-deps onnxconverter-common
    python tools/dequantize_int8_onnx.py scnet.int8.onnx scnet_fp32.onnx
    python tools/dequantize_int8_onnx.py scnet.int8.onnx scnet_fast.onnx --fp16

Test: python tools/test_dequantize_int8_onnx.py (needs onnxruntime too).
"""

import argparse
import heapq
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

MS = "com.microsoft"
ONNX_DOMAINS = ("", "ai.onnx")
FLOAT_TYPES = {TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16, TensorProto.DOUBLE}
# Ops that only move / select elements, so dequantize(op(q)) == op(dequantize(q)) for a
# per-tensor scale. The quantized tensor is input 0 and output 0.
LAYOUT_OPS = {
    "Transpose",
    "Reshape",
    "Squeeze",
    "Unsqueeze",
    "Flatten",
    "Identity",
    "Gather",
    "Slice",
    "Expand",
    "Tile",
    "DepthToSpace",
    "SpaceToDepth",
    "MaxPool",
    "Resize",
}
LEFTOVER_RE = re.compile(r"[Qq]uantiz|Integer|^QLinear|^Q[A-Z]|MatMulNBits|MatMulBnb4")
DEFAULT_FP16_BLOCK = ["ReduceMean", "Pow", "Sqrt", "Softmax", "LSTM", "GRU", "RNN"]


class Unsupported(Exception):
    pass


def attr(n: onnx.NodeProto, name: str, default=None):
    for a in n.attribute:
        if a.name == name:
            return helper.get_attribute_value(a)
    return default


def is_onnx(n: onnx.NodeProto) -> bool:
    return n.domain in ONNX_DOMAINS


def subgraph_inputs(n: onnx.NodeProto):
    """Every name read by nodes inside n's subgraphs (If / Loop / Scan bodies)."""
    for a in n.attribute:
        graphs = [a.g] if a.type == onnx.AttributeProto.GRAPH else list(a.graphs)
        for g in graphs:
            for sn in g.node:
                yield from (x for x in sn.input if x)
                yield from subgraph_inputs(sn)
            yield from (o.name for o in g.output)


def per_axis(v: np.ndarray, rank: int, axis: int, what: str) -> np.ndarray:
    """Shape a scale / zero point so it broadcasts along `axis` of a rank-`rank` tensor."""
    v = np.asarray(v)
    if v.size == 1:
        return v.reshape(())
    shape = [1] * rank
    shape[axis] = v.size
    return v.reshape(-1).reshape(shape) if v.size else v


class Dequantizer:
    def __init__(self, m: onnx.ModelProto):
        self.m = m
        self.g = m.graph
        self.nodes = []
        for n in self.g.node:
            c = onnx.NodeProto()
            c.CopyFrom(n)
            self.nodes.append(c)
        self.inits = {i.name: i for i in self.g.initializer}
        self.new_inits = {}
        self.graph_outputs = {o.name for o in self.g.output}
        self.arrays = {}
        self.counts = Counter()
        self.failures = []
        self.uid = 0
        self.fold_memo = {}
        self.replay_memo = {}
        taken = set(self.inits) | {i.name for i in self.g.input}
        for n in self.nodes:
            taken.update(n.output)
            taken.update(n.input)
            taken.add(n.name)
        self.taken = taken
        self.reindex()

    # ---- bookkeeping -------------------------------------------------------------------
    def reindex(self):
        self.producer = {}
        self.consumers = defaultdict(list)
        for n in self.nodes:
            for o in n.output:
                if o:
                    self.producer[o] = n
            for x in n.input:
                if x:
                    self.consumers[x].append(n)
            for x in subgraph_inputs(n):
                self.consumers[x].append(n)

    def fresh(self, base: str) -> str:
        if base not in self.taken:
            self.taken.add(base)
            return base
        while True:
            self.uid += 1
            name = f"{base}__dq{self.uid}"
            if name not in self.taken:
                self.taken.add(name)
                return name

    def add_init(self, arr: np.ndarray, base: str) -> str:
        name = self.fresh(base)
        self.new_inits[name] = numpy_helper.from_array(arr, name)
        self.arrays[name] = arr
        return name

    def const(self, name: str):
        """Constant value of `name` (initializer, Constant node, or Reshape of constants)."""
        if not name:
            return None
        if name in self.arrays:
            return self.arrays[name]
        arr = None
        if name in self.inits:
            arr = numpy_helper.to_array(self.inits[name])
        elif name in self.new_inits:
            arr = numpy_helper.to_array(self.new_inits[name])
        else:
            p = self.producer.get(name)
            if p is not None and is_onnx(p) and p.op_type == "Constant":
                t = attr(p, "value")
                arr = numpy_helper.to_array(t) if t is not None else None
            elif p is not None and is_onnx(p) and p.op_type == "Reshape":
                data, shape = self.const(p.input[0]), self.const(p.input[1])
                if data is not None and shape is not None:
                    shape = [int(s) if s != 0 else data.shape[i] for i, s in enumerate(shape)]
                    arr = data.reshape(shape)
        if arr is not None:
            self.arrays[name] = arr
        return arr

    def need_const(self, name: str, what: str) -> np.ndarray:
        arr = self.const(name)
        if arr is None:
            raise Unsupported(f"{what} '{name}' is not a constant")
        return arr

    def same_value(self, a: str, b: str) -> bool:
        if a == b:
            return True
        va, vb = self.const(a), self.const(b)
        if a == "" and vb is not None:
            return not np.any(vb)
        if b == "" and va is not None:
            return not np.any(va)
        return (
            va is not None
            and vb is not None
            and va.size == vb.size
            and np.array_equal(va.reshape(-1).astype(np.float64), vb.reshape(-1).astype(np.float64))
        )

    def make(self, op, inputs, outputs, domain="", **attrs) -> onnx.NodeProto:
        n = helper.make_node(op, inputs, outputs, name=self.fresh(op), domain=domain, **attrs)
        self.nodes.append(n)
        return n

    # ---- dequantizing operands ---------------------------------------------------------
    def fold(self, q: str, scale, zp, axis: int, dtype) -> str:
        """Float initializer for constant integer tensor `q`: (q - zp) * scale along `axis`."""
        qa = self.need_const(q, "quantized weight")
        scale = np.asarray(scale)
        dtype = np.dtype(dtype) if dtype is not None else scale.dtype
        zp_arr = np.zeros((), np.float64) if zp is None else np.asarray(zp, np.float64)
        key = (q, scale.tobytes(), scale.shape, zp_arr.tobytes(), zp_arr.shape, axis, dtype.str)
        if key in self.fold_memo:
            return self.fold_memo[key]
        rank = qa.ndim
        ax = axis % rank if rank else 0
        for v, what in ((scale, "scale"), (zp_arr, "zero point")):
            if v.size not in (1, qa.shape[ax] if rank else 1):
                raise Unsupported(
                    f"{what} of '{q}' has {v.size} values, weight shape {list(qa.shape)}, axis {axis}"
                )
        s = per_axis(scale.astype(np.float64), rank, ax, "scale")
        z = per_axis(zp_arr, rank, ax, "zero point")
        w = ((qa.astype(np.float64) - z) * s).astype(dtype)
        name = self.add_init(w, q.removesuffix("_quantized") + "_float")
        self.fold_memo[key] = name
        self.counts["weights folded"] += 1
        return name

    def operand(self, q: str, scale: str, zp: str, axis: int, dtype=None) -> str:
        """Float version of quantized operand `q` with quant params (scale, zp) given by name.
        Constants are folded; activations get a DequantizeLinear that the QDQ pass removes."""
        if self.const(q) is not None:
            s = self.need_const(scale, "weight scale")
            z = self.const(zp) if zp else None
            if zp and z is None:
                raise Unsupported(f"zero point '{zp}' of constant '{q}' is not a constant")
            return self.fold(q, s, z, axis, dtype)
        out = self.fresh(q + "_float")
        ins = [scale, zp] if zp else [scale]
        self.make("DequantizeLinear", [q, *ins], [out])
        return out

    # ---- tracing quantized activations -------------------------------------------------
    def trace(self, t: str):
        """Follow layout ops back from int tensor t. Returns (chain, leaf_kind, leaf) where
        chain is the list of layout nodes from leaf to t."""
        chain = []
        cur = t
        while True:
            if self.const(cur) is not None:
                return chain[::-1], "const", cur
            p = self.producer.get(cur)
            if p is None:
                return chain[::-1], None, cur
            if is_onnx(p) and p.op_type == "DynamicQuantizeLinear" and cur == p.output[0]:
                return chain[::-1], "dql", p
            if is_onnx(p) and p.op_type == "QuantizeLinear":
                return chain[::-1], "ql", p
            if (
                is_onnx(p)
                and p.op_type in LAYOUT_OPS
                and cur == p.output[0]
                and (len(p.output) < 2 or not p.output[1] or not self.consumers.get(p.output[1]))
            ):
                chain.append(p)
                cur = p.input[0]
                continue
            return chain[::-1], None, cur

    def act_scale(self, t: str):
        """Name of the scale that quantized activation t carries, or None for a constant."""
        _, kind, leaf = self.trace(t)
        if kind == "dql":
            return leaf.output[1]
        if kind == "ql":
            return leaf.input[1]
        if kind == "const":
            return None
        raise Unsupported(f"cannot tell where quantized tensor '{t}' comes from")

    def replay(self, chain, src: str) -> str:
        for n in chain:
            key = (n.output[0], src)
            if key not in self.replay_memo:
                out = self.fresh(n.output[0] + "_float")
                c = onnx.NodeProto()
                c.CopyFrom(n)
                c.input[0] = src
                del c.output[:]
                c.output.append(out)
                c.name = self.fresh(n.name or n.op_type)
                self.nodes.append(c)
                self.replay_memo[key] = out
            src = self.replay_memo[key]
        return src

    # ---- pass 1: integer / QLinear ops -> float ops ----------------------------------
    def lower_integer_op(self, q):
        """MatMulInteger / ConvInteger -> Cast -> Mul(scale product)."""
        out0 = q.output[0]
        cons = self.consumers.get(out0, [])
        if out0 in self.graph_outputs or len(cons) != 1 or cons[0].op_type != "Cast":
            raise Unsupported("output is not consumed by exactly one Cast")
        cast = cons[0]
        to = attr(cast, "to")
        if to not in FLOAT_TYPES:
            raise Unsupported("Cast is not to a float type")
        cons = self.consumers.get(cast.output[0], [])
        if cast.output[0] in self.graph_outputs or len(cons) != 1 or cons[0].op_type != "Mul":
            raise Unsupported("Cast output is not consumed by exactly one Mul")
        mul = cons[0]
        prod = mul.input[1] if mul.input[0] == cast.output[0] else mul.input[0]
        p = self.producer.get(prod)
        factors = list(p.input) if p is not None and is_onnx(p) and p.op_type == "Mul" else [prod]

        a, b = q.input[0], q.input[1]
        zps = [q.input[2] if len(q.input) > 2 else "", q.input[3] if len(q.input) > 3 else ""]
        act = [self.act_scale(a), self.act_scale(b)]
        rest = list(factors)
        for s in act:
            if s is not None:
                if s not in rest:
                    raise Unsupported(f"scale product '{prod}' does not use activation scale '{s}'")
                rest.remove(s)
        const_idx = [i for i in (0, 1) if act[i] is None]
        if len(const_idx) > 1:
            raise Unsupported("both operands are constant")
        dtype = helper.tensor_dtype_to_np_dtype(to)
        if const_idx:
            # The remaining factors make up the constant operand's scale.
            w_scale = np.ones((), np.float64)
            for r in rest:
                w_scale = w_scale * self.need_const(r, "weight scale").astype(np.float64)
        elif rest:
            raise Unsupported(f"scale product '{prod}' has extra factors {rest}")

        conv = q.op_type == "ConvInteger"
        float_in = []
        for i, t in enumerate((a, b)):
            if act[i] is not None:
                float_in.append(self.operand(t, act[i], zps[i], -1))
                continue
            if conv:
                axis = 0 if i == 1 else 1  # W: output channels; X: (scalar only)
            else:
                axis = -1 if i == 1 else -2  # B: columns; A: rows
            z = self.const(zps[i]) if zps[i] else None
            if zps[i] and z is None:
                raise Unsupported(f"zero point '{zps[i]}' is not a constant")
            if i == 0 and np.asarray(w_scale).size > 1:
                raise Unsupported("per-row scale on a constant A operand")
            float_in.append(self.fold(t, w_scale, z, axis, dtype))

        attrs = {a_.name: helper.get_attribute_value(a_) for a_ in q.attribute}
        self.make("Conv" if conv else "MatMul", float_in, [mul.output[0]], **attrs)
        self.drop.update(map(id, (q, cast, mul)))
        self.counts[f"{q.op_type} -> {'Conv' if conv else 'MatMul'}"] += 1

    def lower_dynamic_quantize_matmul(self, n):
        a, b, bs = n.input[0], n.input[1], n.input[2]
        bzp = n.input[3] if len(n.input) > 3 else ""
        bias = n.input[4] if len(n.input) > 4 else ""
        fb = self.operand(b, bs, bzp, -1)
        self.matmul_bias(n, a, fb, bias)

    def lower_matmul_integer_to_float(self, n):
        ins = list(n.input) + [""] * (7 - len(n.input))
        a, b, as_, bs, azp, bzp, bias = ins
        fa = self.operand(a, as_, azp, -2)
        fb = self.operand(b, bs, bzp, -1)
        self.matmul_bias(n, fa, fb, bias)

    def matmul_bias(self, n, fa, fb, bias):
        out = n.output[0]
        if bias:
            tmp = self.fresh(out + "_matmul")
            self.make("MatMul", [fa, fb], [tmp])
            self.make("Add", [tmp, bias], [out])
        else:
            self.make("MatMul", [fa, fb], [out])
        self.drop.add(id(n))
        self.counts[f"{n.op_type} -> MatMul"] += 1

    def lower_dynamic_quantize_lstm(self, n):
        ins = list(n.input) + [""] * (12 - len(n.input))
        x, w, r, b, seq, h0, c0, p, ws, wzp, rs, rzp = ins
        folded = []
        for q, s, zp in ((w, ws, wzp), (r, rs, rzp)):
            qa = self.need_const(q, "LSTM weight").astype(np.float64)  # [dirs, in, 4h]
            sa = self.need_const(s, "LSTM scale").astype(np.float64)
            za = self.const(zp).astype(np.float64) if zp else np.zeros(())
            dirs = qa.shape[0]
            for v in (sa, za):
                if v.size not in (1, dirs, dirs * qa.shape[2]):
                    raise Unsupported(f"LSTM scale / zero point shape {list(v.shape)}")
            sa = sa.reshape(dirs, 1, -1) if sa.size > 1 else sa.reshape(())
            za = za.reshape(dirs, 1, -1) if za.size > 1 else za.reshape(())
            wf = ((qa - za) * sa).transpose(0, 2, 1)  # -> LSTM layout [dirs, 4h, in]
            dtype = self.need_const(s, "LSTM scale").dtype
            folded.append(self.add_init(wf.astype(dtype), q.removesuffix("_quantized") + "_float"))
            self.counts["weights folded"] += 1
        inputs = [x, folded[0], folded[1], b, seq, h0, c0, p]
        while inputs and not inputs[-1]:
            inputs.pop()
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        self.make("LSTM", inputs, list(n.output), **attrs)
        self.drop.add(id(n))
        self.counts["DynamicQuantizeLSTM -> LSTM"] += 1

    def requantize(self, n, float_op, float_inputs, ys, yzp, **attrs):
        """Run float_op on float inputs, then QuantizeLinear to n's int output (removed later
        by the QDQ pass when every consumer dequantizes it)."""
        out = n.output[0]
        if ys:
            tmp = self.fresh(out + "_float")
            self.make(float_op, float_inputs, [tmp], **attrs)
            self.make("QuantizeLinear", [tmp, ys, yzp] if yzp else [tmp, ys], [out])
        else:
            self.make(float_op, float_inputs, [out], **attrs)
        self.drop.add(id(n))
        self.counts[f"{n.op_type} -> {float_op}"] += 1

    def lower_qlinear(self, n):
        op = n.op_type
        ins = list(n.input)
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        if attrs.pop("channels_last", 0):
            raise Unsupported("channels_last=1")
        if op == "QLinearMatMul":
            x, xs, xzp, w, ws, wzp, ys, yzp = ins + [""] * (8 - len(ins))
            fx = self.operand(x, xs, xzp, -2)
            fw = self.operand(w, ws, wzp, -1)
            self.requantize(n, "MatMul", [fx, fw], ys, yzp)
        elif op == "QLinearConv":
            x, xs, xzp, w, ws, wzp, ys, yzp, bias = ins + [""] * (9 - len(ins))
            fx = self.operand(x, xs, xzp, 1)
            fw = self.operand(w, ws, wzp, 0)
            fin = [fx, fw]
            if bias:
                bscale = self.need_const(xs, "x scale").astype(np.float64) * self.need_const(
                    ws, "w scale"
                ).astype(np.float64).reshape(-1)
                fb = self.need_const(bias, "bias").astype(np.float64) * bscale
                fin.append(self.add_init(fb.astype(self.const(ws).dtype), bias + "_float"))
            self.requantize(n, "Conv", fin, ys, yzp, **attrs)
        elif op == "QGemm":
            a, as_, azp, b, bs, bzp, c, ys, yzp = ins + [""] * (9 - len(ins))
            trans_b = attrs.get("transB", 0)
            fa = self.operand(a, as_, azp, -1 if attrs.get("transA", 0) else -2)
            fb = self.operand(b, bs, bzp, 0 if trans_b else -1)
            fin = [fa, fb]
            if c:
                alpha = float(attrs.get("alpha", 1.0))
                cs = self.need_const(as_, "A scale").astype(np.float64) * self.need_const(
                    bs, "B scale"
                ).astype(np.float64).reshape(-1)
                fc = self.need_const(c, "bias").astype(np.float64) * cs * alpha
                fin.append(self.add_init(fc.astype(self.const(bs).dtype), c + "_float"))
            attrs["beta"] = 1.0
            self.requantize(n, "Gemm", fin, ys, yzp, **attrs)
        elif op in ("QLinearAdd", "QLinearMul"):
            a, as_, azp, b, bs, bzp, ys, yzp = ins + [""] * (8 - len(ins))
            fa = self.operand(a, as_, azp, 1)
            fb = self.operand(b, bs, bzp, 1)
            self.requantize(n, op.removeprefix("QLinear"), [fa, fb], ys, yzp)
        elif op in (
            "QLinearSigmoid",
            "QLinearLeakyRelu",
            "QLinearSoftmax",
            "QLinearAveragePool",
            "QLinearGlobalAveragePool",
        ):
            x, xs, xzp, ys, yzp = ins + [""] * (5 - len(ins))
            if op == "QLinearSoftmax":
                sm_opset = attrs.pop("opset", 13)
                if (sm_opset >= 13) != (self.opset() >= 13) and attrs.get("axis", -1) != -1:
                    raise Unsupported("Softmax axis semantics differ between opsets")
            fx = self.operand(x, xs, xzp, 1)
            self.requantize(n, op.removeprefix("QLinear"), [fx], ys, yzp, **attrs)
        elif op == "QLinearConcat":
            ys, yzp = ins[0], ins[1]
            rest = ins[2:]
            fin = [
                self.operand(rest[i], rest[i + 1], rest[i + 2], 1) for i in range(0, len(rest), 3)
            ]
            self.requantize(n, "Concat", fin, ys, yzp, **attrs)
        else:
            raise Unsupported("no rule for this op")

    def opset(self) -> int:
        return next((o.version for o in self.m.opset_import if o.domain in ONNX_DOMAINS), 1)

    def pass_lower(self):
        self.drop = set()
        handlers = {
            ("", "MatMulInteger"): self.lower_integer_op,
            ("", "ConvInteger"): self.lower_integer_op,
            (MS, "DynamicQuantizeMatMul"): self.lower_dynamic_quantize_matmul,
            (MS, "MatMulIntegerToFloat"): self.lower_matmul_integer_to_float,
            (MS, "DynamicQuantizeLSTM"): self.lower_dynamic_quantize_lstm,
            ("", "QLinearMatMul"): self.lower_qlinear,
            ("", "QLinearConv"): self.lower_qlinear,
        }
        for op in (
            "QGemm",
            "QLinearAdd",
            "QLinearMul",
            "QLinearSigmoid",
            "QLinearLeakyRelu",
            "QLinearSoftmax",
            "QLinearAveragePool",
            "QLinearGlobalAveragePool",
            "QLinearConcat",
        ):
            handlers[(MS, op)] = self.lower_qlinear
        for n in list(self.nodes):
            h = handlers.get(("" if is_onnx(n) else n.domain, n.op_type))
            if h is None:
                continue
            mark = (len(self.nodes), len(self.new_inits), set(self.drop), Counter(self.counts))
            try:
                h(n)
            except Unsupported as e:
                # Roll back anything this node added.
                del self.nodes[mark[0] :]
                for k in list(self.new_inits)[mark[1] :]:
                    del self.new_inits[k]
                self.fold_memo = {k: v for k, v in self.fold_memo.items() if v in self.new_inits}
                self.drop, self.counts = mark[2], mark[3]
                self.failures.append(f"{n.op_type} '{n.name}': {e}")
        self.nodes = [n for n in self.nodes if id(n) not in self.drop]
        self.reindex()

    # ---- pass 2: QDQ removal -----------------------------------------------------------
    def pass_qdq(self):
        self.drop = set()
        self.rename = {}
        for n in list(self.nodes):
            if not (is_onnx(n) and n.op_type == "DequantizeLinear"):
                continue
            try:
                self.lower_dequantize(n)
            except Unsupported as e:
                self.failures.append(f"DequantizeLinear '{n.name}': {e}")
        self.nodes = [n for n in self.nodes if id(n) not in self.drop]
        self.apply_renames()
        self.reindex()

    def lower_dequantize(self, n):
        t, s = n.input[0], n.input[1]
        zp = n.input[2] if len(n.input) > 2 else ""
        out = n.output[0]
        chain, kind, leaf = self.trace(t)
        if kind == "const":
            sa = self.need_const(s, "scale")
            za = self.const(zp) if zp else None
            dtype = attr(n, "output_dtype", 0)
            dtype = helper.tensor_dtype_to_np_dtype(dtype) if dtype else sa.dtype
            block = attr(n, "block_size", 0)
            if chain and (sa.size > 1 or (za is not None and za.size > 1)):
                raise Unsupported(
                    "per-channel constant reaches DequantizeLinear through layout ops"
                )
            if block:
                qa = self.need_const(leaf, "quantized weight")
                ax = attr(n, "axis", 1) % qa.ndim
                sa = np.repeat(sa, block, axis=ax).take(range(qa.shape[ax]), axis=ax)
                if za is not None:
                    za = np.repeat(za, block, axis=ax).take(range(qa.shape[ax]), axis=ax)
                w = ((qa.astype(np.float64) - (0 if za is None else za)) * sa).astype(dtype)
                src = self.add_init(w, leaf + "_float")
                self.counts["weights folded"] += 1
            elif sa.ndim > 1:
                qa = self.need_const(leaf, "quantized weight")
                w = ((qa.astype(np.float64) - (0 if za is None else za)) * sa).astype(dtype)
                src = self.add_init(w, leaf + "_float")
                self.counts["weights folded"] += 1
            else:
                src = self.fold(leaf, sa, za, attr(n, "axis", 1), dtype)
            self.counts["DequantizeLinear(const) folded"] += 1
        elif kind in ("dql", "ql"):
            if kind == "dql":
                ok = s == leaf.output[1] and zp == leaf.output[2]
            else:
                lzp = leaf.input[2] if len(leaf.input) > 2 else ""
                ok = self.same_value(s, leaf.input[1]) and self.same_value(zp, lzp)
                ok = ok and attr(n, "axis", 1) == attr(leaf, "axis", 1)
            if not ok:
                raise Unsupported(
                    f"quant params differ from those of '{leaf.name or leaf.op_type}'"
                )
            src = leaf.input[0]
            self.counts[f"{leaf.op_type} -> DequantizeLinear pair removed"] += 1
        else:
            raise Unsupported(f"input '{leaf}' is not a constant or a quantized activation")
        src = self.replay(chain, src)
        self.drop.add(id(n))
        if out in self.graph_outputs:
            self.make("Identity", [src], [out])
        else:
            self.rename[out] = src

    def apply_renames(self):
        if not self.rename:
            return

        def resolve(x):
            while x in self.rename:
                x = self.rename[x]
            return x

        def fix(nodes):
            for n in nodes:
                for k, x in enumerate(n.input):
                    if x in self.rename:
                        n.input[k] = resolve(x)
                for a in n.attribute:
                    for g in [a.g] if a.type == onnx.AttributeProto.GRAPH else list(a.graphs):
                        fix(g.node)
                        for o in g.output:
                            if o.name in self.rename:
                                # A subgraph output that is an outer value: route via Identity.
                                ident = helper.make_node("Identity", [resolve(o.name)], [o.name])
                                g.node.append(ident)

        fix(self.nodes)

    # ---- pass 3: tidy up ---------------------------------------------------------------
    def fold_conv_bias(self):
        """Conv(x, w) -> Add(_, Reshape(b, [1, -1, 1, ...])) becomes Conv(x, w, b)."""
        drop = set()
        for n in self.nodes:
            if not (is_onnx(n) and n.op_type == "Conv" and len(n.input) == 2):
                continue
            out = n.output[0]
            cons = self.consumers.get(out, [])
            if out in self.graph_outputs or len(cons) != 1 or cons[0].op_type != "Add":
                continue
            add = cons[0]
            other = add.input[1] if add.input[0] == out else add.input[0]
            b, w = self.const(other), self.const(n.input[1])
            if b is None or w is None or b.ndim != w.ndim or b.dtype != w.dtype:
                continue
            if b.shape[1] != w.shape[0] or b.size != w.shape[0]:
                continue
            n.input.append(self.add_init(b.reshape(-1), other + "_bias"))
            n.output[0] = add.output[0]
            drop.add(id(add))
            self.counts["Conv bias Add folded"] += 1
        self.nodes = [n for n in self.nodes if id(n) not in drop]
        self.reindex()

    def remove_dead(self):
        while True:
            used = set(self.graph_outputs)
            for n in self.nodes:
                used.update(x for x in n.input if x)
                used.update(subgraph_inputs(n))
            alive = [n for n in self.nodes if any(o in used for o in n.output if o)]
            if len(alive) == len(self.nodes):
                break
            self.counts["dead nodes removed"] += len(self.nodes) - len(alive)
            self.nodes = alive
        inits = [i for i in self.g.initializer if i.name in used]
        inits += [i for k, i in self.new_inits.items() if k in used]
        self.counts["dead initializers removed"] += len(self.g.initializer) - sum(
            1 for i in self.g.initializer if i.name in used
        )
        # Old (IR < 4) models also list initializers as graph inputs: drop the removed ones.
        old_init_names = set(self.inits)
        graph_inputs = [i for i in self.g.input if i.name in used or i.name not in old_init_names]
        return inits, graph_inputs

    def topo_sort(self):
        produced = {}
        for idx, n in enumerate(self.nodes):
            for o in n.output:
                if o:
                    produced[o] = idx
        deps = []
        users = defaultdict(list)
        for idx, n in enumerate(self.nodes):
            d = {produced[x] for x in list(n.input) + list(subgraph_inputs(n)) if x in produced}
            d.discard(idx)
            deps.append(len(d))
            for j in d:
                users[j].append(idx)
        ready = [i for i, c in enumerate(deps) if c == 0]
        heapq.heapify(ready)
        order = []
        while ready:
            i = heapq.heappop(ready)
            order.append(i)
            for u in users[i]:
                deps[u] -= 1
                if deps[u] == 0:
                    heapq.heappush(ready, u)
        if len(order) != len(self.nodes):
            raise RuntimeError("graph has a cycle after rewriting")
        self.nodes = [self.nodes[i] for i in order]

    def run(self) -> onnx.ModelProto:
        self.pass_lower()
        self.pass_qdq()
        self.fold_conv_bias()
        inits, graph_inputs = self.remove_dead()
        self.topo_sort()
        g = self.g
        del g.node[:]
        g.node.extend(self.nodes)
        del g.initializer[:]
        g.initializer.extend(inits)
        del g.input[:]
        g.input.extend(graph_inputs)
        del g.value_info[:]  # stale int8 types; onnxruntime re-infers shapes at load
        used_domains = {n.domain for n in iter_nodes(g)}
        keep = [
            o for o in self.m.opset_import if o.domain in ONNX_DOMAINS or o.domain in used_domains
        ]
        del self.m.opset_import[:]
        self.m.opset_import.extend(keep)
        return self.m


def iter_nodes(g: onnx.GraphProto):
    for n in g.node:
        yield n
        for a in n.attribute:
            for sg in [a.g] if a.type == onnx.AttributeProto.GRAPH else list(a.graphs):
                yield from iter_nodes(sg)


def leftover_quant_ops(m: onnx.ModelProto) -> Counter:
    return Counter(n.op_type for n in iter_nodes(m.graph) if LEFTOVER_RE.search(n.op_type))


def dequantize(m: onnx.ModelProto):
    d = Dequantizer(m)
    out = d.run()
    return out, d.counts, d.failures


def type_custom_outputs(m: onnx.ModelProto) -> onnx.ModelProto:
    """Give every custom-domain op output the element type of its first input (true for the
    fused float ops onnxruntime writes: FusedMatMul, Gelu, QuickGelu, BiasGelu, FusedConv...),
    so that onnx shape inference can carry types through the rest of the graph."""
    while True:
        m = onnx.shape_inference.infer_shapes(m)
        g = m.graph
        types = {v.name: v.type.tensor_type.elem_type for v in [*g.value_info, *g.input, *g.output]}
        types.update({i.name: i.data_type for i in g.initializer})
        added = 0
        for n in g.node:
            if n.domain in ONNX_DOMAINS or not n.input or not types.get(n.input[0]):
                continue
            for o in n.output:
                if o and not types.get(o):
                    g.value_info.append(helper.make_tensor_value_info(o, types[n.input[0]], None))
                    types[o] = types[n.input[0]]
                    added += 1
        if not added:
            return m


def to_fp16(m: onnx.ModelProto, block: list) -> onnx.ModelProto:
    import os

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.dont_write_bytecode = True
    from convert_roformer_fp16 import drop_redundant_float_casts
    from onnxconverter_common import float16

    m = drop_redundant_float_casts(m)
    custom = any(n.domain not in ONNX_DOMAINS for n in iter_nodes(m.graph))
    if custom:
        # onnx's shape inference cannot type com.microsoft ops (left by an onnxruntime-optimized
        # model), and without types onnxconverter-common misses the casts around blocked ops.
        m = type_custom_outputs(m)
    ops = list(float16.DEFAULT_OP_BLOCK_LIST) + list(block)
    m = float16.convert_float_to_float16(
        m, keep_io_types=True, op_block_list=ops, disable_shape_infer=custom
    )
    del m.graph.value_info[:]
    return m


def check(m: onnx.ModelProto) -> None:
    onnx.checker.check_model(m)
    if all(n.domain in ONNX_DOMAINS for n in iter_nodes(m.graph)):
        onnx.shape_inference.infer_shapes(m, check_type=True, strict_mode=True)
    else:
        print("  (custom-domain ops present: skipped strict shape inference)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--fp16", action="store_true", help="convert to fp16 compute, fp32 I/O")
    ap.add_argument(
        "--fp16-block",
        default=",".join(DEFAULT_FP16_BLOCK),
        help="comma-separated op types kept fp32 with --fp16, on top of onnxconverter-common's "
        f"defaults ('none' for none; default {','.join(DEFAULT_FP16_BLOCK)})",
    )
    ap.add_argument(
        "--allow-leftover", action="store_true", help="save even if quantized ops remain"
    )
    args = ap.parse_args()

    t = time.time()
    m = onnx.load(args.src)
    print(f"loaded {args.src} ({len(m.graph.node)} nodes) in {time.time() - t:.1f}s")
    before = leftover_quant_ops(m)
    print(
        "  quantized ops in: "
        + (", ".join(f"{k} x{v}" for k, v in sorted(before.items())) or "none")
    )
    m, counts, failures = dequantize(m)
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")
    for f in failures:
        print(f"  NOT HANDLED: {f}")
    left = leftover_quant_ops(m)
    if left or failures:
        if left:
            print(
                "  quantized ops left: " + ", ".join(f"{k} x{v}" for k, v in sorted(left.items()))
            )
        if not args.allow_leftover:
            print("error: quantized ops remain (use --allow-leftover to save anyway)")
            return 1
    print(f"  {len(m.graph.node)} nodes after rewriting")
    check(m)
    if args.fp16:
        block = (
            []
            if args.fp16_block.strip().lower() == "none"
            else [b.strip() for b in args.fp16_block.split(",") if b.strip()]
        )
        t = time.time()
        m = to_fp16(m, block)
        print(
            f"  converted to fp16 (fp32 kept for {', '.join(block) or 'defaults only'}) "
            f"in {time.time() - t:.1f}s"
        )
        check(m)
    onnx.save_model(m, args.dst, save_as_external_data=m.ByteSize() > 2_000_000_000)
    print(f"saved {args.dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
