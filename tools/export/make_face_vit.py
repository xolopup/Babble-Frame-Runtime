#!/usr/bin/env python3
"""Make the model files of "Adapt to my face" from Baballonia's faceModel.onnx (the one with a 240x240 input):

  python tools/export/make_face_vit.py faceModel.onnx runtime/resources/models

face_vit_240_int8.onnx  the model with int8 weights in its transformer blocks (about 2.5 times faster on the headset), and with
                        the 768 features before its last layer as a second output, "head_normed"
face_vit_240.head       its last layer, which "Adapt to my face" starts from (see runtime/src/model/face_head.h)

It edits the protobuf bytes, so it needs only numpy."""
import json, os, struct, sys
import numpy as np

SHAPES_H = os.path.join(os.path.dirname(__file__), "../../runtime/src/model/face_shapes.h")


# ---- Protobuf ----
def read_varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 127) << s
        s += 7
        if c < 128:
            return r, i


def varint(n):
    o = b""
    while n > 127:
        o += bytes([n & 127 | 128])
        n >>= 7
    return o + bytes([n])


def msg(field, data):
    return varint(field << 3 | 2) + varint(len(data)) + data


def num(field, n):
    return varint(field << 3) + varint(n)


def fields(b):
    """(number, value, raw bytes) of each field."""
    i = 0
    while i < len(b):
        start = i
        k, i = read_varint(b, i)
        kind = k & 7
        if kind == 2:
            n, i = read_varint(b, i)
            v = b[i:i + n]
            i += n
        elif kind == 0:
            v, i = read_varint(b, i)
        else:
            n = 4 if kind == 5 else 8
            v = b[i:i + n]
            i += n
        yield k >> 3, v, b[start:i]


# ---- ONNX ----
def tensor(name, a):
    kind = {"float32": 1, "uint8": 2, "int8": 3}[str(a.dtype)]
    return b"".join(num(1, d) for d in a.shape) + num(2, kind) + msg(8, name.encode()) + msg(9, a.tobytes())


def node(op, inputs, outputs, domain="", ints={}):
    return (b"".join(msg(1, x.encode()) for x in inputs) + b"".join(msg(2, x.encode()) for x in outputs) +
            msg(4, op.encode()) +
            b"".join(msg(5, msg(1, k.encode()) + num(3, v) + num(20, 2)) for k, v in ints.items()) +
            (msg(7, domain.encode()) if domain else b""))


def read_tensor(v):
    dims, name, raw = [], "", b""
    for f, x, _ in fields(v):
        if f == 1 and isinstance(x, int):
            dims.append(x)
        elif f == 1:
            j = 0
            while j < len(x):
                d, j = read_varint(x, j)
                dims.append(d)
        elif f == 8:
            name = x.decode()
        elif f == 9:
            raw = x
    return name, dims, raw


def read_node(v):
    inputs, outputs, op, attrs = [], [], "", {}
    for f, x, _ in fields(v):
        if f == 1:
            inputs.append(x.decode())
        elif f == 2:
            outputs.append(x.decode())
        elif f == 4:
            op = x.decode()
        elif f == 5:
            a = {k: y for k, y, _ in fields(x)}
            attrs[a[1].decode()] = a.get(3)
    return op, inputs, outputs, attrs


def convert(graph, tensors):
    """The graph with int8 weights for every MatMul and Attention of the blocks (one scale for each column; the last layer
    stays as it is) and the features as an output."""
    nodes, rest = [], b""
    weights = {}
    for f, v, raw in fields(graph):
        if f == 5:
            name, dims, data = read_tensor(v)
            weights[name] = v
            tensors[name] = (dims, data)
        elif f == 1:
            nodes.append((*read_node(v), v))
        else:
            rest += raw
    out, added = [], []

    def quantized(name):
        dims, data = tensors[name]
        a = np.frombuffer(data, "<f4").reshape(dims)
        s = np.maximum(np.abs(a).max(0), 1e-8) / 127
        added.extend([tensor(name + "_q", np.clip(np.round(a / s), -127, 127).astype("int8")),
                      tensor(name + "_s", s.astype("float32")), tensor(name + "_z", np.zeros(len(s), "int8"))])
        del weights[name]
        return [name + "_q", name + "_s", name + "_z"]

    for op, i, o, attrs, raw in nodes:
        if op == "Attention":
            q, s, z = quantized(i[1])
            p = o[0] + "_i"
            out += [node("DynamicQuantizeLinear", [i[0]], [p, p + "s", p + "z"]),
                    node("QAttention", [p, q, i[2], p + "s", s, "", p + "z", z], o, "com.microsoft",
                         {"num_heads": attrs["num_heads"]})]
        elif op == "MatMul" and i[1] in weights and i[1] != "proj_w":
            q, s, z = quantized(i[1])
            out.append(node("DynamicQuantizeMatMul", [i[0], q, s, z], o, "com.microsoft"))
        else:
            out.append(raw)
    dim = lambda n: msg(1, num(1, n))
    features = msg(1, b"head_normed") + msg(2, msg(1, num(1, 1) + msg(2, dim(1) + dim(768))))
    return (b"".join(msg(1, x) for x in out) + b"".join(msg(5, x) for x in [*weights.values(), *added]) + rest +
            msg(12, features))


def main():
    src, out = sys.argv[1:]
    data = open(src, "rb").read()
    tensors = {}
    model = b"".join(msg(7, convert(v, tensors)) if f == 7 else raw for f, v, raw in fields(data))
    with open(os.path.join(out, "face_vit_240_int8.onnx"), "wb") as f:
        f.write(model)

    def get(name, shape):
        dims, raw = tensors[name]
        a = np.frombuffer(raw, "<f4").reshape(dims)
        return a if a.ndim < 2 or tuple(a.shape) == shape else a.T

    w, b, p = get("head_w", (44, 768)), get("head_b", None).reshape(-1), get("proj_w", (44, 45))
    text = open(SHAPES_H, encoding="utf-8").read()
    names = text.split("kShapes", 1)[1].split("{", 1)[1].split("}", 1)[0]
    names = [n.strip().strip('"') for n in names.replace("\n", " ").split(",") if n.strip().startswith('"')]
    assert w.shape == (44, 768) and b.shape == (44,) and p.shape == (44, 45) and len(names) == 45, (w.shape, b.shape, p.shape, len(names))
    head = json.dumps({"features": 768, "rows": 44, "outputs": names, "seed": 0.5}).encode()
    with open(os.path.join(out, "face_vit_240.head"), "wb") as f:
        f.write(b"BBLHEAD1" + struct.pack("<I", len(head)) + head)
        for a in (w, b, p):
            f.write(a.astype("<f4").tobytes())


main()
