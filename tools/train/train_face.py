#!/usr/bin/env python3
"""Trains a face model from a recorded training session (see runtime/src/train/trainer.h).

    python train_face.py --addon --session <session dir> --out <session dir>/model [--epochs N] [--threads N]

Reads <session>/session.json and every step_<id>.bin, trains a small CNN (grayscale image -> the shapes the recorded
steps cover) and writes
    <out>/personal.onnx         input [1, 1, H, W] float32 = pixel / 255, output [1, K] (raw, clamp01 in the runtime)
    <out>/personal.json         the model description for the face pipeline
    <out>/reference.json        a few held-out images (reference_inputs.bin) with the torch outputs, so the ONNX file
    <out>/reference_inputs.bin  can be checked against an ONNX runtime
With --addon the model is for running beside the built-in one, so it keeps only the shapes that it follows better on
held-out frames than the built-in model does (even with its range fitted), and shapes that the built-in one lacks.
Progress goes to stdout as one JSON object per line (start / epoch / done / error). Needs only torch (numpy is not
used); the ONNX file is written by onnx_writer.py.
"""

import argparse
import glob
import json
import math
import os
import random
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import onnx_writer  # noqa: E402

SHAPE_COUNT = 45   # The built-in model's shapes: the first labels, and the base values of every sample.


class TrainError(Exception):
    pass


def emit(**event):
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def log(msg):
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


# ---- Session ----------------------------------------------------------------------------------------------------

def read_session(session_dir):
    path = os.path.join(session_dir, "session.json")
    if not os.path.isfile(path):
        raise TrainError("no session.json in %s" % session_dir)
    try:
        with open(path, "r", encoding="utf-8") as f:
            s = json.load(f)
    except ValueError as e:
        raise TrainError("session.json is not valid JSON: %s" % e)
    shapes = s.get("shapes")
    if not isinstance(shapes, list) or len(shapes) < SHAPE_COUNT or not all(isinstance(x, str) for x in shapes):
        raise TrainError("session.json: \"shapes\" must list at least the %d built-in shapes" % SHAPE_COUNT)
    image = s.get("image", {})
    width, height = int(image.get("width", 0)), int(image.get("height", 0))
    if width <= 0 or height <= 0:
        raise TrainError("session.json: bad \"image\" size")
    # The built-in shape that covers an extra shape more coarsely: takes without extra labels get its label.
    parents = [-1] * len(shapes)
    for name, base in (s.get("extra_base") or {}).items():
        if name in shapes and base in shapes:
            parents[shapes.index(name)] = shapes.index(base)
    # In a take of talking, only the tongue labels are known.
    steps = (s.get("routine") or {}).get("steps") or []
    talk = {"step_%s.bin" % x.get("id") for x in steps if isinstance(x, dict) and x.get("path") == "talk"}
    return {"shapes": shapes, "width": width, "height": height, "parents": parents, "talk": talk}


def read_header(path):
    """(width, height, labels per sample, header size, bytes per sample) of a take."""
    name = os.path.basename(path)
    with open(path, "rb") as f:
        head = f.read(24)
    if len(head) >= 16 and head[:8] == b"BBLTRN01":
        w, h = struct.unpack("<II", head[8:16])
        labels, base, size = SHAPE_COUNT, SHAPE_COUNT, 16
    elif len(head) == 24 and head[:8] == b"BBLTRN02":
        w, h, labels, base = struct.unpack("<IIII", head[8:24])
        size = 24
    else:
        raise TrainError("%s: not a training sample file (bad magic)" % name)
    if not (0 < w <= 4096 and 0 < h <= 4096 and SHAPE_COUNT <= labels <= 1024 and base == SHAPE_COUNT):
        raise TrainError("%s: bad header" % name)
    return w, h, labels, size, 8 + 4 * (labels + base) + w * h


def read_step(path, sess, stride):
    """(images uint8 [n, H, W], labels [n, all shapes], base [n, 45]) of one take, every `stride`-th sample."""
    import torch
    import torch.nn.functional as F
    if sys.byteorder != "little":
        raise TrainError("big-endian hosts are not supported")
    w, h, label_count, header, record = read_header(path)
    with open(path, "rb") as f:
        data = f.read()
    body = len(data) - header
    if body % record:
        raise TrainError("%s: size %d is not a whole number of %d-byte samples"
                         % (os.path.basename(path), len(data), record))
    if body == 0:
        return None
    raw = torch.frombuffer(bytearray(data[header:]), dtype=torch.uint8).view(body // record, record)
    del data
    raw = raw[::stride]
    a, b = 8 + 4 * label_count, 8 + 4 * (label_count + SHAPE_COUNT)
    have = torch.nan_to_num(raw[:, 8:a].contiguous().view(torch.float32), nan=0.0).clamp(0, 1)
    labels = torch.zeros(raw.shape[0], len(sess["shapes"]))
    k = min(label_count, labels.shape[1])
    labels[:, :k] = have[:, :k]
    for i in range(k, labels.shape[1]):
        if sess["parents"][i] >= 0:
            labels[:, i] = labels[:, sess["parents"][i]]
    base = raw[:, a:b].contiguous().view(torch.float32).clone()
    meta = os.path.splitext(path)[0] + ".json"
    try:
        with open(meta, "r", encoding="utf-8") as f:
            if str(json.load(f).get("base_model", "")).startswith("custom:"):
                base.fill_(float("nan"))   # Not the values of the built-in model.
    except (OSError, ValueError, AttributeError):
        pass
    images = raw[:, b:].contiguous().view(-1, h, w)
    if (w, h) != (sess["width"], sess["height"]):
        out = torch.empty(images.shape[0], sess["height"], sess["width"], dtype=torch.uint8)
        for i in range(0, images.shape[0], 256):
            x = F.interpolate(images[i:i + 256].unsqueeze(1).float(), size=(sess["height"], sess["width"]),
                              mode="bilinear", align_corners=False)
            out[i:i + 256] = x.squeeze(1).round_().clamp_(0, 255).to(torch.uint8)
        images = out
    return images, labels, base


def load_samples(session_dir, sess, max_samples):
    import torch
    files = sorted(glob.glob(os.path.join(session_dir, "step_*.bin")))
    files = [p for p in files if os.path.basename(p) not in sess["talk"]]
    if not files:
        raise TrainError("no recorded steps (step_*.bin) in %s" % session_dir)
    n_of, scale = [], 1.0
    for p in files:
        w, h, _, header, record = read_header(p)
        n_of.append((os.path.getsize(p) - header) // record)
        scale = min(scale, w / sess["width"], h / sess["height"])
    stride = max(1, math.ceil(sum(n_of) / max_samples)) if max_samples > 0 else 1
    # One preallocated tensor for all images (no second copy when joining the steps).
    images = torch.empty(sum(math.ceil(n / stride) for n in n_of), sess["height"], sess["width"], dtype=torch.uint8)
    labels, base, counts, n = [], [], [], 0
    for p in files:
        r = read_step(p, sess, stride)
        if r is None:
            log("%s: no samples, skipped" % os.path.basename(p))
            continue
        images[n:n + r[0].shape[0]] = r[0]
        n += r[0].shape[0]
        labels.append(r[1])
        base.append(r[2])
        counts.append(r[0].shape[0])
    if n == 0:
        raise TrainError("the session has no samples")
    return images[:n], torch.cat(labels), torch.cat(base), counts, stride, scale


def pick_outputs(sess, labels, addon):
    """The label columns to train: the shapes that some take reaches. A shape without a take has label 0 in every
    sample, so the model would learn to switch it off."""
    shapes, parents = sess["shapes"], sess["parents"]
    cols = [i for i in range(len(shapes)) if labels[:, i].max().item() > 0.01]
    if not cols:
        raise TrainError("record at least one expression step (not only Neutral)")

    def same(i, j):
        return (labels[:, i] - labels[:, j]).abs().max().item() < 0.01

    out = []
    for i in cols:
        if parents[i] >= 0 and same(i, parents[i]):
            continue   # Only recorded together with its base shape, which the runtime uses for it already.
        if addon and i < SHAPE_COUNT and shapes[i].endswith(("Left", "Right")):
            stem, side = (shapes[i][:-4], "Right") if shapes[i].endswith("Left") else (shapes[i][:-5], "Left")
            other = shapes.index(stem + side) if stem + side in shapes else -1
            if other >= 0 and same(i, other):
                continue   # Only two-sided takes: the model would make it always even, the built-in one does not.
        out.append(i)
    if not out:
        raise TrainError("the recorded steps have nothing to add to the built-in model; record more steps")
    return out


def balanced_error(pred, y):
    """The mean absolute error, half from the samples with the expression and half from those without; None if either
    is missing."""
    on = y > 0.05
    if not on.any() or on.all():
        return None
    e = (pred - y).abs()
    return (e[on].mean().item() + e[~on].mean().item()) / 2


def choose_shapes(sess, cols, pred, labels, base, train_idx, val_idx):
    """The positions in `cols` where the new model beats the built-in one on the held-out samples. The left and right
    side of a shape are judged together: one side from each model would move unevenly."""
    import torch
    shapes = sess["shapes"]

    def side_free(name):
        for side in ("Left", "Right"):
            if name.endswith(side):
                return name[:-len(side)]
        return name

    errors_of = {}   # position in cols -> (new error, built-in error), None = not known
    tr, va = torch.tensor(train_idx), torch.tensor(val_idx)
    keep = []
    for k, i in enumerate(cols):
        y = labels[va, i]
        new = balanced_error(pred[:, k], y)
        src = i if i < SHAPE_COUNT else sess["parents"][i]
        old = None
        if src >= 0 and torch.isfinite(base[:, src]).any():
            # The built-in value as it is, and with the best range (what a correction or auto calibration can do).
            bt, yt = base[tr, src], labels[tr, i]
            ok = torch.isfinite(bt)
            bt, yt = bt[ok], yt[ok]
            bv = base[va, src]
            okv = torch.isfinite(bv)
            if len(bt) > 1 and okv.any():
                var = bt.var(unbiased=False).item()
                gain = ((bt - bt.mean()) * (yt - yt.mean())).mean().item() / var if var > 1e-8 else 0.0
                fit = (bv - bt.mean()) * gain + yt.mean()
                errors = [balanced_error(v[okv].clamp(0, 1), y[okv]) for v in (bv, fit)]
                old = min((e for e in errors if e is not None), default=None)
        errors_of[k] = (new, old)
    for k, i in enumerate(cols):
        both = [errors_of[j] for j, c in enumerate(cols) if side_free(shapes[c]) == side_free(shapes[i])]
        news, olds = [n for n, _ in both], [o for _, o in both]
        if None in news:
            good = False
        elif None not in olds:
            good = sum(news) < 0.8 * sum(olds)   # A clear gain: only the new model saw this very recording.
        else:
            good = sum(news) < 0.2 * len(news)
        new, old = errors_of[k]
        log("%-22s error %s, built-in %s: %s%s" % (shapes[i], "-" if new is None else "%.3f" % new,
                                                   "-" if old is None else "%.3f" % old, "keep" if good else "drop",
                                                   " (judged with its other side)" if len(both) > 1 else ""))
        if good:
            keep.append(k)
    return keep


def split(counts, val_fraction, seed, labels):
    """Per step, holds out contiguous chunks (about val_fraction of the samples) for validation. They cover every shape
    that the step reaches, or that shape could not be judged."""
    rng = random.Random(seed)
    train_idx, val_idx, offset = [], [], 0
    chunks = 20
    for n in counts:
        idx = list(range(offset, offset + n))
        offset += n
        if n < 40 or val_fraction <= 0:
            train_idx += idx
            continue
        # Split the step into `chunks` contiguous pieces and hold out enough of them for val_fraction; a margin of
        # a few frames around a held-out piece is dropped so neighbouring (near identical) frames do not leak.
        bounds = [round(i * n / chunks) for i in range(chunks + 1)]
        order = list(range(chunks))
        rng.shuffle(order)
        take = labels[offset - n:offset]
        peak = take.max(dim=0).values
        strong = [take[bounds[c]:bounds[c + 1]].max(dim=0).values >= 0.7 * peak for c in range(chunks)]
        held, missing = set(), peak > 0.05
        while missing.any():   # The chunk that shows the most of the shapes still missing.
            best = max((c for c in order if c not in held), key=lambda c: int((strong[c] & missing).sum()))
            held.add(best)
            missing = missing & ~strong[best]
        for c in order:
            if len(held) >= round(chunks * val_fraction):
                break
            held.add(c)
        margin = max(1, n // 100)
        for c in range(chunks):
            a, b = bounds[c], bounds[c + 1]
            if c in held:
                val_idx += idx[a:b]
            else:
                lo = a + (margin if c - 1 in held else 0)
                hi = b - (margin if c + 1 in held else 0)
                train_idx += idx[lo:hi]
    return train_idx, val_idx


def sample_weights(labels, share=0.3, limit=8.0):
    """How often to use each sample. Some expressions are nearly always recorded together: the mouth is open in every
    tongue step, so "mouth open" alone would already look like "tongue out". The samples that show the one without the
    other then count more, up to `limit` times, until they are about `share` of the samples with that expression."""
    import torch
    on = labels > 0.2
    weights = torch.ones(labels.shape[0])
    for a in range(labels.shape[1]):
        total = int(on[:, a].sum())
        if total == 0:
            continue
        for b in range(labels.shape[1]):
            apart = on[:, a] & ~on[:, b]
            n = int(apart.sum())
            if a == b or n == 0 or n >= share * total:
                continue
            boost = min(limit, share * (total - n) / ((1 - share) * n))
            weights[apart] = weights[apart].clamp(min=boost)
    return weights


# ---- Model -------------------------------------------------------------------------------------------------------

# (out channels, kernel, stride) of each conv block. The last one only reduces the channels: its output is
# flattened, not averaged, so the head knows where things are (the tip of the tongue, a mouth corner).
BLOCKS = [(16, 3, 2), (32, 3, 2), (48, 3, 2), (64, 3, 2), (96, 3, 2), (96, 3, 1), (24, 1, 1)]


def build_model(k, width, height):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            layers, c, w, h = [], 1, width, height
            for out, kernel, stride in BLOCKS:
                w, h = (w + stride - 1) // stride, (h + stride - 1) // stride
                layers += [nn.Conv2d(c, out, kernel, stride, kernel // 2, bias=False), nn.BatchNorm2d(out),
                           nn.ReLU(inplace=True)]
                c = out
            self.features = nn.Sequential(*layers)
            self.drop = nn.Dropout(0.2)
            self.head = nn.Linear(c * w * h, k)

        def forward(self, x):
            return self.head(self.drop(self.features(x).flatten(1)))

    return Net()


def folded_layers(model):
    """[(weight, bias, stride)] of every conv with its BatchNorm folded in (eval statistics)."""
    import torch
    import torch.nn as nn
    out, mods = [], list(model.features)
    for i, m in enumerate(mods):
        if isinstance(m, nn.Conv2d):
            bn = mods[i + 1]
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            w = m.weight * scale.view(-1, 1, 1, 1)
            b = bn.bias - bn.running_mean * scale
            if m.bias is not None:
                b = b + m.bias * scale
            out.append((w.detach().float().contiguous(), b.detach().float().contiguous(), m.stride[0]))
    return out


def folded_forward(layers, head, x):
    """The exported graph, in torch (checks the BatchNorm folding)."""
    import torch.nn.functional as F
    for w, b, s in layers:
        x = F.relu(F.conv2d(x, w, b, stride=s, padding=w.shape[-1] // 2))
    return F.linear(x.flatten(1), head.weight, head.bias)


def tensor_bytes(t):
    import array
    a = array.array("f", t.detach().float().contiguous().flatten().tolist())
    return a.tobytes()


def export_onnx(model, width, height, k, path):
    layers = folded_layers(model)
    g = onnx_writer.Graph("personal_face")
    g.input("input", [1, 1, height, width])
    x = "input"
    for i, (w, b, s) in enumerate(layers):
        wn = g.initializer("conv%d.weight" % i, list(w.shape), onnx_writer.FLOAT, tensor_bytes(w))
        bn = g.initializer("conv%d.bias" % i, list(b.shape), onnx_writer.FLOAT, tensor_bytes(b))
        ks = w.shape[-1]
        c = g.node("Conv", [x, wn, bn], ["conv%d" % i], kernel_shape=[ks, ks], pads=[ks // 2] * 4,
                   strides=[s, s], dilations=[1, 1], group=1)
        x = g.node("Relu", [c], ["relu%d" % i])
    x = g.node("Flatten", [x], ["flat"], axis=1)
    hw = g.initializer("head.weight", [k, model.head.in_features], onnx_writer.FLOAT, tensor_bytes(model.head.weight))
    hb = g.initializer("head.bias", [k], onnx_writer.FLOAT, tensor_bytes(model.head.bias))
    g.node("Gemm", [x, hw, hb], ["output"], transB=1, alpha=1.0, beta=1.0)
    g.output("output", [1, k])
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(g.model_bytes(doc="Babble personal face model"))
    os.replace(tmp, path)
    return layers


# ---- Training ----------------------------------------------------------------------------------------------------

def augment(x, gen, sharpness=1.0, shift=0.05, zoom=0.06):
    """Random shift (+-`shift`), scale (+-`zoom`), small rotation, brightness / contrast, blur and noise; x in 0..1.
    sharpness < 1: some takes have smaller images, so others are blurred to that size at random. Else the model could
    tell old and new takes (and so their expressions) apart by the blur."""
    import torch
    import torch.nn.functional as F
    b, _, h, w = x.shape
    if sharpness < 0.99:
        small = F.interpolate(x, size=(max(8, round(h * sharpness)), max(8, round(w * sharpness))), mode="bilinear",
                              align_corners=False, antialias=True)
        soft = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)
        pick = (torch.rand(b, generator=gen) < 0.5).float().view(b, 1, 1, 1)
        x = pick * soft + (1 - pick) * x

    def u(lo, hi):
        return torch.rand(b, generator=gen) * (hi - lo) + lo

    s = u(1 - zoom, 1 + zoom)
    a = u(-0.05, 0.05)   # radians, about +-3 degrees
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0] = s * torch.cos(a)
    theta[:, 0, 1] = -s * torch.sin(a)
    theta[:, 1, 0] = s * torch.sin(a)
    theta[:, 1, 1] = s * torch.cos(a)
    theta[:, 0, 2] = u(-2 * shift, 2 * shift)   # The image is 2 units wide.
    theta[:, 1, 2] = u(-2 * shift, 2 * shift)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * u(0.75, 1.25).view(b, 1, 1, 1) + mean + u(-0.1, 0.1).view(b, 1, 1, 1)
    blur = (torch.rand(b, generator=gen) < 0.3).float().view(b, 1, 1, 1)
    x = blur * F.avg_pool2d(x, 3, 1, 1, count_include_pad=False) + (1 - blur) * x
    x = x + torch.randn(x.shape, generator=gen) * u(0, 0.03).view(b, 1, 1, 1)
    return x.clamp_(0, 1)


def batches(idx, batch_size, images, labels_all):
    import torch
    for i in range(0, len(idx), batch_size):
        sel = torch.tensor(idx[i:i + batch_size], dtype=torch.long)
        yield images[sel].unsqueeze(1).float().div_(255.0), labels_all[sel]


def evaluate(model, idx, images, labels, batch_size, loss_fn):
    import torch
    if not idx:
        return None
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x, y in batches(idx, batch_size * 2, images, labels):
            total += loss_fn(model(x), y).item() * x.shape[0]
    return total / len(idx)


def train(args):
    import torch
    import torch.nn as nn

    torch.set_num_threads(max(1, args.threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    try:
        os.nice(args.nice)
    except (AttributeError, OSError):
        pass
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    sess = read_session(args.session)
    images, all_labels, base, counts, stride, sharpness = load_samples(args.session, sess, args.max_samples)
    cols = pick_outputs(sess, all_labels, args.addon)
    labels = all_labels[:, cols].contiguous()
    outputs = [sess["shapes"][i] for i in cols]
    train_idx, val_idx = split(counts, args.val_fraction, args.seed, labels)
    n, k = images.shape[0], len(outputs)
    if len(train_idx) == 0:
        raise TrainError("no training samples")
    log("%d samples from %d steps (every %d), %d train / %d val, %d shapes: %s"
        % (n, len(counts), stride, len(train_idx), len(val_idx), k, " ".join(outputs)))
    emit(event="start", samples=n, shapes=k, epochs=args.epochs)

    model = build_model(k, sess["width"], sess["height"])
    log("model: %d parameters" % sum(p.numel() for p in model.parameters()))
    loss_fn = nn.MSELoss() if args.loss == "mse" else nn.HuberLoss(delta=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # Neighbouring frames are nearly the same, so a random part of a large session per epoch loses little.
    per_epoch = min(len(train_idx), args.epoch_samples) if args.epoch_samples > 0 else len(train_idx)
    steps_per_epoch = math.ceil(per_epoch / args.batch)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, min(steps_per_epoch, total_steps // 20))

    def lr_at(step):
        if step < warmup:
            return (step + 1) / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * p))

    pool = torch.tensor(train_idx)
    weights = sample_weights(labels[pool]) if args.balance else torch.ones(len(train_idx))
    log("balance: %d of %d samples count more, up to %.1f times" % (int((weights > 1).sum()), len(weights), weights.max()))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    gen = torch.Generator().manual_seed(args.seed)
    best, best_state, val_loss = None, None, None
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        if weights.max() > 1:
            order = pool[torch.multinomial(weights, per_epoch, replacement=True, generator=gen)].tolist()
        else:
            order = random.sample(train_idx, per_epoch)
        total = 0.0
        for x, y in batches(order, args.batch, images, labels):
            if x.shape[0] < 2:
                continue   # BatchNorm needs more than one sample.
            x = augment(x, gen, sharpness, args.shift, args.zoom)
            loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * x.shape[0]
        train_loss = total / len(order)
        val_loss = evaluate(model, val_idx, images, labels, args.batch, loss_fn)
        if val_loss is None:
            val_loss = evaluate(model, train_idx, images, labels, args.batch, loss_fn)
        if best is None or val_loss < best:
            best = val_loss
            best_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
        log("epoch %d/%d: loss %.5f, val_loss %.5f, %.1f s" % (epoch, args.epochs, train_loss, val_loss,
                                                                time.time() - t0))
        emit(event="epoch", epoch=epoch, epochs=args.epochs, loss=round(train_loss, 6), val_loss=round(val_loss, 6))

    model.load_state_dict(best_state)
    model.eval()

    if args.addon:
        if not val_idx:
            raise TrainError("the takes are too short to compare the new model with the built-in one")
        with torch.no_grad():
            pred = torch.cat([model(x) for x, _ in batches(val_idx, args.batch * 2, images, labels)]).clamp(0, 1)
        keep = choose_shapes(sess, cols, pred, all_labels, base, train_idx, val_idx)
        if not keep:
            raise TrainError("the new model does no shape better than the built-in one; the built-in one stays")
        head = nn.Linear(model.head.in_features, len(keep))
        with torch.no_grad():
            head.weight.copy_(model.head.weight[keep])
            head.bias.copy_(model.head.bias[keep])
        model.head = head.eval()
        outputs = [outputs[i] for i in keep]
        k = len(outputs)

    os.makedirs(args.out, exist_ok=True)
    onnx_path = os.path.join(args.out, "personal.onnx")
    layers = export_onnx(model, sess["width"], sess["height"], k, onnx_path)

    # The reference: a few held-out images with the torch outputs, checked against the folded (exported) graph.
    ref_pool = val_idx if val_idx else train_idx
    count = min(8, len(ref_pool))
    ref_idx = [ref_pool[round(i * (len(ref_pool) - 1) / max(1, count - 1))] for i in range(count)]
    with torch.no_grad():
        x = images[torch.tensor(ref_idx)].unsqueeze(1).float() / 255.0
        ref = model(x)
        folded = folded_forward(layers, model.head, x)
    diff = (ref - folded).abs().max().item()
    if diff > 1e-3:
        raise TrainError("the exported graph does not match the model (max diff %g)" % diff)
    with open(os.path.join(args.out, "reference_inputs.bin"), "wb") as f:
        f.write(bytes(images[torch.tensor(ref_idx)].contiguous().flatten().tolist()))
    with open(os.path.join(args.out, "reference.json"), "w", encoding="utf-8") as f:
        json.dump({"inputs_index": ref_idx, "inputs_file": "reference_inputs.bin",
                   "width": sess["width"], "height": sess["height"],
                   "note": "inputs: uint8 images, input tensor = pixel / 255; outputs: raw model outputs (before clamp01)",
                   "outputs": [[float(v) for v in row] for row in ref.tolist()]}, f)

    spec = {"input": {"layout": "nchw", "size": [sess["width"], sess["height"]], "scale": 1.0 / 255.0,
                      "mean": [0.0], "std": [1.0]},
            "output_index": 0, "outputs": outputs, "activation": "clamp01",
            "trained": {"samples": n, "epochs": args.epochs, "val_loss": best, "created": int(time.time())}}
    tmp = os.path.join(args.out, "personal.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)
    os.replace(tmp, os.path.join(args.out, "personal.json"))
    try:
        import resource
        log("peak memory %.0f MB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    except ImportError:
        pass
    emit(event="done", model=os.path.abspath(onnx_path), val_loss=round(best, 6), outputs=outputs)


def main():
    p = argparse.ArgumentParser(description="Train a face model from a recorded session.")
    p.add_argument("--addon", action="store_true",
                   help="for running beside the built-in model: keep only the shapes that it does better")
    p.add_argument("--session", required=True, help="the session folder (session.json, step_*.bin)")
    p.add_argument("--out", help="the output folder (default <session>/model)")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--loss", choices=["mse", "huber"], default="mse")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--epoch-samples", type=int, default=4000,
                   help="train on this many random samples per epoch, which limits the time (0 = all)")
    p.add_argument("--max-samples", type=int, default=12000,
                   help="use every n-th sample above this many (memory: about 50 kB per sample)")
    p.add_argument("--balance", type=int, default=1, help="0 = use every sample equally (see sample_weights)")
    p.add_argument("--shift", type=float, default=0.05, help="augmentation: the largest shift, as a part of the image")
    p.add_argument("--zoom", type=float, default=0.06, help="augmentation: the largest change of the scale")
    p.add_argument("--nice", type=int, default=10, help="added to the process niceness")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    if args.out is None:
        args.out = os.path.join(args.session, "model")
    try:
        if args.epochs < 1:
            raise TrainError("--epochs must be at least 1")
        try:
            import warnings
            warnings.filterwarnings("ignore", message=".*NumPy.*")   # torch without numpy warns; it is not used
            import torch  # noqa: F401
        except ImportError as e:
            raise TrainError("PyTorch is not available: %s" % e)
        train(args)
    except TrainError as e:
        emit(event="error", message=str(e))
        return 1
    except Exception as e:   # noqa: BLE001
        import traceback
        traceback.print_exc(file=sys.stderr)
        emit(event="error", message="%s: %s" % (type(e).__name__, e))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
