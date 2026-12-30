#!/usr/bin/env python3
"""Writes a synthetic training session (session.json + step_<id>.bin + step_<id>.json, the format of
runtime/src/train/trainer.h) for testing train_face.py. The images encode the labels: a dark "mouth" whose height is
jawOpen, a bright spot whose size and position follow mouthSmileLeft, a bright "tongue" blob for tongueOut that moves
with its direction, and spots for the frown and jawClench, with random jitter and noise. The jaw step is in the older format.

    python make_synthetic_session.py <out dir> [--fps 30] [--size 224] [--repeat 1]

Uses torch for the images if it is available (fast), else plain Python (slow; use a small --fps).
"""

import argparse
import json
import math
import os
import random
import struct
import time

SHAPES = [
    "cheekPuffLeft", "cheekPuffRight", "cheekSuckLeft", "cheekSuckRight", "jawOpen",
    "jawForward", "jawLeft", "jawRight", "noseSneerLeft", "noseSneerRight",
    "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight", "mouthRollUpper",
    "mouthRollLower", "mouthShrugUpper", "mouthShrugLower", "mouthClose", "mouthSmileLeft",
    "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft",
    "mouthPressRight", "mouthStretchLeft", "mouthStretchRight", "tongueOut", "tongueUp",
    "tongueDown", "tongueLeft", "tongueRight", "tongueRoll", "tongueBendDown",
    "tongueCurlUp", "tongueSquish", "tongueFlat", "tongueTwistLeft", "tongueTwistRight",
]
BASE_COUNT = len(SHAPES)
SHAPES += ["lipFunnelUpper", "jawClench"]   # Two of the extra shapes, enough for a test.
EXTRA_BASE = {"lipFunnelUpper": "mouthFunnel"}

ROUTINE = {
    "name": "synthetic", "prep_s": 2.5, "relax_s": 1.0, "ramp_s": 1.2, "release_s": 1.2,
    "steps": [
        {"id": "neutral", "targets": {}, "hold_s": 2.0},
        {"id": "jaw_open", "targets": {"jawOpen": 1.0}, "hold_s": 2.0},
        {"id": "smile_left", "targets": {"mouthSmileLeft": 0.8}, "hold_s": 2.0},
        {"id": "frown", "targets": {"mouthFrownLeft": 1.0, "mouthFrownRight": 1.0}, "hold_s": 2.0},
        {"id": "jaw_clench", "targets": {"jawClench": 1.0}, "hold_s": 2.0},
        {"id": "tongue_follow", "path": "dot", "hold_s": 24.0,
         "targets": {"tongueOut": 1.0, "jawOpen": 0.4, "tongueUp": 1.0, "tongueDown": 1.0, "tongueLeft": 1.0,
                     "tongueRight": 1.0}},
    ],
}
OLD_FORMAT = {"jaw_open"}   # Written as an older runtime did: 45 labels, 128 x 128.


def base_model(values, rng):
    """The built-in model that the session pretends to have: exact for the jaw, half as strong as it should be for the
    smile, and blind to the direction of the tongue. A good add-on takes over only what this one cannot do."""
    out = {"jawOpen": values.get("jawOpen", 0.0), "mouthSmileLeft": 0.5 * values.get("mouthSmileLeft", 0.0),
           "tongueOut": values.get("tongueOut", 0.0)}
    return [min(1.0, max(0.0, out.get(s, 0.0) + rng.gauss(0, 0.004))) for s in SHAPES[:BASE_COUNT]]


def step_values(r, step, t):
    """The label values at time t (as step_values() in trainer.cpp, without the lag of the dot)."""
    lab = label_at(r, step, t)
    if lab is None:
        return None
    values = {s: lab * v for s, v in step["targets"].items()}
    if step.get("path"):
        w = 2 * math.pi * min(1.0, max(0.0, (t - r["relax_s"] - r["ramp_s"]) / step["hold_s"]))
        x, y = math.sin(3 * w), math.sin(2 * w)
        n = max(1.0, math.hypot(x, y))
        for shape, v in (("tongueRight", x), ("tongueLeft", -x), ("tongueUp", y), ("tongueDown", -y)):
            values[shape] *= max(0.0, v / n)
    return values


def label_at(r, step, t):
    if t < r["relax_s"]:
        return 0.0
    t -= r["relax_s"]
    if t < r["ramp_s"]:
        return t / r["ramp_s"]
    t -= r["ramp_s"]
    if t < step["hold_s"]:
        return 1.0
    t -= step["hold_s"]
    if t < r["release_s"]:
        return 1.0 - t / r["release_s"]
    return None


def blobs(values, size, rng):
    """[(cx, cy, rx, ry, value)] of the image for a label vector, in pixels of a size x size image."""
    k = size / 128.0
    dx, dy = rng.uniform(-3, 3) * k, rng.uniform(-3, 3) * k
    jaw = values.get("jawOpen", 0.0)
    smile = values.get("mouthSmileLeft", 0.0)
    tongue = values.get("tongueOut", 0.0)
    out = [(64 * k + dx, 85 * k + dy, 22 * k, (3 + 22 * jaw) * k, 25)]
    out.append(((40 - 14 * smile) * k + dx, (72 - 10 * smile) * k + dy, (5 + 9 * smile) * k, (5 + 9 * smile) * k,
                215))
    if tongue > 0.02:
        x = values.get("tongueRight", 0.0) - values.get("tongueLeft", 0.0)
        y = values.get("tongueDown", 0.0) - values.get("tongueUp", 0.0)
        out.append(((64 + 22 * x) * k + dx, (92 + 18 * y) * k + dy, (3 + 5 * tongue) * k, (3 + 5 * tongue) * k, 190))
    clench, frown = values.get("jawClench", 0.0), values.get("mouthFrownLeft", 0.0)
    if clench > 0.02:
        out.append((20 * k + dx, 100 * k + dy, (2 + 8 * clench) * k, (2 + 8 * clench) * k, 230))
    if frown > 0.02:
        out.append((100 * k + dx, 110 * k + dy, (2 + 8 * frown) * k, (2 + 8 * frown) * k, 230))
    return out


def image_torch(values, size, rng, torch):
    ys = torch.arange(size, dtype=torch.float32).view(-1, 1)
    xs = torch.arange(size, dtype=torch.float32).view(1, -1)
    img = 90 + 40 * xs / size + 20 * ys / size + rng.uniform(-15, 15)
    img = img.expand(size, size).clone()
    for cx, cy, rx, ry, v in blobs(values, size, rng):
        d = ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2
        a = torch.clamp(1.5 - d, 0, 1)   # soft edge
        img = img * (1 - a) + v * a
    img = img + torch.randn(size, size) * 6
    return bytes(img.clamp(0, 255).round().to(torch.uint8).flatten().tolist())


def image_python(values, size, rng):
    shift = rng.uniform(-15, 15)
    bl = blobs(values, size, rng)
    px = bytearray(size * size)
    for y in range(size):
        for x in range(size):
            v = 90 + 40 * x / size + 20 * y / size + shift
            for cx, cy, rx, ry, bv in bl:
                d = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
                a = min(1.0, max(0.0, 1.5 - d))
                v = v * (1 - a) + bv * a
            px[y * size + x] = int(min(255, max(0, v + rng.gauss(0, 6))))
    return bytes(px)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--fps", type=float, default=30)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--repeat", type=int, default=1, help="record each step this many times into its file")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    try:
        import torch
        torch.manual_seed(args.seed)
    except ImportError:
        torch = None
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    now = time.time()
    with open(os.path.join(args.out, "session.json"), "w") as f:
        json.dump({"name": os.path.basename(os.path.abspath(args.out)), "created": int(now), "routine": ROUTINE,
                   "shapes": SHAPES, "extra_base": EXTRA_BASE,
                   "image": {"width": args.size, "height": args.size}}, f, indent=2)
    r = ROUTINE
    total = 0
    for step in r["steps"]:
        duration = r["relax_s"] + r["ramp_s"] + step["hold_s"] + r["release_s"]
        n = int(duration * args.fps)
        old = step["id"] in OLD_FORMAT
        size, labels = (128, BASE_COUNT) if old else (args.size, len(SHAPES))
        data = bytearray(b"BBLTRN01" + struct.pack("<II", size, size) if old else
                         b"BBLTRN02" + struct.pack("<IIII", size, size, labels, BASE_COUNT))
        count = 0
        for rep in range(args.repeat):
            for i in range(n):
                t = i / args.fps
                values = step_values(r, step, t)
                if values is None:
                    continue
                label = [values.get(s, 0.0) for s in SHAPES[:labels]]
                base = base_model(values, rng)
                data += struct.pack("<Q", int((now + rep * 10 + t) * 1e9))
                data += struct.pack("<%df" % labels, *label) + struct.pack("<%df" % BASE_COUNT, *base)
                data += image_torch(values, size, rng, torch) if torch else image_python(values, size, rng)
                count += 1
        with open(os.path.join(args.out, "step_%s.bin" % step["id"]), "wb") as f:
            f.write(data)
        with open(os.path.join(args.out, "step_%s.json" % step["id"]), "w") as f:
            json.dump({"id": step["id"], "samples": count, "recorded_at": int(now), "duration_s": duration,
                       "base": False, "quality": 0.0}, f)
        total += count
    print("wrote %d samples in %d steps to %s" % (total, len(r["steps"]), args.out))


if __name__ == "__main__":
    main()
