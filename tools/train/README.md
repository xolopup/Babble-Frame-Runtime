# Face model trainer

`train_face.py` trains a small CNN on a training session recorded by the runtime (the format is described in
`runtime/src/train/trainer.h`) and writes an ONNX model for the face pipeline: an add-on that runs beside the
built-in model (`--addon`, what the runtime uses), or a full model that can replace it. It needs only
PyTorch (numpy is not used); the ONNX file is written by `onnx_writer.py`, a dependency-free protobuf writer.

## PyTorch on the headset

"Install PyTorch" on the Train page runs `install_pytorch.sh`: about 250 MB to download and 1 GB on disk, all in
`<data dir>/pytorch` with its own Python, so that system updates cannot break it. A Python with torch at `training.python`
in the config goes first.

## Run by hand

```sh
PY=~/.local/share/babble-frame-runtime/pytorch/venv/bin/python          # any Python with torch
$PY train_face.py --addon --session <data dir>/training/sets/<set> --out <out dir> \
    [--epochs 25] [--threads 4]
```

Other options: `--batch 64`, `--lr 2e-3`, `--loss mse|huber`, `--val-fraction 0.1`, `--epoch-samples 4000` (random
samples per epoch, which limits the training time), `--max-samples 12000` (every
n-th sample is used above this, about 50 kB of memory per sample), `--nice 10`, `--seed 1`.

Output in `--out`:

| file | |
|---|---|
| `personal.onnx` | input `[1, 1, H, W]` float32 = pixel / 255, output `[1, K]` (raw; the runtime clamps to 0..1) |
| `personal.json` | the model description (`runtime/src/model/model_spec.h`): input size / scale, the K output names, `clamp01` |
| `reference.json`, `reference_inputs.bin` | up to 8 held-out images (uint8, H x W each) and the torch outputs for them, to check the ONNX file with an ONNX runtime |

K is the number of trained shapes, in the order of `session.json` `"shapes"`: the shapes that the recorded steps cover,
without extra shapes that were only recorded together with the built-in shape they refine (`"extra_base"`). With
`--addon` it also leaves out
- left/right pairs that only have two-sided takes (the model would make them always even), and
- shapes that the built-in model follows about as well on the held-out frames. Its values are in the takes; they are
  compared as they are and with a fitted range, and the new model needs an error at least 20 % lower.
  The left and right side of a shape are judged together, so that both come from the same model.

Expressions that are nearly always recorded together (the open mouth and the tongue) would be learned as one. The samples
that show one without the other count more, up to 8 times (`sample_weights()`; `--balance 0` turns it off).

If nothing is left, it fails and the built-in model stays alone. Old takes (128 x 128, 45 labels) can be mixed with new
ones (224 x 224, all labels): they are scaled up, and new images are blurred to the same detail at random.

Progress goes to stdout as JSON lines (`start`, `epoch`, `done`, `error`), details to stderr; the exit
code is 0 on success.

The model: six 3x3 conv blocks (16, 32, 48, 64, 96 channels with stride 2, then 96 with stride 1; BatchNorm + ReLU,
BatchNorm folded into the convs on export), a 1x1 conv to 24 channels and a linear layer on the flattened 7 x 7 map, so
the output knows where things are, for example the tip of the tongue. about 220k parameters. Training uses augmentation
(shift +-5 %, scale +-6 %, small rotation, brightness / contrast, blur, noise), holds out contiguous chunks of every
step for validation, AdamW with a cosine schedule, and exports the epoch with the lowest validation loss.

## Reference pictures

`make_pictures.py` (needs Pillow) draws the picture of every step into `runtime/resources/train_pictures/<step id>.png`.
Run it again after adding a step to the routine; a dashboard test checks that every step has one.

## Test with a synthetic session

```sh
$PY make_synthetic_session.py /tmp/syn --fps 30
$PY train_face.py --addon --session /tmp/syn --out /tmp/syn/model --epochs 10
```

The synthetic images show the labels as blobs. The pretend built-in model in the takes is exact for `jawOpen` and
`tongueOut`, half as strong as it should be for `mouthSmileLeft`, and blind to the tongue's direction. A good result
keeps the four tongue directions and `jawClench`, and drops `jawOpen`, `tongueOut` and `mouthSmileLeft` (a correction
can fix its range). `mouthFrown*` is left out because the takes are only two-sided.
