"""Fixed synthetic cases. ONNX Runtime is only used by the test controller."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def page(variant=0):
    im = Image.new("RGB", (680, 920), "white")
    d = ImageDraw.Draw(im)

    def label(x, y, value, size):
        d.text((x, y), value, font=ImageFont.load_default(size), fill="black")

    label(60, 38, "A survey of water mills", 32)
    d.rectangle((136, 106, 544, 360), fill=(149, 197, 214), outline="black", width=3)
    for r in (107, 85, 23):
        d.ellipse((340-r, 233-r, 340+r, 233+r), outline="black", width=3)
    for angle in np.arange(0, 2*np.pi, np.pi/8):
        d.line((340, 233, 340+102*np.cos(angle), 233+102*np.sin(angle)), fill="black", width=2)
    label(149, 374, "Figure 1. The wheel and the axle", 18)
    for i in range(16):
        s = "The mill wheel conveys power from the stream to the stones."
        y = 420 + 25*i + (i//5)*16
        if variant:
            label(48, y, s[:28], 18)
            label(360, y, s[29:], 18)
        else:
            label(58, y, s[:32 if i % 5 == 4 else 60], 19)
    label(328, 873, str(21+variant), 16)
    return im


def fixture(key, dims, variant):
    if key in ("layout", "pp"):
        a = np.asarray(page(variant).resize((640, 640), Image.Resampling.BILINEAR), np.float32)
        return ((a / 255 - np.float32([.485, .456, .406])) /
                np.float32([.229, .224, .225])).transpose(2, 0, 1)[None].copy()
    return (((np.arange(np.prod(dims))*19+variant*11) % 251).astype("<f4")/250).reshape(dims)


def oracle(path, x, widened_path=None):
    model = onnx.load(path)
    original = model.SerializeToString()
    for t in model.graph.initializer:
        if t.data_type == onnx.TensorProto.FLOAT16:
            a = onnx.numpy_helper.to_array(t).astype("<f4")
            t.CopyFrom(onnx.numpy_helper.from_array(a, name=t.name))
            check(np.array_equal(onnx.numpy_helper.to_array(t), a), t.name)
    raw = model.SerializeToString()
    model.graph.ClearField("initializer")
    before = onnx.load_from_string(original)
    before.graph.ClearField("initializer")
    check(model == before, "oracle changed graph")
    if widened_path is not None:
        widened_path.write_bytes(raw)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.environ.get("RAYON_NUM_THREADS", "2"))
    opts.log_severity_level = 3
    s = ort.InferenceSession(raw, opts, providers=["CPUExecutionProvider"])
    check(s.get_providers() == ["CPUExecutionProvider"] and len(s.get_inputs()) == 1, path)
    values = s.run(None, {s.get_inputs()[0].name: x})
    check(len(values) == len(s.get_outputs()) > 0, "empty output")
    return sha(raw), dict(zip([o.name for o in s.get_outputs()], values, strict=True))


def run(exe, provider, path, x, dest, truth):
    src = dest.parent/"input"
    x.tofile(src)
    cmd = [exe, provider, path, ",".join(map(str, x.shape)), src, dest]
    res = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, check=True)
    rows = [line.split("\t") for line in res.stdout.splitlines()]
    check([r[0] for r in rows] == list(truth), rows)
    outputs = {}
    for i, (name, shape) in enumerate(rows):
        y = np.fromfile(f"{dest}-{i}", "<f4").reshape(json.loads(shape))
        ref = truth[name]
        check(y.shape == ref.shape and y.dtype == ref.dtype == np.float32, name)
        check(y.size and np.isfinite(y).all() and np.isfinite(ref).all(), name)
        outputs[name] = y
    return outputs


def delta(ref, y):
    err = abs(ref-y)
    return dict(max=float(err.max()), mean=float(err.mean()), index=int(err.argmax()),
                sha=sha(y.tobytes()), shape=y.shape)


def freeze(exe, folder):
    manifest = json.loads((Path(__file__).parent/"cases.json").read_text())
    check(sha(Path("Cargo.lock").read_bytes()) == manifest["lock"], "wrong lock")
    print("ORT", ort.__version__, "ONNX", onnx.__version__, "numpy", np.__version__)
    for variant in (0, 1):
        for key, (path, digest, dims) in manifest["models"].items():
            check(sha(Path(path).read_bytes()) == digest, path)
            root = folder/f"{key}-{variant}"
            root.mkdir(parents=True)
            x = fixture(key, dims, variant)
            widened, truth = oracle(path, x)
            np.savez(root/"ort", **truth)
            record = dict(case=root.name, model=digest, oracle=widened, input=sha(x.tobytes()))
            for mode in ("reference", "gpu"):
                result = run(exe, mode, path, x, root/mode, truth)
                record[mode] = {n: delta(truth[n], y) for n, y in result.items()}
            (root/"results.json").write_text(json.dumps(record))
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    freeze(sys.argv[1], Path(sys.argv[2]))
