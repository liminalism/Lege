import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(*args):
    return subprocess.run(args, check=True, capture_output=True)


def samples(path):
    pdf = path.read_bytes()
    marker = pdf.index(b"/Subtype /Image")
    stream = pdf.index(b"stream\n", marker) + len(b"stream\n")
    dictionary = pdf[marker:stream]
    assert b"/BitsPerComponent 16" in dictionary
    assert b"/ColorSpace /DeviceCMYK" in dictionary
    return list(struct.iter_unpack(">4H", zlib.decompress(pdf[stream:])))


parser = argparse.ArgumentParser()
for key in ("writer", "source", "press", "wrong-press", "artifact", "cli", "gs"):
    parser.add_argument(f"--{key}", type=Path, required=True)
args = parser.parse_args()

authored = [
    (65535, 0, 0, 0),
    (0, 65535, 0, 0),
    (0, 0, 0, 65535),
    (0x0102, 0x4050, 0xFEFE, 0x8020),
    (65535, 65535, 65535, 40000),
]
assert samples(args.source) == authored
expected = [
    tuple(json.loads(run(args.cli, "ink", "apply", args.press, args.artifact, *map(str, recipe)).stdout))
    for recipe in authored
]
assert expected[:4] == authored[:4]
assert expected[4] != authored[4]
assert [pixel[3] for pixel in expected] == [pixel[3] for pixel in authored]
assert all(sum(pixel) <= 157284 for pixel in expected)

source_hash = sha(args.source)
with tempfile.TemporaryDirectory(prefix="lege-press-owner-") as folder:
    root = Path(folder)
    output = root / "result"
    command = (args.writer, args.source, args.press, args.artifact, output)
    run(*command)
    pdf = output / "corrected.pdf"
    report = json.loads((output / "correction.json").read_text(encoding="utf-8"))
    assert samples(pdf) == expected
    assert sha(args.source) == report["source_sha256"] == source_hash
    assert sha(args.press) == report["press_sha256"]
    assert sha(args.artifact) == report["artifact_sha256"]
    assert sha(pdf) == report["output_sha256"]
    assert report["schema_version"] == 1
    assert report["preflight"]["schema_version"] == 1
    assert report["sample_count"] == 5 and report["changed_samples"] == 1
    assert report["max_tac_input_u16"] == 236605
    assert report["max_tac_output_u16"] == max(map(sum, expected))

    for path, press in ((output, args.press), (root / "mismatch", args.wrong_press)):
        refused = subprocess.run((args.writer, args.source, press, args.artifact, path), capture_output=True)
        assert refused.returncode != 0
    assert not (root / "mismatch").exists()
    source_bytes = args.source.read_bytes()
    assert source_bytes.count(b"/Interpolate false") == 1
    interpolated = root / "interpolated.pdf"
    # Equal-length substitution keeps the original object offsets valid.
    interpolated.write_bytes(source_bytes.replace(b"/Interpolate false", b"/Interpolate true ", 1))
    refused = subprocess.run((args.writer, interpolated, args.press, args.artifact, root / "interpolated"), capture_output=True)
    assert refused.returncode != 0 and not (root / "interpolated").exists()
    corrupt = root / "damaged.ink"
    damaged = bytearray(args.artifact.read_bytes())
    damaged[-1] ^= 1
    corrupt.write_bytes(damaged)
    refused = subprocess.run((args.writer, args.source, args.press, corrupt, root / "corrupt"), capture_output=True)
    assert refused.returncode != 0 and not (root / "corrupt").exists()
    assert sha(pdf) == report["output_sha256"]

    separations = root / "separations"
    run(args.cli, "separate", pdf, separations, "--gs", args.gs, "--dpi", "72")
    manifest = json.loads((separations / "separations.json").read_text())
    assert (manifest["width"], manifest["height"]) == (50, 10)
    assert [plate["name"] for plate in manifest["plates"]] == ["Cyan", "Magenta", "Yellow", "Black"]
    for i, plate in enumerate(manifest["plates"]):
        gray = run(
            "ffmpeg", "-v", "error", "-i", separations / plate["file"], "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"
        ).stdout
        assert len(gray) == 500
        for x, recipe in zip((5, 15, 25, 35, 45), expected):
            ink = 255 - gray[5 * 50 + x]
            assert abs(ink - round(recipe[i] / 257)) <= 1, (plate["name"], x, ink, recipe)

print("Lege raster correction preserved K, source bytes, and verified Ghostscript plates")
