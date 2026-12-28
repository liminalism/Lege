"""Local release checks. Keep inputs, page plans and reopened results in a fresh directory."""
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import pymupdf
from PIL import Image
from oracle import check, page


def pdf_info(path):
    result = []
    with pymupdf.open(path) as doc:
        for p in doc:
            images = []
            for xref, mask, w, h, _, color, _, _, codec, *_ in p.get_images():
                data = doc.xref_stream_raw(xref)
                images.append(dict(size=[w, h], color=color, codec=codec,
                                   rects=[list(rect) for rect in p.get_image_rects(xref)],
                                   sha=hashlib.sha256(data).hexdigest(),
                                   mask=hashlib.sha256(doc.xref_stream_raw(mask)).hexdigest() if mask else None))
            pixels = p.get_pixmap(colorspace=pymupdf.csRGB)
            check(pixels.width and pixels.height, "missing rendered page")
            result.append(dict(size=list(p.rect), images=images, text=p.get_text(),
                               rgb=hashlib.sha256(pixels.samples).hexdigest()))
    return result


def export(exe, source, dest, options, env=None, fail=False):
    dest.mkdir()
    cmd = [str(exe), str(source), "all", "640", "--no-cover", "--output", str(dest), *options]
    start = time.monotonic()
    run = subprocess.run(cmd, capture_output=True, timeout=900,
                         env=dict(os.environ, LEGE_LAYOUT_TRACE="1", LEGE_BBOX_TRACE="1", **(env or {})))
    log = (run.stdout+b"\n"+run.stderr).decode("utf8", errors="replace")
    (dest/"run.log").write_text(log, encoding="utf8")
    plan = [line for line in log.splitlines() if "second-nms" in line or "PAGE " in line]
    (dest/"plan.json").write_text(json.dumps(plan, indent=2))
    print(dest.name, run.returncode, round(time.monotonic()-start, 2), "seconds", flush=True)
    paths = [p for p in dest.iterdir() if p.suffix in (".pdf", ".djvu", ".epub")]
    if fail:
        check(run.returncode and not paths, log[-700:])
        reason = {"strict": "strict GPU requested", "conflict": "conflicts", "budget": "host budget"}
        check(reason[dest.name] in log, log[-700:])
        return None
    check(not run.returncode and len(paths) == 1, log[-700:])
    if "--cpu" in options:
        check("probes=0" in log and "wgpu: found" not in log, "GPU probe on CPU")
    if dest.name == "rejected":
        check("probes=1" in log and "provider=NativeCpu" in log and "fallback" in log, "missing fallback")
    if dest.name == "gpu" and "probes=" in log:
        check("provider=Wgpu" in log, "hardware test did not use WGPU")
    if "--no-layout" in options:
        check(not any("second-nms" in line for line in plan), "unexpected layout")
    else:
        count = 4 if "--reflow" in options else 2
        check(sum("second-nms image " in line for line in plan) == count, f"{dest}: missing figures")
        check(sum("second-nms figure_title " in line for line in plan) == count, f"{dest}: missing captions")
    path = paths[0]
    if path.suffix == ".pdf":
        result = pdf_info(path)
        check(len(result) == (3 if "--reflow" in options else 2), "page loss")
        for p in result:
            check(p["images"], "missing raster")
            if "--ocr" in options:
                check(p["text"].strip(), "missing OCR")
            elif "--no-ocr" in options:
                check(not p["text"].strip(), "unexpected OCR")
    elif path.suffix == ".djvu":
        result = []
        info = subprocess.check_output(["djvudump", path], text=True)
        check(info.count("FORM:DJVU ") == 2, info[:300])
        for n in [1, 2]:
            raster = dest/f"page{n}.ppm"
            subprocess.run(["ddjvu", "-format=ppm", f"-page={n}", path, raster], check=True)
            with Image.open(raster) as im:
                result.append(dict(size=im.size, rgb=hashlib.sha256(im.tobytes()).hexdigest()))
    else:
        with zipfile.ZipFile(path) as z:
            check(z.testzip() is None, "broken EPUB")
            result = [z.read(n).decode() for n in z.namelist() if n.endswith(".xhtml")]
            check(result, "empty EPUB")
    (dest/"reopened.json").write_text(json.dumps(result, indent=2))
    return path


def preserve_case(exe, original, dest, options):
    # Place an existing JBIG2 page stream on a black foreground above a solid RGB background.
    source = dest.with_suffix(".pdf")
    expected = []
    with pymupdf.open(original) as doc:
        for p in doc:
            ref, _, w, h, *_ = next(x for x in p.get_images() if x[8] == "JBIG2Decode")
            expected.append(hashlib.sha256(doc.xref_stream_raw(ref)).hexdigest())
            doc.update_stream(p.get_contents()[0], b"")
            p.set_contents(p.get_contents()[0])
            for rgb in ((190, 214, 235), (0, 0, 0)):
                # Distinct foreground XObjects prevent PDF image deduplication sharing a mask.
                data = bytearray(bytes(rgb)*(w*h))
                data[0] ^= p.number
                image = pymupdf.Pixmap(pymupdf.csRGB, w, h, bytes(data), False)
                foreground = p.insert_image(p.rect, pixmap=image)
            doc.xref_set_key(foreground, "SMask", f"{ref} 0 R")
            doc.xref_set_key(ref, "Decode", "[1 0]")
        doc.save(source, deflate=True)
    path = export(exe, source, dest, [*options, "--preserve", "--no-layout", "--no-ocr"])
    with pymupdf.open(path) as doc:
        for p, wanted in zip(doc, expected, strict=True):
            hashes = [hashlib.sha256(doc.xref_stream_raw(row[0])).hexdigest()
                      for row in p.get_images() if row[8] == "JBIG2Decode"]
            check(hashes == [wanted], "JBIG2 pass-through failed")
            rgb = p.get_pixmap().pixel(10, 10)
            check(max(abs(a-b) for a,b in zip(rgb, (190,214,235))) <= 4, rgb)


def compare_exports(original, root):
    def read(folder):
        return json.loads((folder/"reopened.json").read_text())

    def chapters(folder):
        return [re.sub(r"_processed_\d+-\d+-\d+_\d+</title>", "</title>", xml)
                for xml in read(folder)]

    for old, new in [("gpu", "gpu"), ("gpu", "cpu"), ("fast", "fast"),
                     ("djvucpu", "djvu"), ("ocrcpu", "ocr")]:
        check(read(original/old) == read(root/new), f"changed {old} -> {new} export")
    check(chapters(original/"epubcpu") == chapters(root/"epub"), "changed EPUB text or coordinates")
    for old, new in zip(read(original/"gpu"), read(root/"rejected"), strict=True):
        pictures = lambda p: [i for i in p["images"] if i["codec"] == "JPXDecode"]
        check(pictures(old) and pictures(old) == pictures(new), "fallback lost picture")


def main(exe, root, lane, original=None):
    root.mkdir(parents=True, exist_ok=False)
    source = root/"fixture.pdf"
    if lane == "before":
        page().save(source, "PDF", save_all=True, append_images=[page(1)], resolution=96)
    else:
        check(lane == "after" and original, "after requires a frozen baseline directory")
        shutil.copyfile(original/"fixture.pdf", source)
    (root/"input.sha256").write_text(hashlib.sha256(source.read_bytes()).hexdigest())
    best = ["--text-format", "jbig2", "--original-images", "--no-ocr", "--binarization", "best"]
    fast = ["--binarization", "fast", "--no-ocr"]
    matched = {"LEGE_FORCE_CPU_BINARIZATION": "1"}
    if lane == "before":
        export(exe, source, root/"gpu", best)
        export(exe, source, root/"fast", fast+["--no-layout"], {"LEGE_DISABLE_GPU": "1"})
        export(exe, source, root/"djvu", fast+["--text-format", "djvu"])
        export(exe, source, root/"djvucpu", fast+["--text-format", "djvu","--fast-resize"], matched)
        export(exe, source, root/"ocrcpu", ["--ocr","--binarization","fast","--fast-resize"], matched)
        export(exe, source, root/"epubcpu", ["--text-format","epub","--ocr","--fast-resize"], matched)
    else:
        skip = {"WGPU_ADAPTER_SKIP": "Intel,NVIDIA,AMD,llvmpipe,Microsoft"}
        export(exe, source, root/"strict", best+["--strict-gpu"], skip, True)
        export(exe, source, root/"conflict", best+["--cpu","--strict-gpu"], fail=True)
        export(exe, source, root/"fast", fast+["--cpu","--no-layout"])
        export(exe, source, root/"gpu", best)
        export(exe, source, root/"rejected", best, skip)
        export(exe, source, root/"djvu", fast+["--cpu","--text-format","djvu"])
        cpu = export(exe, source, root/"cpu", best+["--cpu"])
        preserve_case(exe, cpu, root/"passthrough", ["--cpu"])
        export(exe, source, root/"ocr", ["--cpu","--ocr","--binarization","fast"])
        export(exe, source, root/"gray", ["--no-ocr","--cpu","--grayscale"])
        export(exe, source, root/"flatten", fast+["--cpu","--flatten"])
        export(exe, source, root/"reflow", fast+["--cpu","--reflow"])
        export(exe, source, root/"preserve", fast+["--cpu","--preserve"])
        export(exe, source, root/"epub", ["--cpu","--text-format","epub","--ocr"])
        compare_exports(original, root)
        export(exe, source, root/"budget", best+["--cpu","--no-layout"],
               {"LEGE_CPU_BUDGET_MB": "1"}, True)
        status = subprocess.run([exe, "--cpu", "--status"], capture_output=True, timeout=60)
        check(status.returncode == 0 and b"native CPU" in status.stdout+status.stderr
              and b"wgpu: found" not in status.stderr, "unexpected CPU status")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3],
         Path(sys.argv[4]) if len(sys.argv) > 4 else None)
