"""Measure complete CPU PDF jobs. Run baseline and candidates against the same frozen two pages."""
import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
from time import monotonic

import psutil
import pymupdf

from exports import pdf_info
from oracle import check, sha


def measure(exe, source, dest, args, sessions, expected):
    dest.mkdir()
    env = dict(os.environ, LEGE_CPU_THREADS=str(args.threads), LEGE_CPU_SESSIONS=str(sessions),
               LEGE_CPU_BUDGET_MB=str(args.budget), RAYON_NUM_THREADS=str(args.threads),
               LEGE_CPU_REFERENCE="0", LEGE_LAYOUT_TRACE="1", LEGE_BBOX_TRACE="1")
    for name in ("LEGE_CPU_BENCH", "LEGE_INFERENCE_PROFILE", "LEGE_GPU_STARTUP_RETRY",
                 "LEGE_FORCE_CPU_BINARIZATION", "LEGE_BINARIZATION_BACKEND"):
        env.pop(name, None)
    cmd = [exe, source, "all", str(args.height), "--cpu", "--no-cover", "--no-ocr",
           "--binarization", args.mode, "--text-format", "jbig2", "--original-images",
           "--output", dest]
    peak = 0
    with (dest/"stderr.log").open("wb") as log, (dest/"stdout.log").open("wb") as progress:
        start = monotonic()
        with subprocess.Popen(cmd, env=env, stdout=progress, stderr=log) as proc:
            worker = psutil.Process(proc.pid)
            try:
                while proc.poll() is None:
                    try:
                        info = worker.memory_info()
                        peak = max(peak, getattr(info, "peak_wset", info.rss))
                    except psutil.NoSuchProcess:
                        break
                    try:
                        proc.wait(timeout=.05)
                    except subprocess.TimeoutExpired:
                        if monotonic()-start > 3600:
                            raise TimeoutError(dest)
                code = proc.wait()
            finally:
                if proc.poll() is None:
                    proc.kill()
        elapsed = monotonic()-start
    trace = "\n".join((dest/name).read_text(encoding="utf8", errors="replace")
                      for name in ("stdout.log", "stderr.log"))
    check(code == 0 and "provider=NativeCpu probes=0" in trace and peak > 0, dest)
    if args.mode == "best":
        check("Best uses TileNet on the CPU" in trace, "wrong binarizer")
    plans = [l for l in trace.splitlines() if "planned raw detections=" in l]
    indices = [int(n) for n in re.findall(r"PAGE (\d+) planned raw detections=", trace)]
    check(sorted(indices) == list(range(args.pages)), f"incomplete plan {dest}")
    for label in ("image", "figure_title"):
        check(trace.count("second-nms "+label+" ") == args.pages, label)
    (dest/"plan.json").write_text(json.dumps(plans, indent=2))
    pdf, = dest.glob("*.pdf")
    pages = pdf_info(pdf)
    (dest/"reopened.json").write_text(json.dumps(pages, indent=2))
    check(len(pages) == args.pages and all(p["images"] and not p["text"] for p in pages), dest)
    check(pages[0]["rgb"] != pages[1]["rgb"], "fixture must distinguish page order")
    check(pages == (expected or pages[:2]*(args.pages//2)), f"output mismatch {dest}")
    row = dict(run=dest.name, binary=sha(exe.read_bytes()), source=sha(source.read_bytes()),
               threads=args.threads, sessions=sessions, budget_mb=args.budget, mode=args.mode,
               pages=len(pages), seconds=elapsed, ppm=60*len(pages)/elapsed, peak_kib=peak//1024)
    (dest/"timing.json").write_text(json.dumps(row, indent=2))
    print(json.dumps(row), flush=True)
    return pages, row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--pages", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--baseline-sessions", type=int, choices=(1, 2), default=1,
                        help="Set to 2 when the previous CLI supports concurrent CPU sessions")
    parser.add_argument("--budget", type=int, default=768)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--mode", choices=["best", "fast"], default="best")
    args = parser.parse_args()
    check(args.pages >= 2 and args.pages % 2 == 0 and args.rounds > 0, "expected pairs of pages")
    check(2 <= args.threads <= psutil.cpu_count() and args.budget > 0, "invalid CPU budget")
    args.dest.mkdir(parents=True)
    source = args.dest/"pages.pdf"
    with pymupdf.open(args.source) as pair, pymupdf.open() as book:
        check(len(pair) == 2, "expected two-page fixture")
        for _ in range(args.pages//2):
            book.insert_pdf(pair)
        book.save(source)
    expected = None
    trials = {0: [], 1: [], 2: []}
    for r in range(args.rounds):
        for n in ((0, 1, 2) if r % 2 == 0 else (2, 1, 0)):
            label = f"sessions-{n}" if n else "baseline"
            exe = args.candidate if n else args.baseline
            pages, row = measure(exe, source, args.dest/f"round-{r}-{label}", args, n or args.baseline_sessions, expected)
            if expected is None:
                expected = pages
            trials[n].append(row)
    baseline = median(row["ppm"] for row in trials[0])
    for n, rows in trials.items():
        ppm = median(row["ppm"] for row in rows)
        print(json.dumps(dict(build="candidate" if n else "baseline", sessions=n or args.baseline_sessions,
                              median_ppm=ppm, speedup=ppm/baseline,
                              peak_kib=max(row["peak_kib"] for row in rows))))
