"""Compare a candidate against a separately built reference and a widened ORT graph."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np
from oracle import check, delta, fixture, oracle, page, run, sha


def iou(a, b):
    def area(x):
        return max(0., x[2]-x[0])*max(0., x[3]-x[1])
    cross = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return cross/(area(a)+area(b)-cross)


def regions(values, confidence):
    boxes, scores = values.values()
    result = []
    for i in np.argsort(-scores[0].max(0), kind="stable"):
        c = int(scores[0, :, i].argmax())
        score = float(scores[0, c, i])
        box = boxes[0, i].clip(0, 640).tolist()
        if score < confidence:
            break
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        if not any(label == c and iou(other, box) > 0.50 for label, _, other in result):
            result.append((c, score, box))
    return result[:300]


def compare_regions(ref, candidates):
    remaining = list(candidates)
    matches = []
    for c, score, box in ref:
        options = [(iou(box, other), i) for i, (label, _, other) in enumerate(remaining) if label == c]
        check(options, f"missing region {c}")
        overlap, idx = max(options)
        drift = abs(remaining.pop(idx)[1]-score)
        check(overlap >= 0.98 and drift <= 0.01, f"class {c}, IoU {overlap}, drift {drift}")
        matches.append((overlap, drift))
    check(not remaining, "extra detections")
    return matches


def compare(key, truth, candidate):
    check(truth and list(truth) == list(candidate), "missing or reordered outputs")
    for name, ref in truth.items():
        y = candidate[name]
        check(ref.shape == y.shape and ref.size and ref.dtype == y.dtype == np.float32, name)
        check(np.isfinite(ref).all() and np.isfinite(y).all(), "nonfinite output")
    metrics = {name: delta(truth[name], y) for name, y in candidate.items()}
    if key in ("layout", "pp"):
        for conf in (0.35, 0.20):
            ref = regions(truth, conf)
            check(ref, "no layout detections on illustrated page")
            metrics[str(conf)] = compare_regions(ref, regions(candidate, conf))
    else:
        for name, y in candidate.items():
            err = metrics[name]["max"]
            limit = {"rec": .0005, "det": .00001, "tile": .00001, "sauvola": .0001,
                     "portrait": .05, "landscape": .05}[key]
            check(err <= limit, f"{key}/{name} error {err}")
            if key in ("tile", "sauvola"):
                for cutoff in ([.05,.1,.18,.5] if key == "tile" else [-1.5,-1.15,-.78,.5]):
                    flips = (y > cutoff) != (truth[name] > cutoff)
                    check(not (flips & (abs(truth[name]-cutoff) > limit)).any(), "mask polarity")
                    metrics[str(cutoff)] = np.flatnonzero(flips).tolist()
            if key == "rec":
                check(np.array_equal(y.argmax(-1), truth[name].argmax(-1)), "CTC winner")
    return metrics


def report(**data):
    print("LEGE_RESULT", json.dumps(data, allow_nan=False), flush=True)


def main(lane, folder):
    cases = json.loads((Path(__file__).parent/"cases.json").read_text())["models"]
    check(len(cases) == 8, "incomplete manifest")
    suffix = ".exe" if os.name == "nt" else ""
    failed = []
    completed = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if lane == "correctness":
            expected = 32
            for variant in (0, 1):
                for key, (path, digest, dims) in cases.items():
                    check(sha(Path(path).read_bytes()) == digest, path)
                    x = fixture(key, dims, variant)
                    widened, truth = oracle(path, x)
                    for threads in (1, 4):
                        os.environ.update(RAYON_NUM_THREADS=str(threads), LEGE_CPU_THREADS=str(threads))
                        case = f"{key}-{variant}-t{threads}"
                        stats = {}
                        try:
                            for binary, mode in [("frozen", "reference"), ("inference_check", "cpu")]:
                                start = time.perf_counter()
                                y = run(folder/(binary+suffix), mode, path, x, tmp/mode, truth)
                                stats[binary] = time.perf_counter()-start
                                if mode == "reference":
                                    baseline = y
                            stats["frozen_delta"] = {n: delta(baseline[n], v) for n, v in y.items()}
                            check(all(np.array_equal(v, baseline[n]) for n, v in y.items()),
                                  "native result differs from frozen reference")
                            stats["ort_delta"] = compare(key, truth, y)
                        except Exception as error:
                            traceback.print_exc()
                            failed.append(case)
                            stats["failure"] = str(error)
                        report(type="case", id=case, input=sha(x.tobytes()), oracle=widened,
                               ok=case not in failed, **stats)
                        completed.append(case)
        elif lane == "stress":
            expected = 8
            exe = folder/("inference_stress"+suffix)
            subprocess.run([exe, "budget"], check=True, env=dict(os.environ, LEGE_CPU_BUDGET_MB="1"))
            page().save(tmp/"page.png")
            rss = []
            with subprocess.Popen([exe, tmp/"page.png"], stdout=subprocess.PIPE, text=True) as proc:
                for line in proc.stdout:
                    check(line.startswith("chunk "), line)
                    pages, kb, ms, probes = map(int, line.split()[1:])
                    check(pages == (len(completed)+1)*73 and probes == 0, line)
                    if os.name != "nt":
                        check(kb > 0, "missing RSS")
                    rss.append(kb)
                    report(type="case", id=str(pages), ok=True, rss_kib=kb, elapsed_ms=ms, probes=probes)
                    completed.append(pages)
            check(proc.returncode == 0, "stress failed")
            check(max(rss[2:])-min(rss[2:]) <= 96*1024, "RSS growth after warmup")
        else:
            raise ValueError(lane)
    report(type="summary", lane=lane, expected=expected, failed=failed, skipped=expected-len(completed))
    check(len(set(completed)) == expected and not failed, "incomplete suite")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
