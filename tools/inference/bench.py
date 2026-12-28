"""Alternate the Rust reference with the native session. Run after correctness."""
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

from oracle import check, fixture, sha


def benchmark(exe, key, threads):
    path, digest, dims = json.loads((Path(__file__).parent/"cases.json").read_text())["models"][key]
    check(sha(Path(path).read_bytes()) == digest, path)
    env = dict(os.environ, LEGE_CPU_THREADS=str(threads), RAYON_NUM_THREADS=str(threads),
               LEGE_DISABLE_GPU="1", LEGE_CPU_BENCH="1", LEGE_CPU_REFERENCE="0")
    env.pop("LEGE_INFERENCE_PROFILE", None)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)/"input"
        fixture(key, dims, 1).tofile(src)
        run = subprocess.run([exe, "cpu", path, ",".join(map(str, dims)), src, Path(tmp)/"out"],
                             text=True, capture_output=True, env=env)
        check(not run.returncode, run.stderr)
        samples, = [json.loads(s.split("=", 1)[1]) for s in run.stderr.splitlines()
                    if s.startswith("paired_us=")]
        metrics = dict(model=key, threads=threads, input=sha(src.read_bytes()), warmups=2)
        for label, times in zip(["reference", "native"], samples, strict=True):
            check(len(times) == 10 and min(times) > 0, "missing samples")
            metrics[label] = dict(median_us=median(times), p95_us=max(times), samples_us=times)
        metrics["speedup"] = metrics["reference"]["median_us"]/metrics["native"]["median_us"]
        print("LEGE_BENCH", json.dumps(metrics), flush=True)


if __name__ == "__main__":
    for count in (map(int, sys.argv[3:]) if len(sys.argv) > 3 else [1, 4]):
        benchmark(sys.argv[1], sys.argv[2], count)
