"""Compare two release examples, or native vs standalone tract, on identical tensors."""
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile

import numpy as np
import onnx
import psutil

from oracle import check, fixture, oracle, sha
from suite import compare


def peak_kib(pid):
    if os.name == "nt":
        return psutil.Process(pid).memory_info().peak_wset // 1024
    status = Path(f"/proc/{pid}/status")
    if status.exists():
        for line in status.read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    return None


@contextlib.contextmanager
def worker(exe, is_tract, path, dims, folder, label, env):
    mode = env["LEGE_CPU_THREADS"] if is_tract else "cpu"
    args = [exe, mode, path, ",".join(map(str, dims)), folder/"input", folder/label]
    with (folder/(label+".log")).open("w+") as log:
        with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                              env=env, text=True) as proc:
            try:
                ready = proc.stdout.readline().split()
                if len(ready) != 3 or ready[0] != "ready":
                    log.seek(0)
                    raise RuntimeError(f"{label} setup failed {log.read()[-1000:]}")
                yield proc, dict(setup_us=int(ready[1]), first_us=int(ready[2]), samples_us=[])
            finally:
                if proc.poll() is None:
                    proc.kill()


def run_case(args, key, threads, info, tmp):
    path, digest, dims = info
    check(sha(Path(path).read_bytes()) == digest, path)
    x = fixture(key, dims, 1)
    x.tofile(tmp/"input")
    widened = tmp/"wide.onnx" if args.tract else None
    oracle_hash, truth = oracle(path, x, widened)
    if widened:
        fixed = onnx.load(widened)
        for dim, size in zip(fixed.graph.input[0].type.tensor_type.shape.dim, dims, strict=True):
            dim.dim_value = size
        for output, value in zip(fixed.graph.output, truth.values(), strict=True):
            for dim, size in zip(output.type.tensor_type.shape.dim, value.shape, strict=True):
                dim.dim_value = size
        # Stale symbolic intermediate shapes can contradict a concrete input size in tract.
        fixed.graph.ClearField("value_info")
        onnx.save(fixed, widened)
        oracle_hash = sha(widened.read_bytes())
    env = dict(os.environ, LEGE_CPU_THREADS=str(threads), RAYON_NUM_THREADS=str(threads),
               LEGE_DISABLE_GPU="1", LEGE_CPU_SERIES="1", LEGE_CPU_REFERENCE="0")
    for name in ("LEGE_CPU_BENCH", "LEGE_INFERENCE_PROFILE"):
        env.pop(name, None)
    if args.tract:
        env["LEGE_WEIGHT_QUANT"] = "f16"
    data = dict(model=key, threads=threads, shape=dims, input=sha(x.tobytes()),
                graph=oracle_hash if widened else digest, comparator="tract" if args.tract else "baseline")
    with contextlib.ExitStack() as stack:
        workers = [stack.enter_context(worker(exe, label == "baseline" and args.tract, widened or path,
                                              dims, tmp, label, env))
                   for label, exe in [("baseline", args.baseline), ("candidate", args.candidate)]]
        for repeat in range(2 + args.samples):
            for proc, stats in workers[::1 if repeat % 2 == 0 else -1]:
                proc.stdin.write("run\n")
                proc.stdin.flush()
                duration = int(proc.stdout.readline())
                check(duration > 0, "missing sample")
                if repeat >= 2:
                    stats["samples_us"].append(duration)
        for label, (proc, stats) in zip(("baseline", "candidate"), workers, strict=True):
            stats["peak_kib"] = peak_kib(proc.pid)
            proc.stdin.close()
            lines = proc.stdout.read().splitlines()
            check(proc.wait(timeout=30) == 0 and len(lines) == len(truth), f"{label} outputs")
            outputs = {}
            for i, (line, (name, ref)) in enumerate(zip(lines, truth.items(), strict=True)):
                actual_name, shape = line.split("\t")
                check(actual_name == (str(i) if args.tract and label == "baseline" else name), name)
                y = np.fromfile(tmp/f"{label}-{i}", "<f4").reshape(json.loads(shape))
                check(y.shape == ref.shape and np.isfinite(y).all(), name)
                outputs[name] = y
                if label == "candidate" and not args.tract:
                    check(y.tobytes() == (tmp/f"baseline-{i}").read_bytes(), "output changed")
            try:
                compare(key, truth, outputs)
            except ValueError as error:
                raise ValueError(f"{label} parity failed: {error}") from error
            samples = stats["samples_us"]
            stats.update(median_us=median(samples), p95_us=sorted(samples)[math.ceil(.95*len(samples))-1])
            data[label] = stats
    data["speedup"] = data["baseline"]["median_us"]/data["candidate"]["median_us"]
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--tract", action="store_true", help="Use tract as baseline on widened copies")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--models", nargs="+", default=["tile", "layout"])
    parser.add_argument("--samples", type=int, default=10)
    args = parser.parse_args()
    check(args.samples >= 1 and min(args.threads) >= 1, "invalid count")
    manifest = json.loads(Path(__file__).with_name("cases.json").read_text())
    failures = 0
    for count in args.threads:
        for model in args.models:
            with tempfile.TemporaryDirectory() as folder:
                try:
                    row = run_case(args, model, count, manifest["models"][model], Path(folder))
                except Exception as error:
                    row = dict(model=model, threads=count, error=str(error),
                               comparator="tract" if args.tract else "baseline")
                    failures += 1
                print(json.dumps(row), flush=True)
    raise SystemExit(bool(failures))
