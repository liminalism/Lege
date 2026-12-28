"""Run from the repository root with Python 3. Colab only receives public code and synthetic data."""
import difflib
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time


def digest(data):
    return hashlib.sha256(data).hexdigest()


def command(*cmd, **kwargs):
    with subprocess.Popen(cmd, text=True, stderr=subprocess.STDOUT,
                          stdout=kwargs.pop("stdout", subprocess.PIPE), **kwargs) as proc:
        if proc.stdout is not None:
            for line in proc.stdout:
                print(line.rstrip(), flush=True)
    if proc.returncode:
        raise RuntimeError(f"{cmd[0]} failed with exit code {proc.returncode}")


def lock_contents(text):
    import tomllib
    lock = tomllib.loads(text)
    for package in lock["package"]:
        if "dependencies" in package:
            package["dependencies"].sort()
    lock["package"].sort(key=lambda p: (p["name"], p["version"], p.get("source", "")))
    return lock


def bundle():
    # Fetch the original workspace on the VM. Send only test code and inserted Rust lines.
    names = ["tools/inference/" + n for n in ("cases.json", "oracle.py", "suite.py", "test_suite.py", "bench.py", "compare.py")]
    names += ["lege-inference/" + n for n in ("examples/inference_check.rs",
              "examples/inference_stress.rs", "src/vision/backend.rs", "src/vision/execution.rs", "src/vision/execution/plan.rs", "src/vision/reference/native.rs")]
    files = {name: Path(name).read_text(encoding="utf8") for name in names}
    ref = json.loads(files["tools/inference/cases.json"])["revision"]
    edits = {}
    for part in ("binarization/mod", "vision/mod", "vision/onnx/graph", "vision/api",
                 "vision/runtime/compiled", "vision/runtime/device", "vision/session",
                 "vision/reference", "wgpu_setup"):
        name = "src/"+part+".rs"
        original = subprocess.check_output(["git", "show", ref+":lege-gpu/"+name])
        before = original.decode().replace("\r\n", "\n").splitlines(True)
        after = Path("lege-inference", name).read_text(encoding="utf8").splitlines(True)
        diff = difflib.SequenceMatcher(a=before, b=after, autojunk=False)
        changes = [(i, j, "".join(after[m:n])) for kind, i, j, m, n in diff.get_opcodes()
                   if kind != "equal"]
        edits[name] = [digest("".join(after).encode()), changes]
    # Cargo may sort the renamed crate and its dependents differently from a text replacement.
    renamed = subprocess.check_output(["git", "show", ref+":Cargo.lock"]).decode().replace(
        "lege-gpu", "lege-inference").replace("lege_gpu", "lege_inference")
    local = Path("Cargo.lock").read_text()
    if lock_contents(local) != lock_contents(renamed):
        raise RuntimeError("candidate dependencies differ from the pinned revision")
    return json.dumps(dict(files=files, edits=edits, lock=digest(local.encode()),
                           renamed_lock=digest(renamed.encode())), sort_keys=True)


def install(bundle):
    root = Path("lege-inference")
    Path("lege-gpu").rename(root)
    for name, (expected, edits) in bundle["edits"].items():
        path = root/name
        lines = path.read_text().splitlines(True)
        for start, end, change in reversed(edits):
            lines[start:end] = [change]
        source = "".join(lines)
        if digest(source.encode()) != expected:
            raise RuntimeError("overlay mismatch for "+name)
        path.write_text(source)
    for path in [Path("Cargo.lock"), Path("Cargo.toml"), root/"Cargo.toml"]:
        source = path.read_text()
        if "lege-gpu" in source:
            path.write_text(source.replace("lege-gpu", "lege-inference").replace("lege_gpu", "lege_inference"))
    if digest(Path("Cargo.lock").read_bytes()) != bundle["renamed_lock"]:
        raise RuntimeError("candidate lock differs")
    for name, source in bundle["files"].items():
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)


COMPARE_MODELS = ["tile", "layout", "det", "pp"]


def controller(lane, folder, baseline=None, tract=False):
    if lane not in ("correctness", "stress"):
        raise ValueError("expected correctness or stress")
    folder.mkdir(parents=True, exist_ok=False)
    script = folder/"run.py"
    payload = json.loads(bundle())
    if tract:
        for name in ("Cargo.toml", "Cargo.lock", "src/main.rs"):
            path = "tools/inference/tract/"+name
            payload["files"][path] = Path(path).read_text(encoding="utf8")
    if baseline:
        previous = json.loads(Path(baseline).read_text(encoding="utf8"))
        if previous["lock"] != payload["lock"] or previous["files"]["tools/inference/cases.json"] != payload["files"]["tools/inference/cases.json"]:
            raise ValueError("snapshot uses different dependencies or fixtures")
        previous["renamed_lock"] = payload["renamed_lock"]
        payload["previous"] = previous
    script.write_text("PAYLOAD = " + repr(json.dumps(payload, sort_keys=True)) + "\n" + Path(__file__).read_text(encoding="utf8"),
                      encoding="utf8")
    cmd = ["colab", "run", "--high-mem", "--timeout", "3600", str(script), lane]
    print("Replay", subprocess.list2cmdline(cmd), flush=True)
    events = []
    timings = []
    comparisons = dict(baseline=[], tract=[])
    with (folder/"run.log").open("w", encoding="utf8") as log:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf8", errors="replace") as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
                if line.startswith("{") and '"comparator"' in line:
                    row = json.loads(line)
                    comparisons[row["comparator"]].append(row)
                if line.startswith("LEGE_BENCH "):
                    timings.append(json.loads(line.split(" ", 1)[1]))
                if line.startswith("LEGE_RESULT "):
                    events.append(json.loads(line.split(" ", 1)[1]))
    for key, filename in (("baseline", "paired.json"), ("tract", "tract.json")):
        if comparisons[key]:
            (folder/filename).write_text(json.dumps(comparisons[key], indent=2))
    if timings:
        (folder/"timings.json").write_text(json.dumps(timings, indent=2))
    for name in ("manifest", "summary"):
        rows = [e for e in events if e["type"] == name]
        if len(rows) == 1:
            (folder/f"{name}.json").write_text(json.dumps(rows[0], indent=2))
    cases = [e for e in events if e["type"] == "case"]
    (folder/"cases.jsonl").write_text("".join(json.dumps(c)+"\n" for c in cases))
    (folder/"SHA256SUMS").write_text("".join(
        f"{digest(p.read_bytes())}  {p.name}\n" for p in sorted(folder.iterdir()) if p.is_file() and p.name != "SHA256SUMS"))
    if proc.returncode or not (folder/"manifest.json").exists() or not (folder/"summary.json").exists():
        raise RuntimeError("incomplete Colab run")
    if [row["threads"] for row in timings] != [1, 4]:
        raise RuntimeError("missing benchmark pairs")
    for key, requested in (("baseline", baseline), ("tract", tract)):
        rows = comparisons[key]
        if requested and ([r["model"] for r in rows] != COMPARE_MODELS
                          or any("speedup" not in r or r["threads"] != 4 for r in rows)):
            raise RuntimeError(f"incomplete {key} comparison")
    end = events[-1]
    if (end["type"] != "summary" or end["lane"] != lane or end["failed"] or end["skipped"]
            or len(cases) != end["expected"] or len({c["id"] for c in cases}) != len(cases)
            or not cases or not all(c["ok"] for c in cases)):
        raise RuntimeError("case count or outcome mismatch")


def remote(lane, payload):
    from urllib.request import urlretrieve

    def read(path):
        return Path(path).read_text().strip() if Path(path).exists() else "unknown"

    root = Path(tempfile.mkdtemp(prefix="lege-"))
    os.chdir(root)
    ram = {s.split(":")[0]: int(s.split()[1])*1024 for s in read("/proc/meminfo").splitlines()
           if s.startswith(("MemTotal:", "MemAvailable:"))}
    limit = read("/sys/fs/cgroup/memory.max")
    if min(*ram.values(), int(limit) if limit.isdecimal() else ram["MemTotal"]) < 20*2**30:
        raise RuntimeError("Colab high RAM unavailable")
    changes = json.loads(payload)
    files = changes["files"]
    manifest = json.loads(files["tools/inference/cases.json"])
    ref = manifest["revision"]
    os.environ.update(LEGE_DISABLE_GPU="1", LEGE_CPU_BUDGET_MB="768", RAYON_NUM_THREADS="4",
                      LEGE_CPU_THREADS="4", CARGO_BUILD_JOBS="5", CARGO_NET_GIT_FETCH_WITH_CLI="true")
    print("Colab CPU", ram, platform.processor(), digest(payload.encode()), flush=True)
    command("git", "init", "-q")
    command("git", "remote", "add", "origin", "https://github.com/liminalism/Lege.git")
    command("git", "fetch", "--quiet", "--depth=1", "--filter=blob:none", "origin", ref)
    command("git", "checkout", "-q", ref, "--", "Cargo.lock", "Cargo.toml", "rust-toolchain.toml",
            "lege-gpu", "lege-ocr/assets",
            "lege-process/models")
    if digest(Path("Cargo.lock").read_bytes()) != manifest["lock"]:
        raise RuntimeError("baseline lock changed")
    # The desktop workspace has a sibling liminalkit path dependency. Keep its full lock
    # for verification and reject any new package version or checksum in the projected lock.
    import tomllib
    original_lock = Path("Cargo.lock").read_bytes()
    original_manifest = read("Cargo.toml")

    def project(crate):
        Path("Cargo.toml").write_text('[workspace]\nresolver="2"\nmembers=["'+crate+'"]\n[workspace.package]'+
                                     original_manifest.split("[workspace.package]", 1)[1])
        command("cargo", "metadata", "--quiet", "--format-version", "1", "--filter-platform",
                "x86_64-unknown-linux-gnu", stdout=subprocess.DEVNULL)
        locked = {(p["name"], p["version"], p.get("checksum")) for p in tomllib.loads(original_lock.decode())["package"]}
        for p in tomllib.loads(read("Cargo.lock"))["package"]:
            if p["name"] != crate and (p["name"], p["version"], p.get("checksum")) not in locked:
                raise RuntimeError("dependency drift "+str(p))

    if not shutil.which("rustup"):
        url = "https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init"
        urlretrieve(url, "rustup-init")
        urlretrieve(url+".sha256", "sha")
        if digest(Path("rustup-init").read_bytes()) != read("sha").split()[0]:
            raise RuntimeError("rustup checksum mismatch")
        Path("rustup-init").chmod(0o700)
        command("./rustup-init", "-y", "--profile", "minimal", "--no-modify-path",
                "--default-toolchain", "none")
        os.environ["PATH"] = str(Path.home()/".cargo/bin")+":"+os.environ["PATH"]
    rustc = subprocess.check_output(["rustc", "-Vv"], text=True)
    cpu = dict(s.split(":", 1) for s in read("/proc/cpuinfo").split("\n\n")[0].splitlines() if ":" in s)
    cpu = {k.strip(): v.strip() for k, v in cpu.items()}
    print("LEGE_RESULT", json.dumps(dict(
        type="manifest", lane=lane, revision=ref, overlay=digest(payload.encode()),
        boot=read("/proc/sys/kernel/random/boot_id"), ram=ram, cgroup=limit,
        cpu=cpu.get("model name"), isa=cpu.get("flags"), quota=read("/sys/fs/cgroup/cpu.max"),
        affinity=sorted(os.sched_getaffinity(0)), os=platform.platform(), rustc=rustc,
        workspace="inference-only, full lock checksums verified", profile="release", features=["layout-detection"], threads=[1, 4], host_budget_mb=768,
        lock=changes["lock"], renamed_lock=changes["renamed_lock"], baseline_lock=manifest["lock"],
        models=manifest["models"], git_sources=sorted({s for s in read("Cargo.lock").splitlines()
                                                       if s.startswith('source = "git+')}))), flush=True)
    command(sys.executable, "-m", "pip", "install", "-q", "onnx==1.23.2", "onnxruntime==1.32.0",
            "pillow==13.0.0", "psutil==7.2.2")
    build = ["cargo", "build", "--release", "--locked", "--features", "layout-detection", "--quiet"]
    if lane == "correctness":
        src = files["lege-inference/examples/inference_check.rs"].replace("lege_inference", "lege_gpu")
        src = src[:src.index('        "cpu" =>')] + src[src.index('        "reference" =>'):]
        Path("lege-gpu/examples/frozen.rs").write_text(src)
        print("Building frozen CPU reference", flush=True)
        project("lege-gpu")
        command(*build, "-p", "lege-gpu", "--example", "frozen")
    if "previous" in changes:
        print("Building previous native CPU snapshot", flush=True)
        shutil.copytree("lege-gpu", "untouched")
        Path("Cargo.lock").write_bytes(original_lock)
        install(changes["previous"])
        project("lege-inference")
        command(*build, "-p", "lege-inference", "--example", "inference_check")
        shutil.copy2("target/release/examples/inference_check", "baseline")
        Path("lege-inference").rename("previous")
        Path("untouched").rename("lege-gpu")
    Path("Cargo.lock").write_bytes(original_lock)
    install(changes)
    project("lege-inference")
    print("Building native CPU candidate", flush=True)
    command(*build, "-p", "lege-inference", "--example", "inference_check",
            "--example", "inference_stress")
    if lane == "correctness":
        command(sys.executable, "-m", "unittest", "discover", "-s", "tools/inference", "-v")
        command("cargo", "test", "--release", "--locked", "-p", "lege-inference", "--features",
                "layout-detection", "--lib", "native_cpu")
    print("Running", lane, flush=True)
    command(sys.executable, "-u", "tools/inference/suite.py", lane, "target/release/examples")
    command(sys.executable, "-u", "tools/inference/bench.py", "target/release/examples/inference_check", "tile")

    def compare(exe, *options):
        command(sys.executable, "-u", "tools/inference/compare.py", exe,
                "target/release/examples/inference_check", *options, "--threads", "4",
                "--models", *COMPARE_MODELS)

    if "previous" in changes:
        compare("./baseline")
    if "tools/inference/tract/Cargo.lock" in files:
        print("Building standalone tract comparator", flush=True)
        command("cargo", "build", "--release", "--quiet", "--locked", "--manifest-path",
                "tools/inference/tract/Cargo.toml", "--target-dir", "target/tract")
        compare("target/tract/release/tract-bench", "--tract")


if __name__ == "__main__":
    if "PAYLOAD" in globals():
        remote(sys.argv[1], PAYLOAD)
    elif sys.argv[1:2] == ["snapshot"]:
        destination = Path(sys.argv[2])
        snapshot = bundle()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("x", encoding="utf8") as out:
            out.write(snapshot)
    else:
        import argparse
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("lane", choices=["correctness", "stress"])
        parser.add_argument("output", nargs="?", type=Path)
        parser.add_argument("baseline", nargs="?", type=Path)
        parser.add_argument("--tract", action="store_true", help="also time the isolated tract build")
        args = parser.parse_args()
        folder = args.output or Path(".agent/scratch/inference-cpu")/f"{args.lane}-{int(time.time())}"
        controller(args.lane, folder, args.baseline, args.tract)
