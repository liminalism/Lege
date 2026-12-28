# lege-inference

Lege prepares the shipped ONNX graphs and executes them with native Rust CPU operators or wgpu compute shaders. ONNX Runtime is used only for independent tests. The package is `lege-inference` and the Rust import is `lege_inference`. A temporary `lege-gpu` re-export keeps external path dependencies working.

Pass an `InferenceJob` to `OnnxSession::compile_for`. `Policy::Auto` caches both successful and failed hardware discovery. `Policy::Cpu` bypasses it. `Policy::Gpu` fails if hardware is unavailable. Inspect `selection()` for the requested policy, provider and fallback reason. Siblings share the plan. A lost device terminates the affected inference. Create a fresh job to probe again.

The CLI and GUI worker set one process job before processing. The CPU pool defaults to at most six threads. `LEGE_CPU_THREADS` changes the pool size. `LEGE_CPU_BUDGET_MB` limits the sum of estimated live tensor sizes for simultaneous inferences in a job (default 2048 MiB). Total process memory can be higher. By default one invocation runs at a time. Set `LEGE_CPU_SESSIONS=2` to allow two when both fit and at least two threads are available. They share the same thread pool. The best setting depends on the workload and available memory. `LEGE_CPU_REFERENCE=1` selects the original operators. `LEGE_INFERENCE_PROFILE=1` logs per-operation microseconds and shapes.

| Module | Role |
|---|---|
| `vision` | Model execution for layout, TileNet, Sauvola, dewarp and PP-OCR |
| `binarization` | Sauvola binarization |
| `resize` | Letterbox and direct resize |
| `compute` / `wgpu_setup` | Device and pipeline setup |
| `presentation` | Optional winit presentation (`presentation` feature) |
| `android` | Android backend policy (`android` feature, Android targets only) |

Hardware uses Vulkan on Windows, Linux and Android and Metal on macOS. `LEGE_GEMM_COOP=0` disables cooperative matrix kernels on supported GPUs.

```sh
cargo inference
cargo inference-check
cargo test --locked -p lege-inference --lib native_cpu
```

The `layout_compare` example requires `--features layout-detection`. From the workspace root with an authenticated Colab CLI, use fresh output directories for each run.

```sh
python tools/inference/colab.py correctness
python tools/inference/colab.py stress
```

The controller sends inference source changes and test code to ephemeral high-memory CPU sessions. It retrieves manifests, metrics, timings, logs, replay scripts and checksums under `.agent/scratch/inference-cpu`. Each session fetches the public baseline in `tools/inference/cases.json` and checks its lock. The build uses an inference-only workspace because the desktop build needs a sibling LiminalKit checkout. The stress run exercises 584 synthetic model calls in eight chunks.

For local document checks run `python tools/inference/exports.py <original-exe> <gold-dir> before` and then `python tools/inference/exports.py <candidate-exe> <result-dir> after <gold-dir>`. These checks need working hardware, Python with PyMuPDF, Pillow, NumPy, ONNX and ONNX Runtime, and DjVuLibre tools. They inspect the page plan before reopening PDF, DjVu and EPUB output.


## CPU benchmarks

Build release binaries from the repository root. The tract runner has its own workspace and lockfile. The Python harness needs the packages above plus psutil. On Windows add `.exe` to binary names.

```sh
cargo build --release --locked -p lege-inference --features layout-detection --example inference_check
cargo build --release --locked --manifest-path tools/inference/tract/Cargo.toml
python tools/inference/compare.py tools/inference/tract/target/release/tract-bench target/release/examples/inference_check --tract --threads 1 4 --models tile layout det pp
```

The tract run binds shapes on temporary copies of the widened models and gives both processes the same graph and tensor. The runner reports setup and first inference separately, then alternates the processes for two warmups and ten timed calls per model. A failed output comparison against ONNX Runtime invalidates the timing. To compare two native builds on the shipped models, omit `--tract` and pass the earlier `inference_check` executable first. Native pairs also require identical output bytes. A speedup above one means the candidate was faster.

To repeat that native comparison on Colab, save a snapshot before editing. Both builds must support the timing protocol and use the same fixtures and dependency lock.

```sh
python tools/inference/colab.py snapshot .agent/scratch/inference-cpu/before.json
# After editing
python tools/inference/colab.py correctness .agent/scratch/inference-cpu/batch .agent/scratch/inference-cpu/before.json --tract
```

Use `--tract` on either Colab test lane to build the standalone runner on that VM. The controller writes the comparison against the saved native build to `paired.json` and the independent tract comparison to `tract.json`. Omit the snapshot argument to run the tract comparison alone after the lane checks. Each comparison uses four threads on TileNet, RF-DETR, OCR detection and DocLayout. Compare only runs using the same model representation. The native pair uses shipped graphs and the tract pair uses temporary widened graphs.

For a complete PDF job, use the two-page fixture from `exports.py`. Both CLI releases must support `--cpu`. Use a new output directory on each run.

```sh
python tools/inference/throughput.py <gold-dir>/fixture.pdf <previous-cli> <candidate-cli> <result-dir> --threads 4 --pages 8 --rounds 2
```

This reports pages per minute including startup and writing, using layout and Best binarization with OCR off. Use `--mode fast` for a separate Fast run. The harness alternates one and two permitted invocations with the same thread and memory budgets. For a two-session comparison against a previous build that already supports concurrent CPU inference, add `--baseline-sessions 2`. It checks page plans, then reopens each PDF to compare order, image and mask bytes, rendered colour and text against the previous build.
