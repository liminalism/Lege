<div align="center">
  <img src="Screenshot2.png" alt="Lege Interface" width="45%">
  <img src="page_0002-original.png" alt="Lege Processing" width="45%">
</div>

# Lege - 1.6.2
Releases are updated with every new version --> https://github.com/liminalism/lege/releases/

Lege is a document-processing program (CLI + desktop GUI) that converts scanned documents into reader-optimized **PDF** or **DjVu**, focusing on **better readability**, **smaller output size**, and **fast page turns** on e-ink devices. It uses optional layout-aware processing to detect image areas so that they can be excluded from the text binarization process, which makes the original scanned documents readable on e-ink readers with small file size.

There are 2 generally intended usages for the program; outputs of commercial book scanning utilities such as image folders of JPEG or PNG, and outputs of the Internet Archive in either PDF or JP2 zip or image folder, since the Internet Archive is the largest digital repository of scanned digital books and documents. If there is something old you want to read on e-ink, it is probably on Archive.org but it has yellowed aged page scans and the size of the book is 500MB. Lege is for those files. Further information is in the in-program documentation file.

---

## Interfaces

* **CLI**: guided interactive mode (no args) + direct command modes
* **GUI**: liminalUI desktop app using the same processing core; queue-based workflow with progress + cancel

---

## Quick start

### Build (from source)

```bash
git clone https://github.com/liminalism/lege.git
cd lege
cargo build --release
```

The same command builds both binaries when run from `lege-process/`. Output is in the workspace's `target/release/` directory.

Lege's own dependencies are never pinned to a commit in the manifests:

- The PDF engine and the codecs come from the sibling `../exprim` checkout and are built as that checkout stands.
- LiminalKit (the GUI toolkit) comes from the `main` branch of `github.com/liminalism/liminalkit`; no sibling checkout is needed. `Cargo.lock` records the commit it was last built with, and a plain `cargo build` keeps using that commit.

`cargo latest --release` moves the git dependencies in `Cargo.lock` to the newest commit of their branch and then builds. It leaves crates.io versions where the lockfile has them. It needs network access.

The default build embeds PP-OCR, layout detection, and JPEG 2000. It does not need a system Tesseract install. The legacy Tesseract backend is opt-in (`--features tesseract-ocr`) and then needs `tesseract-ocr`, `libtesseract-dev`, and `libleptonica-dev`.

You'll get:

* CLI: `target/release/lege`
* GUI: `target/release/lege-gui` (also available as package `lege-gui-liminalui`)

### Linux release packaging

Lege has first-pass `.deb` and AppImage packaging metadata. The layout,
PaddleOCR, and heavy Sauvola models are embedded in the executables, so no
external model staging directory is needed:

```bash
cargo appimage
```

`cargo appimage` needs `appimagetool` on your `PATH`. It is not in the Debian/
Ubuntu repositories; download the official AppImage from
[AppImageKit releases](https://github.com/AppImage/AppImageKit/releases),
`chmod +x` it, and either place it on your `PATH` as `appimagetool` or point at
it with `APPIMAGETOOL=/path/to/appimagetool cargo appimage`. You can also build
a `.deb` with `cargo deb`.

See `../lege-misc/docs/linux-packaging.md` for the full flow and the real-GPU OCR release
gate.

### Run

```bash
# simplest: optimized PDF output
lege input.pdf

# DjVu output (optionally with OCR)
lege input.pdf --output-format djvu --ocr

# process a page range
lege input.pdf --pages 10-50
```

the CLI also supports an interactive guided mode when run without arguments.

---

## Inputs and outputs

### Inputs

* **PDF files** (with optional page range selection)
* **Image-folder mode** for sequential page images (used for batch/page-image workflows)
* Debug modes for exporting rendered pages / crops (useful for model and pipeline inspection)

### Outputs

* **PDF**: mixed region encoding (compressed bi-level text + preserved image regions as overlays)
* **DjVu**: native Rust encoder with **JB2** (bi-level) + **IW44** (continuous-tone) layering

---

### External Dependencies

The default layout, PP-OCR, and heavy neural binarization models are
embedded. Runtime model files are optional development overrides.

> PP-OCR and layout detection use Lege's built-in CPU or GPU inference engine. No external OCR program is required
> for the default build. On Windows the OCR engine is the system WinRT OCR
> service. Tesseract remains an opt-in legacy backend on Linux and macOS,
> and only that backend needs system language data.

---

# Technical details

## High-level pipeline

Lege is an end-to-end document transformation system with distinct pipelines for PDF and DjVu output.

### Core stages

1. **Render pages** (PDF → images) using Lege's integrated Rust renderer.
2. **Layout inference** (optional): run the layout model and classify detections as text or pictures.
3. **Region processing**

   * Text regions: binarize + encode with bi-level codecs (JBIG2 or CCITT4)
   * Image regions: preserve/encode separately; composite as overlays where applicable
   * Optional heavy neural binarization (Sauvola model on CPU) for degraded pages
   * Optional OCR integration at region or page level
4. **Assemble output**

   * PDF writer actor: ordered page finalize into a single PDF
   * DjVu writer actor: out-of-order page submission + multipage finalize

## PDF pipeline vs DjVu pipeline

### PDF pipeline (`pipeline/pdf_tokio_pipeline.rs`)

Implemented as a multi-stage async pipeline with bounded channels and configurable concurrency:

* render → inference → CPU page processing → ordered writer/finalizer
* supports page ranges and optional two-pass margin normalization

### DjVu pipeline (`pipeline/djvu_pipeline.rs`)

Separate pipeline to match DjVu constraints:

* similar render/inference conceptually
* produces DjVu page payloads submitted to a DjVu writer actor
* supports layered JB2/IW44 output, and optional hidden text

## Choosing an inference device

By default Lege tries hardware adapters in preference order and uses the first GPU that starts. If no eligible GPU starts, native CPU inference keeps layout and picture detection available. Best runs TileNet on the selected device. Fast uses adaptive binarization. A corrupt layout model stops processing.

- Use `lege input.pdf all 1600 --cpu` to skip compute adapter discovery and run Best with TileNet on the CPU. Large pages can take longer.
- Use `--strict-gpu` to require hardware. Combining both flags fails before processing.
- Use `lege --status` or `lege --cpu --status` to see the selected provider. `--no-layout` skips the layout model.

`LEGE_DISABLE_GPU=1` selects CPU and `WGPU_REQUIRE_REAL_GPU=1` requires hardware. `LEGE_FORCE_CPU_BINARIZATION=1` only affects binarization. After a Windows access violation during automatic GPU startup, Lege restarts before opening the document. It tries GPU initialization without optional features, then tries remaining adapters if it can identify the one that crashed.

The [inference crate](../lege-inference/README.md) includes both backends. Hardware uses Vulkan on Windows and Linux and Metal on macOS.

## Layout detection

Lege can run layout detection to segment a page into regions and apply different encoding strategies. When layout detection is disabled, Lege follows a uniform whole-page processing strategy.

## Binarization and image treatment

* **Text-like regions** are typically converted to **1-bit** (bi-level) using adaptive binarization logic in the encoding layer.
* **Image-like regions** can be preserved/encoded separately and overlaid onto the output (so photos/diagrams don't get crushed into 1-bit).
* **Heavy neural binarization** (optional): a small tileable network, distilled from the Sauvola model and DIBCO, for degraded or difficult pages. It runs on hardware or with explicit CPU selection.

## OCR and text layers

OCR is optional:

* **Linux, macOS, and Android**: embedded PP-OCR through `lege-ocr`. This is the default.
* **Windows**: WinRT OCR, also through `lege-ocr`.
* **Linux/macOS, opt-in**: Tesseract (`--features tesseract-ocr`), in-process via the `tesseract` crate.

Strategy:

* prefer bounded region OCR when layout segmentation is workable
* fall back to tiled or full-page OCR as needed
* when OCR is disabled, Lege can optionally reuse/extract text from PDFs that already have a text layer to synthesize a text overlay where possible

## Encoding formats and where they're used

Lege keeps its in-memory encoding and color-processing modules in the process
crate. The JBIG2 and JPEG2000 implementations live in the sibling exprim
checkout under `../../exprim/codecs/{jbig2enc-rust,jp2lam}` and are patched into
the root ecosystem workspace. The DjVu encoder is the `djvu_encoder` library
under `../../exprim/codecs/djvulibrust`, linked into the processor. A diagnostic
`djvu-encoder` binary is still built from that crate with `--features cli`.

### Bi-level / "text compression" codecs

* **JBIG2** (via the `jbig2enc-rust` dependency)
* **CCITT Group 4** (fax-style bi-level compression)

### Continuous-tone codecs

* **JPEG2000** (used for cover/photo regions in common paths)
* **DjVu IW44** (continuous-tone layer inside DjVu)

## Performance and operability features

* **Concurrent pipeline** with bounded channels/backpressure and adaptive per-job concurrency
* **Resident compiled GPU graphs**: model kernels are compiled once at startup and reused across all pages — no per-page GPU recompilation
* **Cancellation + progress tracking** shared by CLI and GUI
* Runtime dependency discovery (models/libs) via executable-adjacent paths, env vars, and platform fallback dirs

---

## Workspace layout

Lege Process is one application family inside the ecosystem workspace rooted at
`../Cargo.toml`:

* `core/` — Rust library/binary roots plus general process services
* `pipeline/` — PDF, DjVu, EPUB/reflow pipeline orchestration
* `encoding/`, `color/`, `colorquant/`, `resize/` — image treatment and codec adapters
* `ocr/`, `reflow/` — process-level OCR/reflow integration
* `models/`, `language_service/` — process runtime/embedded data
* `lege-ipc/` — IPC and shared log types for the CLI and GUI
* `GUI/liminalUI/` — desktop GUI frontend (`lege-gui`), drawn with liminalkit

Shared ecosystem crates are siblings of this folder: `../lege-inference`,
`../lege-ocr`, and `../lege-pdf/write`. Page reading and rendering go through
the `exprim` engine in the sibling `../../exprim` checkout, which also holds
the codecs. Shared assets, packaging, and the in-app HTML docs live in
`../lege-misc`.

---

## License

AGPL-3.0-only. See `LICENSE`. Independently usable codec and third-party
subtrees retain the licenses declared in their own manifests and license files;
third-party notices are documented under `docs/`.

---
