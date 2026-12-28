# Lege

Lege prepares scanned books and documents for e-ink readers. It takes PDFs, sequential image folders, and Internet Archive JP2 collections — the usual output of a book scanner, or an Archive.org download whose pages have yellowed and whose file is hundreds of megabytes — and writes a PDF or DjVu that turns pages quickly and stays small. Layout detection can keep photographs and diagrams out of the text binarizer, so the text becomes a compact bi-level layer while pictures stay continuous-tone.

The same processing core ships as the `lege` command-line tool and the `lege-gui` desktop app. A page is rendered, optionally segmented, then encoded by region: JBIG2 or CCITT Group 4 for text, JPEG 2000 or JPEG for images, or a layered DjVu of JB2 plus IW44. OCR is optional. The default build embeds PP-OCR and runs it through Lege's built-in CPU or GPU inference engine. Windows uses the system OCR service. Tesseract is an opt-in legacy backend on Linux and macOS. Version 1.5.1 is the current processor release. The full guide, with the interface screenshots, build steps, and pipeline stages, is [lege-process/README.md](lege-process/README.md).

## Projects

### lege-process

The e-ink processor: library, `lege` CLI, and the liminalUI desktop GUI (`lege-gui`). This is the application the two paragraphs above describe. [lege-process/README.md](lege-process/README.md).

### lege-pdf

What is left of the PDF stack in this repository: `write` (`lege-pdf-write`) is the typed append-only emitter the processor and the sibling Liminaldoc tools share, and `pdf-integrity` is a separate forensic-triage workspace. Reading, rendering, printing and the agent CLI moved to exprim (below). [lege-pdf/README.md](lege-pdf/README.md).

### lege-inference

Native CPU and wgpu execution for layout, neural binarization, page flattening and PP-OCR. Use `lege --cpu --status` to check the CPU route without probing adapters. [lege-inference/README.md](lege-inference/README.md).

### lege-ocr

The OCR library behind the processor (`lege_ocr`): line segmentation, hOCR assembly, embedded PP-OCR, Windows OCR, and an opt-in Tesseract backend. The batch product whose binary is also named `lege-ocr` lives in `lege-document-ocr`. [lege-ocr/README.md](lege-ocr/README.md).

### exprim and the codecs

The PDF engine (`exprim`: reading, text, rendering, printing, and the `exprim` agent CLI) and the JBIG2 (`jbig2enc-rust`), JPEG 2000 (`jp2lam`), and DjVu (`djvulibrust`) codecs live in the [exprim](https://github.com/liminalism/exprim) repository. The root workspace takes them as git dependencies on its `main` branch, pinned in `Cargo.lock` (refresh with `cargo latest`), so a fresh clone builds without a sibling checkout; the processor links the DjVu library directly.

### lege-document-ocr

Business-grade batch OCR. The `lege-ocr` CLI classifies pages, keeps trustworthy native text, OCRs the rest, and writes text, Markdown, and other exports with resume support. It is a separate product from the e-ink converter. [lege-document-ocr/README.md](lege-document-ocr/README.md).

### lege-android

JNI library and Gradle host for arm64 Android 9 and later, aimed at e-ink devices. It runs the same pipeline in-process, including DjVu, and shows native progress. [lege-android/README.md](lege-android/README.md).

### lege-misc

Icons, the HTML pages the desktop app opens from About, Linux and macOS packaging notes, the `xtask` AppImage helper, the C ABI over the renderer, and the Python JBIG2 binding. [lege-misc/README.md](lege-misc/README.md).

The native reader and writer build from the sibling checkouts `../lview` and `../ldoc`. They use these PDF crates through path dependencies.

## Build

From this directory:

```sh
cargo build          # lege CLI + lege-gui, with the commits Cargo.lock records
cargo latest         # the same, after moving the git dependencies to their newest commit
cargo cli            # CLI only
cargo gui            # CLI + liminalUI GUI
cargo document-ocr   # batch OCR CLI
cargo gpu
cargo ocr
cargo pdf-write
cargo lege-pdf       # agent CLI
cargo jbig2
cargo jp2
cargo djvu
```

`cargo viewer` and `cargo liminaldoc` build the sibling Liminaldoc workspace. Profiles and shared dependency versions belong in the root `Cargo.toml`.

Working notes that used to sit beside crate sources — renderer sweep history, implementation plans, benchmarks — are indexed in [dev-notes/README.md](dev-notes/README.md).

## License

The workspace and application packages are AGPL-3.0-only. See `LICENSE` and `NOTICE`. `lege-pdf/pdf-integrity` (Apache-2.0) and the exprim codecs keep the licenses in their own manifests.
