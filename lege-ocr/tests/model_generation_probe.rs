//! Opt-in probe: can the wgpu runtime run a PP-OCR model generation? (compiles, class count matches
//! the dictionary, reads a real page). Skips without `LEGE_OCR_PROBE_MODELS`; needs a GPU.
//!
//! ```sh
//! LEGE_OCR_PROBE_MODELS=.agent/scratch/ocr-v6-probe/tiny \
//! LEGE_OCR_PROBE_PAGE=lege-process/page_0002-original.png \
//!   cargo test -p lege-ocr --features paddle-ocr --test model_generation_probe -- --nocapture
//! ```
//! The directory holds `ppocr-det.onnx`, `ppocr-rec.onnx` and `ppocr-dict.txt`.
#![cfg(feature = "paddle-ocr")]

use std::path::PathBuf;

use lege_ocr::engine::OcrEngine;
use lege_ocr::engine_paddle::PaddleOcrEngine;

struct ProbeModels {
    detector: Vec<u8>,
    recognizer: Vec<u8>,
    dictionary: String,
}

fn load_probe_models() -> Option<ProbeModels> {
    let Some(directory) = std::env::var_os("LEGE_OCR_PROBE_MODELS") else {
        eprintln!(
            "skipping model-generation probe; set LEGE_OCR_PROBE_MODELS to a model directory"
        );
        return None;
    };
    let directory = PathBuf::from(directory);
    let read = |name: &str| {
        std::fs::read(directory.join(name))
            .unwrap_or_else(|error| panic!("read {}/{name}: {error}", directory.display()))
    };
    let dictionary = String::from_utf8(read("ppocr-dict.txt")).expect("dictionary is not UTF-8");
    Some(ProbeModels {
        detector: read("ppocr-det.onnx"),
        recognizer: read("ppocr-rec.onnx"),
        dictionary,
    })
}

// PP-OCR classes are blank + dictionary lines + space: N + 2 classes pair with an N-line dictionary.
#[test]
fn probe_models_compile_and_match_their_dictionary() {
    let Some(models) = load_probe_models() else {
        return;
    };
    let dictionary_lines = models.dictionary.lines().count();
    let engine = PaddleOcrEngine::new(&models.detector, &models.recognizer, &models.dictionary)
        .expect("probe models must build on the wgpu runtime");
    eprintln!(
        "probe: {dictionary_lines} dictionary lines, {} recognizer classes",
        engine.recognizer_classes()
    );
    assert_eq!(
        engine.recognizer_classes(),
        dictionary_lines + 2,
        "recognizer class count does not match the dictionary"
    );
}

// Compiling is not enough: an unsupported op can lower to a shader that returns nothing.
#[test]
fn probe_models_read_a_page() {
    let Some(models) = load_probe_models() else {
        return;
    };
    let Some(page) = std::env::var_os("LEGE_OCR_PROBE_PAGE") else {
        eprintln!("skipping page read; set LEGE_OCR_PROBE_PAGE to a page image");
        return;
    };
    let engine = PaddleOcrEngine::new(&models.detector, &models.recognizer, &models.dictionary)
        .expect("probe models must build on the wgpu runtime");
    let gray = image::open(PathBuf::from(&page))
        .expect("open probe page")
        .to_luma8();

    let started = std::time::Instant::now();
    let lines = engine.ocr_page(&gray, "eng").expect("ocr_page");
    let elapsed = started.elapsed();

    eprintln!(
        "probe: {} lines from {}x{} in {elapsed:.2?}",
        lines.len(),
        gray.width(),
        gray.height()
    );
    for line in lines.iter().take(10) {
        eprintln!("  {:?}", line.text);
    }

    // `score_ocr_accuracy.py` reads the full transcript.
    if let Some(destination) = std::env::var_os("LEGE_OCR_PROBE_OUT") {
        let transcript = lines
            .iter()
            .map(|line| line.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(PathBuf::from(&destination), transcript).expect("write probe transcript");
        eprintln!("probe: transcript written to {:?}", destination);
    }

    assert!(
        !lines.is_empty(),
        "probe page produced no text lines at all"
    );
}
