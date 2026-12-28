//! Synthetic pages only. Run from the workspace root via tools/inference/suite.py.
use anyhow::{Result, ensure};
use image::{GrayImage, Luma, RgbImage};
use lege_inference::vision::{
    CpuError, Detector, DewarpNet, InferenceJob, LayoutConfig, LayoutDetector, OnnxSession, Policy,
    PpOcrGeneration, Provider, RecRecognizer, SauvolaProcessor, Tensor, hardware_gpu_available,
};
use std::{fs, time::Instant};

fn main() -> Result<()> {
    let job = InferenceJob::process()?;
    ensure!(job.policy() == Policy::Cpu && job.selection()?.provider == Provider::NativeCpu);
    ensure!(!hardware_gpu_available());
    ensure!(lege_inference::resize::wgpu::WgpuResizer::new().is_err());
    ensure!(lege_inference::binarization::wgpu::WgpuBinarizer::new().is_err());
    ensure!(job.probe_count() == 0);
    let model = "lege-process/models/binarizer-tilenet.onnx";
    let plan = OnnxSession::from_path_with_input_dims(model, Some(&[1, 128, 128, 1]))?;
    if std::env::args().nth(1).as_deref() == Some("budget") {
        let error = plan
            .compile_for(job)
            .err()
            .ok_or_else(|| anyhow::anyhow!("budget ignored"))?;
        ensure!(matches!(
            error.downcast_ref::<CpuError>(),
            Some(CpuError::Budget { .. })
        ));
        println!("budget rejected");
        return Ok(());
    }
    let cancelled = InferenceJob::new(Policy::Cpu)?;
    let session = plan.compile_for(&cancelled)?;
    cancelled.cancel();
    let input = Tensor::new(vec![1, 128, 128, 1], vec![0.; 128 * 128])?;
    let err = session.run(&input).unwrap_err();
    ensure!(matches!(
        err.downcast_ref::<CpuError>(),
        Some(CpuError::Cancelled)
    ));
    let session = plan.compile_for(job)?;
    ensure!(session.run(&Tensor::new(vec![1], vec![0.])?).is_err());
    ensure!(LayoutDetector::from_model_bytes(b"corrupt", LayoutConfig::default()).is_err());
    ensure!(LayoutDetector::new(LayoutConfig::new("missing-layout.onnx")).is_err());
    let layout = LayoutDetector::new(LayoutConfig {
        confidence_threshold: 0.35,
        ..LayoutConfig::new("lege-process/models/layout-rfdetr-s.onnx")
    })?;
    ensure!(layout.provider_name() == "native CPU");
    let illustrated = image::open(std::env::args_os().nth(1).expect("page fixture"))?.to_rgb8();
    let regions = layout.detect_rgb(&illustrated)?;
    for class in ["image", "figure_title"] {
        ensure!(
            regions.iter().any(|d| d.class_name == class),
            "missing {class}: {regions:?}"
        );
    }
    let blank = RgbImage::from_pixel(640, 640, image::Rgb([255; 3]));
    ensure!(
        layout.build_sibling()?.detect_rgb(&blank)?.is_empty(),
        "non-empty blank page"
    );
    let dewarp = DewarpNet::from_model_paths(
        "lege-process/models/lege-dewarp-576x384.fp16.onnx".as_ref(),
        "lege-process/models/lege-dewarp-384x576.fp16.onnx".as_ref(),
    )?;
    for landscape in [false, true] {
        let (h, w) = DewarpNet::input_size(landscape);
        let output = dewarp.run(landscape, vec![1.; 3 * h * w])?;
        ensure!((output.rows, output.cols) == (h / 8, w / 8));
    }
    let rec = RecRecognizer::from_paths(
        "lege-ocr/assets/ppocr-rec.onnx",
        "lege-ocr/assets/ppocr-dict.txt",
    )?;
    let lines: Vec<_> = [0, 159, 319, 320, 321, 479, 481, 641, 963]
        .into_iter()
        .map(|w| GrayImage::from_pixel(w, 48, Luma([255])))
        .collect();
    let results = rec.recognize_words_gray_batch(&lines)?;
    ensure!(results.len() == lines.len() && results[0].text.is_empty());
    let det = Detector::from_bytes_for_generation(
        &fs::read("lege-ocr/assets/ppocr-det.onnx")?,
        PpOcrGeneration::V6,
    )?;
    let tile = SauvolaProcessor::from_model_path(model)?;
    let mut expected = std::collections::HashMap::new();
    let start = Instant::now();
    for page in 0..584 {
        let kind = page % 73;
        let value = match kind {
            0 => det.detect(&illustrated)?.len(),
            1..=5 => rec.recognize_words_gray(&lines[kind])?.text.len(),
            _ => {
                let (w, h) = [(33, 41), (48, 48), (63, 39), (31, 64)][kind % 4];
                let img = RgbImage::from_fn(w, h, |x, y| {
                    let shade = if (x * 7 + y * 3 + kind as u32) % 17 < 3 {
                        102
                    } else {
                        245
                    };
                    image::Rgb([shade; 3])
                });
                let mask = tile.binarize_rgb_padded_with_cutoff(
                    &img,
                    8,
                    [0.05, 0.10, 0.18, 0.5][kind % 4],
                )?;
                ensure!(mask.dimensions() == img.dimensions());
                mask.as_raw()
                    .iter()
                    .fold(0usize, |a, &v| a.wrapping_mul(31).wrapping_add(v as usize))
            }
        };
        if let Some(previous) = expected.insert(kind, value) {
            ensure!(previous == value, "inconsistent page {page}");
        }
        ensure!(job.probe_count() == 0);
        if kind == 72 {
            let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
            let rss = status
                .lines()
                .find(|s| s.starts_with("VmRSS:"))
                .and_then(|s| s.split_whitespace().nth(1))
                .unwrap_or("0");
            println!(
                "chunk {} {} {} {}",
                page + 1,
                rss,
                start.elapsed().as_millis(),
                job.probe_count()
            );
        }
    }
    Ok(())
}
