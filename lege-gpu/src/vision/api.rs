use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use image::{GrayImage, Luma, RgbImage};

use crate::vision::decode::db::PpOcrGeneration;
#[cfg(feature = "layout-detection")]
use crate::vision::decode::picodet;
use crate::vision::onnx::{ModelReport, PreparedGraph, load_model, load_model_from_bytes};
use crate::vision::onnx_pb::ModelProto;
use crate::vision::preprocess;
use crate::vision::reference::Tensor;
use crate::vision::runtime::compiled::{CompiledGraph, CompiledShared};
#[cfg(feature = "layout-detection")]
use crate::vision::runtime::device::GpuContext;

#[cfg(feature = "layout-detection")]
const DEFAULT_CONFIDENCE_THRESHOLD: f32 = 0.20;
#[cfg(feature = "layout-detection")]
const DEFAULT_IOU_THRESHOLD: f32 = 0.50;
#[cfg(feature = "layout-detection")]
const DEFAULT_MAX_DETECTIONS: usize = 300;

#[cfg(feature = "layout-detection")]
#[derive(Debug, Clone)]
pub struct LayoutConfig {
    pub model_path: PathBuf,
    pub confidence_threshold: f32,
    pub iou_threshold: f32,
    pub max_detections: usize,
}

#[cfg(feature = "layout-detection")]
impl LayoutConfig {
    pub fn new(model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_path: model_path.into(),
            ..Self::default()
        }
    }
}

#[cfg(feature = "layout-detection")]
impl Default for LayoutConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            confidence_threshold: DEFAULT_CONFIDENCE_THRESHOLD,
            iou_threshold: DEFAULT_IOU_THRESHOLD,
            max_detections: DEFAULT_MAX_DETECTIONS,
        }
    }
}

#[cfg(feature = "layout-detection")]
#[derive(Debug, Clone)]
pub struct LayoutDetection {
    pub class_id: i32,
    pub class_name: &'static str,
    pub confidence: f32,
    pub bbox: [f32; 4],
}

#[cfg(feature = "layout-detection")]
const PICODET_INPUT: u32 = 640;

#[cfg(feature = "layout-detection")]
pub struct LayoutDetector {
    graph: Arc<PreparedGraph>,
    compiled: CompiledGraph,
    config: LayoutConfig,
}

#[cfg(feature = "layout-detection")]
impl LayoutDetector {
    pub fn new(config: LayoutConfig) -> Result<Self> {
        if config.model_path.as_os_str().is_empty() {
            bail!("layout model path is empty");
        }
        let model_path = config.model_path.clone();
        Self::load_and_build(
            move || {
                load_model(&model_path).with_context(|| {
                    format!("failed to load layout model {}", model_path.display())
                })
            },
            config,
        )
    }

    pub fn from_model_bytes(bytes: &[u8], config: LayoutConfig) -> Result<Self> {
        Self::load_and_build(
            || load_model_from_bytes(bytes).context("failed to load embedded layout model"),
            config,
        )
    }

    fn load_and_build(
        load_model: impl FnOnce() -> Result<ModelProto> + Send,
        config: LayoutConfig,
    ) -> Result<Self> {
        let (graph, gpu_context) = rayon::join(
            || Self::prepare_model(load_model()?),
            || {
                pollster::block_on(GpuContext::shared())
                    .context("failed to compile layout graph for WGPU")
            },
        );
        Self::from_graph(graph?, gpu_context, config)
    }

    fn prepare_model(model: ModelProto) -> Result<PreparedGraph> {
        let report = ModelReport::from_model(&model).context("failed to inspect layout model")?;
        if !report.rejection_reasons.is_empty() {
            bail!(
                "layout model is not compatible with lege-vision: {}",
                report.rejection_reasons.join("; ")
            );
        }

        let graph = PreparedGraph::from_model(&model).context("failed to prepare layout graph")?;
        if graph.inputs.first().map(String::as_str) != Some("pp_image") {
            bail!(
                "layout model must use PP-DocLayout input `pp_image`, got {:?}",
                graph.inputs
            );
        }
        Ok(graph)
    }

    fn from_graph(
        graph: PreparedGraph,
        gpu_context: Result<GpuContext>,
        config: LayoutConfig,
    ) -> Result<Self> {
        let compiled = CompiledGraph::build_layout_with_context(&graph, gpu_context?)
            .context("failed to compile layout graph for WGPU")?;

        Ok(Self {
            graph: Arc::new(graph),
            compiled,
            config,
        })
    }

    pub fn from_model_path(model_path: impl Into<PathBuf>) -> Result<Self> {
        Self::new(LayoutConfig::new(model_path))
    }

    pub fn build_sibling(&self) -> Result<Self> {
        let compiled = self
            .compiled
            .build_sibling(&self.graph)
            .context("failed to build sibling layout session")?;
        Ok(Self {
            graph: Arc::clone(&self.graph),
            compiled,
            config: self.config.clone(),
        })
    }

    pub fn detect_rgb(&self, image: &RgbImage) -> Result<Vec<LayoutDetection>> {
        let preprocessed = preprocess::stretch_imagenet_rgb(image, PICODET_INPUT)
            .context("failed to preprocess layout input")?;

        if std::env::var_os("LEGE_INFERENCE_PROFILE").is_some() {
            static PROFILE_ONCE: std::sync::Once = std::sync::Once::new();
            PROFILE_ONCE.call_once(|| {
                match pollster::block_on(self.compiled.profile_report(&preprocessed.tensor)) {
                    Ok(report) => eprintln!("{report}"),
                    Err(e) => eprintln!("LEGE_INFERENCE_PROFILE failed: {e:#}"),
                }
            });
        }

        let outputs = pollster::block_on(self.compiled.run(&preprocessed.tensor))
            .context("layout inference failed")?;

        // Prepared PP-DocLayout heads: outputs[0] = boxes [1,N,4], outputs[1] = scores [1,C,N].
        let fetch = |idx: usize| -> Result<&Tensor> {
            let name = self
                .graph
                .outputs
                .get(idx)
                .with_context(|| format!("PicoDet output {idx} missing from graph"))?;
            outputs
                .get(name)
                .with_context(|| format!("PicoDet output `{name}` missing from WGPU result"))
        };
        let boxes = fetch(0)?;
        let scores = fetch(1)?;
        let detections = picodet::decode(
            boxes,
            scores,
            &preprocessed.meta,
            self.config.confidence_threshold,
            self.config.iou_threshold,
            self.config.max_detections,
        )
        .context("failed to decode PicoDet layout heads")?;
        Ok(detections
            .into_iter()
            .map(|det| LayoutDetection {
                class_id: det.class_id as i32,
                class_name: picodet::class_name(det.class_id),
                confidence: det.score,
                bbox: [det.x1, det.y1, det.x2, det.y2],
            })
            .collect())
    }

    pub fn detect_path(&self, image_path: impl AsRef<Path>) -> Result<Vec<LayoutDetection>> {
        let image_path = image_path.as_ref();
        let image = image::open(image_path)
            .with_context(|| format!("failed to load layout input {}", image_path.display()))?
            .to_rgb8();
        self.detect_rgb(&image)
    }

    pub fn provider_name(&self) -> &'static str {
        "WGPU"
    }

    pub fn model_path(&self) -> &Path {
        &self.config.model_path
    }
}

#[cfg(feature = "layout-detection")]
pub fn is_layout_software_adapter_error(error: &(dyn std::error::Error + 'static)) -> bool {
    let marker = CompiledGraph::layout_software_adapter_error();
    let mut current = Some(error);
    while let Some(error) = current {
        if error.to_string().contains(marker) {
            return true;
        }
        current = error.source();
    }
    false
}

#[cfg(feature = "layout-detection")]
pub fn is_layout_gpu_device_error(error: &(dyn std::error::Error + 'static)) -> bool {
    use crate::vision::runtime::device::GpuContext;
    let marker = GpuContext::gpu_device_unavailable_marker();
    let msg = format!("{error:#}");
    msg.contains(marker)
}

#[derive(Debug, Clone)]
pub struct SauvolaConfig {
    pub model_path: PathBuf,
}

impl SauvolaConfig {
    pub fn new(model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_path: model_path.into(),
        }
    }
}

struct SauvolaGraph {
    width: u32,
    height: u32,
    graph: PreparedGraph,
    compiled: CompiledGraph,
    resident_bytes: u64,
}

// Each tile graph holds ~1.4 KiB/px of activations; more cached shapes exhaust 8 GB GPUs, rebuilding takes ms.
const SAUVOLA_CACHE_CAP: usize = 4;
const DEFAULT_SAUVOLA_CACHE_MAX_BYTES: u64 = 2048 * 1024 * 1024;

fn sauvola_cache_budget_bytes() -> u64 {
    std::env::var("LEGE_SAUVOLA_CACHE_MB")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .map(|mb| mb.saturating_mul(1024 * 1024))
        .unwrap_or(DEFAULT_SAUVOLA_CACHE_MAX_BYTES)
}

#[derive(Default)]
struct SauvolaCache {
    shared: Option<CompiledShared>,
    entries: Vec<SauvolaGraph>,
    total_bytes: u64,
}

impl SauvolaCache {
    fn lock_or_recover(mutex: &Mutex<Self>) -> std::sync::MutexGuard<'_, Self> {
        mutex.lock().unwrap_or_else(|poisoned| {
            let mut guard = poisoned.into_inner();
            guard.entries.clear();
            guard.total_bytes = 0;
            mutex.clear_poison();
            guard
        })
    }

    fn poll_shared_device(&self) {
        if let Some(shared) = &self.shared {
            let _ = shared.ctx.device.poll(crate::vision::wgpu::PollType::Poll);
        }
    }

    fn clear_entries(&mut self) {
        if !self.entries.is_empty() {
            self.entries.clear();
            self.total_bytes = 0;
            self.poll_shared_device();
        }
    }

    fn evict_for(&mut self, needed_bytes: u64, budget_bytes: u64) {
        let mut evicted = false;
        while !self.entries.is_empty()
            && (self.entries.len() >= SAUVOLA_CACHE_CAP
                || self.total_bytes.saturating_add(needed_bytes) > budget_bytes)
        {
            if let Some(removed) = self.entries.pop() {
                self.total_bytes = self.total_bytes.saturating_sub(removed.resident_bytes);
                evicted = true;
            }
        }
        if evicted {
            self.poll_shared_device();
        }
    }
}

pub struct SauvolaProcessor {
    model: ModelProto,
    config: SauvolaConfig,
    cache: Mutex<SauvolaCache>,
}

impl SauvolaProcessor {
    pub fn new(config: SauvolaConfig) -> Result<Self> {
        if config.model_path.as_os_str().is_empty() {
            bail!("sauvola model path is empty");
        }

        let model = load_model(&config.model_path).with_context(|| {
            format!(
                "failed to load sauvola model {}",
                config.model_path.display()
            )
        })?;
        Self::from_model(model, config)
    }

    pub fn from_model_bytes(bytes: &[u8]) -> Result<Self> {
        let model =
            load_model_from_bytes(bytes).context("failed to load embedded sauvola model")?;
        Self::from_model(model, SauvolaConfig::new(PathBuf::new()))
    }

    fn from_model(model: ModelProto, config: SauvolaConfig) -> Result<Self> {
        let report = ModelReport::from_model(&model).context("failed to inspect sauvola model")?;
        if !report.rejection_reasons.is_empty() {
            bail!(
                "sauvola model is not compatible with lege-vision: {}",
                report.rejection_reasons.join("; ")
            );
        }

        Ok(Self {
            model,
            config,
            cache: Mutex::new(SauvolaCache::default()),
        })
    }

    pub fn from_model_path(model_path: impl Into<PathBuf>) -> Result<Self> {
        Self::new(SauvolaConfig::new(model_path))
    }

    pub fn model_path(&self) -> &Path {
        &self.config.model_path
    }

    fn prepare_graph(&self, width: u32, height: u32) -> Result<PreparedGraph> {
        let dims = [1, height as i64, width as i64, 1];
        let graph = PreparedGraph::from_model_with_input_dims(&self.model, Some(&dims))
            .with_context(|| format!("failed to prepare sauvola graph for {width}x{height}"))?;
        if graph.inputs.first().map(String::as_str) != Some("img01_inp") {
            bail!(
                "sauvola model must use input `img01_inp`, got {:?}",
                graph.inputs
            );
        }
        Ok(graph)
    }

    fn compile_prepared(
        width: u32,
        height: u32,
        graph: &PreparedGraph,
        shared: Option<&CompiledShared>,
    ) -> Result<CompiledGraph> {
        match shared {
            Some(shared) => CompiledGraph::build_with_shared(graph, shared),
            None => pollster::block_on(CompiledGraph::build(graph)),
        }
        .with_context(|| format!("failed to compile sauvola graph for {width}x{height}"))
    }

    pub fn clear_cache(&self) {
        let mut cache = SauvolaCache::lock_or_recover(&self.cache);
        cache.entries.clear();
        cache.total_bytes = 0;
        if let Some(shared) = cache.shared.take() {
            let _ = shared.ctx.device.poll(crate::vision::wgpu::PollType::Poll);
        }
    }

    pub fn binarize_rgb(&self, image: &RgbImage) -> Result<GrayImage> {
        self.binarize_rgb_with_cutoff(image, 0.5)
    }

    pub fn binarize_rgb_with_cutoff(&self, image: &RgbImage, cutoff: f32) -> Result<GrayImage> {
        anyhow::ensure!(cutoff.is_finite(), "nonfinite binarization cutoff");
        let (width, height) = image.dimensions();
        if width == 0 || height == 0 {
            bail!("sauvola input image must be non-empty");
        }
        let mut cache = SauvolaCache::lock_or_recover(&self.cache);
        match cache
            .entries
            .iter()
            .position(|e| e.width == width && e.height == height)
        {
            Some(0) => {}
            Some(index) => {
                let entry = cache.entries.remove(index);
                cache.entries.insert(0, entry);
            }
            None => {
                let graph = self.prepare_graph(width, height)?;
                let estimated_bytes =
                    CompiledGraph::estimate_resident_bytes(&graph).with_context(|| {
                        format!("failed to plan sauvola memory for {width}x{height}")
                    })?;
                cache.evict_for(estimated_bytes, sauvola_cache_budget_bytes());
                let compiled =
                    match Self::compile_prepared(width, height, &graph, cache.shared.as_ref()) {
                        Ok(compiled) => compiled,
                        Err(err) if !cache.entries.is_empty() => {
                            cache.clear_entries();
                            Self::compile_prepared(width, height, &graph, cache.shared.as_ref())
                                .map_err(|_| err)?
                        }
                        Err(err) => return Err(err),
                    };
                if cache.shared.is_none() {
                    cache.shared = Some(compiled.shared_resources());
                }
                let resident_bytes = compiled.resident_bytes();
                cache.total_bytes = cache.total_bytes.saturating_add(resident_bytes);
                cache.entries.insert(
                    0,
                    SauvolaGraph {
                        width,
                        height,
                        graph,
                        compiled,
                        resident_bytes,
                    },
                );
            }
        }
        let input = rgb_to_nhwc_gray_native(image);
        let run_result = {
            let entry = &cache.entries[0];
            pollster::block_on(entry.compiled.run(&input))
                .context("sauvola inference failed")
                .and_then(|outputs| {
                    let output = graph_output(&entry.graph, &outputs, 0)
                        .context("sauvola output missing from WGPU result")?;
                    nhwc_gray_tensor_to_image(output, cutoff)
                })
        };
        if run_result.is_err() {
            cache.clear_entries();
        }
        run_result
    }

    // Fully convolutional models only: padding shifts models with global statistics.
    pub fn binarize_rgb_padded(&self, image: &RgbImage, multiple: u32) -> Result<GrayImage> {
        self.binarize_rgb_padded_with_cutoff(image, multiple, 0.5)
    }

    pub fn binarize_rgb_padded_with_cutoff(
        &self,
        image: &RgbImage,
        multiple: u32,
        cutoff: f32,
    ) -> Result<GrayImage> {
        let (width, height) = image.dimensions();
        if width == 0 || height == 0 {
            bail!("sauvola input image must be non-empty");
        }
        let multiple = multiple.max(1);
        let pw = width.div_ceil(multiple) * multiple;
        let ph = height.div_ceil(multiple) * multiple;
        if pw == width && ph == height {
            return self.binarize_rgb_with_cutoff(image, cutoff);
        }
        let padded = RgbImage::from_fn(pw, ph, |x, y| {
            *image.get_pixel(x.min(width - 1), y.min(height - 1))
        });
        let mask = self.binarize_rgb_with_cutoff(&padded, cutoff)?;
        Ok(image::imageops::crop_imm(&mask, 0, 0, width, height).to_image())
    }
}

// Whole page, never tiled: the global instance norm makes per-tile statistics inconsistent.
pub struct SauvolaCpuProcessor {
    model: ModelProto,
    config: SauvolaConfig,
    cache: Mutex<Option<(u32, u32, Arc<PreparedGraph>)>>,
}

impl SauvolaCpuProcessor {
    pub fn new(config: SauvolaConfig) -> Result<Self> {
        if config.model_path.as_os_str().is_empty() {
            bail!("sauvola model path is empty");
        }
        let model = load_model(&config.model_path).with_context(|| {
            format!(
                "failed to load sauvola model {}",
                config.model_path.display()
            )
        })?;
        Self::from_model(model, config)
    }

    pub fn from_model_bytes(bytes: &[u8]) -> Result<Self> {
        let model =
            load_model_from_bytes(bytes).context("failed to load embedded sauvola model")?;
        Self::from_model(model, SauvolaConfig::new(PathBuf::new()))
    }

    fn from_model(model: ModelProto, config: SauvolaConfig) -> Result<Self> {
        let report = ModelReport::from_model(&model).context("failed to inspect sauvola model")?;
        if !report.rejection_reasons.is_empty() {
            bail!(
                "sauvola model is not compatible with lege-vision: {}",
                report.rejection_reasons.join("; ")
            );
        }
        Ok(Self {
            model,
            config,
            cache: Mutex::new(None),
        })
    }

    pub fn from_model_path(model_path: impl Into<PathBuf>) -> Result<Self> {
        Self::new(SauvolaConfig::new(model_path))
    }

    pub fn model_path(&self) -> &Path {
        &self.config.model_path
    }

    pub fn binarize_rgb(&self, image: &RgbImage) -> Result<GrayImage> {
        self.binarize_rgb_with_cutoff(image, 0.5)
    }

    pub fn binarize_rgb_with_cutoff(&self, image: &RgbImage, cutoff: f32) -> Result<GrayImage> {
        anyhow::ensure!(cutoff.is_finite(), "nonfinite binarization cutoff");
        let (width, height) = image.dimensions();
        if width == 0 || height == 0 {
            bail!("sauvola input image must be non-empty");
        }
        let graph = {
            let mut guard = self
                .cache
                .lock()
                .map_err(|_| anyhow::anyhow!("sauvola cache poisoned"))?;
            if guard.as_ref().map(|(w, h, _)| (*w, *h)) != Some((width, height)) {
                let graph = PreparedGraph::from_model_with_input_dims(
                    &self.model,
                    Some(&[1, height as i64, width as i64, 1]),
                )
                .with_context(|| format!("failed to prepare sauvola graph for {width}x{height}"))?;
                if graph.inputs.first().map(String::as_str) != Some("img01_inp") {
                    bail!(
                        "sauvola model must use input `img01_inp`, got {:?}",
                        graph.inputs
                    );
                }
                *guard = Some((width, height, Arc::new(graph)));
            }
            Arc::clone(&guard.as_ref().expect("sauvola graph prepared above").2)
        };
        let input = rgb_to_nhwc_gray_native(image);
        let outputs = graph
            .run_cpu(&input)
            .context("sauvola CPU inference failed")?;
        let out_name = graph
            .outputs
            .first()
            .context("sauvola graph has no output")?;
        let output = outputs
            .get(out_name)
            .with_context(|| format!("sauvola output `{out_name}` missing"))?;
        nhwc_gray_tensor_to_image(output, cutoff)
    }
}

pub fn hardware_gpu_available() -> bool {
    use crate::vision::runtime::device::GpuContext;
    pollster::block_on(GpuContext::shared()).is_ok_and(|ctx| !ctx.is_cpu_adapter)
}

pub const DEWARP_PORTRAIT: (usize, usize) = (576, 384);
pub const DEWARP_STRIDE: usize = 8;

#[derive(Debug, Clone)]
pub struct DewarpOutput {
    pub rows: usize,
    pub cols: usize,
    // [2, rows, cols]: x then y correction to the identity map; -1 and +1 are the view edges.
    pub flow: Vec<f32>,
    // [2, rows, cols]: page mask then gutter heat, probabilities.
    pub maps: Vec<f32>,
    pub scores: [f32; 2],
}

pub struct DewarpNet {
    portrait: Mutex<CompiledGraph>,
    landscape: Mutex<CompiledGraph>,
}

impl DewarpNet {
    pub fn from_model_bytes(portrait: &[u8], landscape: &[u8]) -> Result<Self> {
        Self::from_models(
            load_model_from_bytes(portrait).context("failed to load the portrait dewarp model")?,
            load_model_from_bytes(landscape)
                .context("failed to load the landscape dewarp model")?,
        )
    }

    pub fn from_model_paths(portrait: &Path, landscape: &Path) -> Result<Self> {
        Self::from_models(
            load_model(portrait)
                .with_context(|| format!("failed to load dewarp model {}", portrait.display()))?,
            load_model(landscape)
                .with_context(|| format!("failed to load dewarp model {}", landscape.display()))?,
        )
    }

    fn from_models(portrait: ModelProto, landscape: ModelProto) -> Result<Self> {
        if !hardware_gpu_available() {
            bail!("no hardware GPU adapter; the dewarp model has no practical CPU path");
        }
        let (h, w) = DEWARP_PORTRAIT;
        let prepare = |model: &ModelProto, dims: [i64; 4]| -> Result<PreparedGraph> {
            let report =
                ModelReport::from_model(model).context("failed to inspect dewarp model")?;
            if !report.rejection_reasons.is_empty() {
                bail!(
                    "dewarp model is not compatible with lege-vision: {}",
                    report.rejection_reasons.join("; ")
                );
            }
            let graph = PreparedGraph::from_model_with_input_dims(model, Some(&dims))
                .context("failed to prepare dewarp graph")?;
            if graph.inputs.first().map(String::as_str) != Some("image") {
                bail!(
                    "dewarp model must use input `image`, got {:?}",
                    graph.inputs
                );
            }
            Ok(graph)
        };
        let portrait_graph = prepare(&portrait, [1, 3, h as i64, w as i64])?;
        let landscape_graph = prepare(&landscape, [1, 3, w as i64, h as i64])?;
        let portrait_compiled = pollster::block_on(CompiledGraph::build(&portrait_graph))
            .context("failed to compile the portrait dewarp graph")?;
        let landscape_compiled = pollster::block_on(CompiledGraph::build(&landscape_graph))
            .context("failed to compile the landscape dewarp graph")?;
        Ok(Self {
            portrait: Mutex::new(portrait_compiled),
            landscape: Mutex::new(landscape_compiled),
        })
    }

    pub fn input_size(landscape: bool) -> (usize, usize) {
        let (h, w) = DEWARP_PORTRAIT;
        if landscape { (w, h) } else { (h, w) }
    }

    // chw: NCHW RGB in [0,1]; mean/std are folded into the model, do not normalize.
    pub fn run(&self, landscape: bool, chw: Vec<f32>) -> Result<DewarpOutput> {
        let (height, width) = Self::input_size(landscape);
        let input = Tensor::new(vec![1, 3, height, width], chw)?;
        let entry = if landscape {
            &self.landscape
        } else {
            &self.portrait
        };
        let mut outputs = {
            let compiled = entry
                .lock()
                .map_err(|_| anyhow::anyhow!("dewarp graph lock poisoned"))?;
            pollster::block_on(compiled.run(&input)).context("dewarp inference failed")?
        };
        let mut take = |name: &str| -> Result<Vec<f32>> {
            outputs
                .remove(name)
                .map(|tensor| tensor.data)
                .with_context(|| format!("dewarp model has no output `{name}`"))
        };
        let (flow, maps, scores) = (take("flow")?, take("maps")?, take("scores")?);
        let (rows, cols) = (height / DEWARP_STRIDE, width / DEWARP_STRIDE);
        let plane = rows * cols;
        anyhow::ensure!(
            flow.len() == 2 * plane && maps.len() == 2 * plane && scores.len() == 2,
            "unexpected dewarp output sizes"
        );
        Ok(DewarpOutput {
            rows,
            cols,
            flow,
            maps,
            scores: [scores[0], scores[1]],
        })
    }
}

const REC_HEIGHT: i64 = 48;

const REC_WIDTH_BUCKETS: [u32; 5] = [160, 320, 480, 640, 960];

const REC_CACHE_CAP: usize = 16;
const REC_BATCH_SIZES: [usize; 4] = [1, 4, 8, 16];

#[derive(Debug, Clone)]
pub struct RecWord {
    pub text: String,
    // x0/x1: pixels in the original line crop, not the resized or padded tensor.
    pub x0: u32,
    pub x1: u32,
    pub confidence: f32,
}

#[derive(Debug, Clone)]
pub struct RecLine {
    pub text: String,
    pub words: Vec<RecWord>,
    pub confidence: Option<f32>,
}

struct RecGraph {
    width: u32,
    batch: usize,
    graph: PreparedGraph,
    compiled: CompiledGraph,
}

struct CompactRecOutput {
    rows: Vec<crate::vision::runtime::compiled::CompactTop2>,
    timesteps: usize,
    nw: u32,
    bucket: u32,
}

pub struct RecRecognizer {
    model: ModelProto,
    dict: crate::vision::decode::ctc::CtcDict,
    cache: Mutex<Vec<RecGraph>>,
}

#[derive(Debug, Clone)]
pub struct TokenRecognizerConfig {
    pub input_width: u32,
    pub input_height: u32,
    pub blank_index: Option<usize>,
    pub collapse_repeats: bool,
    pub end_token: Option<String>,
    pub mean: [f32; 3],
    pub scale: [f32; 3],
}

impl Default for TokenRecognizerConfig {
    fn default() -> Self {
        Self {
            input_width: 488,
            input_height: 488,
            blank_index: Some(0),
            collapse_repeats: true,
            end_token: None,
            mean: [0.5; 3],
            scale: [2.0; 3],
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TokenSequence {
    pub tokens: Vec<String>,
    pub confidence: Option<f32>,
}

pub struct TokenRecognizer {
    graph: PreparedGraph,
    compiled: Mutex<CompiledGraph>,
    tokens: Vec<String>,
    config: TokenRecognizerConfig,
}

impl TokenRecognizer {
    pub fn from_bytes(
        model_bytes: &[u8],
        dictionary: &str,
        config: TokenRecognizerConfig,
    ) -> Result<Self> {
        anyhow::ensure!(
            config.input_width > 0 && config.input_height > 0,
            "specialist input dimensions must be non-zero"
        );
        let model =
            load_model_from_bytes(model_bytes).context("failed to load specialist model bytes")?;
        let report =
            ModelReport::from_model(&model).context("failed to inspect specialist model")?;
        if !report.rejection_reasons.is_empty() {
            bail!(
                "specialist model is not compatible with lege-vision: {}",
                report.rejection_reasons.join("; ")
            );
        }
        let graph = PreparedGraph::from_model_with_input_dims(
            &model,
            Some(&[1, 3, config.input_height as i64, config.input_width as i64]),
        )
        .context("failed to prepare specialist graph")?;
        anyhow::ensure!(
            graph.outputs.len() == 1,
            "specialist graph must have one output"
        );
        let compiled = pollster::block_on(CompiledGraph::build(&graph))
            .context("failed to compile specialist graph")?;
        let tokens = dictionary
            .lines()
            .map(ToOwned::to_owned)
            .collect::<Vec<_>>();
        anyhow::ensure!(!tokens.is_empty(), "specialist dictionary is empty");
        Ok(Self {
            graph,
            compiled: Mutex::new(compiled),
            tokens,
            config,
        })
    }

    pub fn recognize_gray(&self, image: &GrayImage) -> Result<TokenSequence> {
        if image.width() == 0 || image.height() == 0 {
            return Ok(TokenSequence {
                tokens: Vec::new(),
                confidence: None,
            });
        }
        let tensor = specialist_tensor(image, &self.config);
        let output = pollster::block_on(
            self.compiled
                .lock()
                .map_err(|_| anyhow::anyhow!("specialist graph lock poisoned"))?
                .run_ctc_top2(&tensor),
        )
        .context("specialist inference failed")?;
        anyhow::ensure!(output.batch == 1, "specialist output batch must be one");
        anyhow::ensure!(
            output.classes == self.tokens.len(),
            "specialist output has {} classes but dictionary has {} entries",
            output.classes,
            self.tokens.len()
        );
        let mut tokens = Vec::new();
        let mut confidence = 0.0_f32;
        let mut emitted = 0_u32;
        let mut previous = usize::MAX;
        for row in output.rows {
            let index = row.class_index;
            let repeated = self.config.collapse_repeats && index == previous;
            previous = index;
            if repeated || self.config.blank_index == Some(index) {
                continue;
            }
            let token = &self.tokens[index];
            if self.config.end_token.as_deref() == Some(token) {
                break;
            }
            tokens.push(token.clone());
            confidence += if (0.0..=1.0).contains(&row.best) {
                row.best
            } else {
                1.0 / (1.0 + (row.second - row.best).exp())
            };
            emitted += 1;
        }
        Ok(TokenSequence {
            tokens,
            confidence: (emitted > 0).then_some(confidence / emitted as f32),
        })
    }

    pub fn output_name(&self) -> &str {
        &self.graph.outputs[0]
    }
}

fn specialist_tensor(image: &GrayImage, config: &TokenRecognizerConfig) -> Tensor {
    let resized = image::imageops::resize(
        image,
        config.input_width,
        config.input_height,
        image::imageops::FilterType::Triangle,
    );
    let plane = config.input_width as usize * config.input_height as usize;
    let mut data = vec![0.0_f32; plane * 3];
    for (index, pixel) in resized.pixels().enumerate() {
        let value = f32::from(pixel[0]) / 255.0;
        for channel in 0..3 {
            data[channel * plane + index] = (value - config.mean[channel]) * config.scale[channel];
        }
    }
    Tensor {
        shape: vec![
            1,
            3,
            config.input_height as usize,
            config.input_width as usize,
        ],
        data,
    }
}

impl RecRecognizer {
    pub fn from_bytes(model_bytes: &[u8], dict_text: &str) -> Result<Self> {
        let model = load_model_from_bytes(model_bytes).context("failed to load rec model bytes")?;
        Self::from_model(model, dict_text)
    }

    pub fn from_paths(model_path: impl AsRef<Path>, dict_path: impl AsRef<Path>) -> Result<Self> {
        let model = load_model(model_path.as_ref())
            .with_context(|| format!("failed to load rec model {:?}", model_path.as_ref()))?;
        let dict_text = std::fs::read_to_string(dict_path.as_ref())
            .with_context(|| format!("failed to read rec dict {:?}", dict_path.as_ref()))?;
        Self::from_model(model, &dict_text)
    }

    fn from_model(model: ModelProto, dict_text: &str) -> Result<Self> {
        let report = ModelReport::from_model(&model).context("failed to inspect rec model")?;
        if !report.rejection_reasons.is_empty() {
            bail!(
                "rec model is not compatible with lege-vision: {}",
                report.rejection_reasons.join("; ")
            );
        }
        let dict = crate::vision::decode::ctc::CtcDict::from_dict_text(dict_text);
        Ok(Self {
            model,
            dict,
            cache: Mutex::new(Vec::new()),
        })
    }

    pub fn num_classes(&self) -> usize {
        self.dict.num_classes()
    }

    fn bucket_for(width: u32) -> u32 {
        REC_WIDTH_BUCKETS
            .iter()
            .copied()
            .find(|&b| b >= width)
            // Oversize widths round up to even so half-width dispatches stay aligned.
            .unwrap_or_else(|| width + (width & 1))
    }

    fn build_for(
        &self,
        width: u32,
        batch: usize,
        related: Option<&CompiledGraph>,
    ) -> Result<RecGraph> {
        let dims = [batch as i64, 3, REC_HEIGHT, width as i64];
        let graph = PreparedGraph::from_model_with_input_dims(&self.model, Some(&dims))
            .with_context(|| {
                format!("failed to prepare rec graph for batch {batch}, width {width}")
            })?;
        let compiled = match related {
            Some(parent) => parent.build_related(&graph),
            None => pollster::block_on(CompiledGraph::build(&graph)),
        }
        .with_context(|| format!("failed to compile rec graph for width {width}"))?;
        Ok(RecGraph {
            width,
            batch,
            graph,
            compiled,
        })
    }

    fn run_preprocessed(&self, tensor: Tensor, nw: u32) -> Result<Option<CompactRecOutput>> {
        let bucket = Self::bucket_for(nw);
        let padded = pad_rec_width(tensor, nw, bucket);

        let output = {
            let mut cache = self
                .cache
                .lock()
                .map_err(|_| anyhow::anyhow!("rec cache poisoned"))?;
            match cache
                .iter()
                .position(|entry| entry.width == bucket && entry.batch == 1)
            {
                Some(0) => {}
                Some(index) => {
                    let entry = cache.remove(index);
                    cache.insert(0, entry);
                }
                None => {
                    let entry =
                        self.build_for(bucket, 1, cache.first().map(|entry| &entry.compiled))?;
                    cache.insert(0, entry);
                    cache.truncate(REC_CACHE_CAP);
                }
            }
            anyhow::ensure!(
                cache[0].graph.outputs.len() == 1,
                "rec graph must have one output"
            );
            pollster::block_on(cache[0].compiled.run_ctc_top2(&padded))
                .context("rec inference failed")?
        };
        if output.batch != 1 || output.classes != self.dict.num_classes() {
            bail!(
                "rec output has batch {} and {} classes but expected batch 1 and {} classes",
                output.batch,
                output.classes,
                self.dict.num_classes()
            );
        }
        Ok(Some(CompactRecOutput {
            rows: output.rows,
            timesteps: output.timesteps,
            nw,
            bucket,
        }))
    }

    fn run_preprocessed_batch(
        &self,
        inputs: Vec<(Tensor, u32)>,
        bucket: u32,
        graph_batch: usize,
    ) -> Result<Vec<CompactRecOutput>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let sample_elements = 3 * REC_HEIGHT as usize * bucket as usize;
        let mut data = vec![0.0_f32; sample_elements * graph_batch];
        for (index, (tensor, nw)) in inputs.iter().enumerate() {
            let padded = pad_rec_width(tensor.clone(), *nw, bucket);
            let start = index * sample_elements;
            data[start..start + sample_elements].copy_from_slice(&padded.data);
        }
        let batch_tensor = Tensor {
            shape: vec![graph_batch, 3, REC_HEIGHT as usize, bucket as usize],
            data,
        };
        let output = {
            let mut cache = self
                .cache
                .lock()
                .map_err(|_| anyhow::anyhow!("rec cache poisoned"))?;
            match cache
                .iter()
                .position(|entry| entry.width == bucket && entry.batch == graph_batch)
            {
                Some(0) => {}
                Some(index) => {
                    let entry = cache.remove(index);
                    cache.insert(0, entry);
                }
                None => {
                    let entry = self.build_for(
                        bucket,
                        graph_batch,
                        cache.first().map(|entry| &entry.compiled),
                    )?;
                    cache.insert(0, entry);
                    cache.truncate(REC_CACHE_CAP);
                }
            }
            anyhow::ensure!(
                cache[0].graph.outputs.len() == 1,
                "batched rec graph must have one output"
            );
            pollster::block_on(cache[0].compiled.run_ctc_top2(&batch_tensor))
                .context("batched rec inference failed")?
        };
        if output.batch != graph_batch || output.classes != self.dict.num_classes() {
            bail!(
                "batched rec output is [{}, {}, {}], expected batch {} and {} classes",
                output.batch,
                output.timesteps,
                output.classes,
                graph_batch,
                self.dict.num_classes()
            );
        }
        let timesteps = output.timesteps;
        inputs
            .into_iter()
            .enumerate()
            .map(|(index, (_, nw))| {
                let start = index * timesteps;
                Ok(CompactRecOutput {
                    rows: output.rows[start..start + timesteps].to_vec(),
                    timesteps,
                    nw,
                    bucket,
                })
            })
            .collect()
    }

    fn run_line(&self, line: &RgbImage) -> Result<Option<CompactRecOutput>> {
        if line.width() == 0 || line.height() == 0 {
            return Ok(None);
        }
        let (tensor, nw) = preprocess::rec_line_tensor(line).context("rec preprocess failed")?;
        self.run_preprocessed(tensor, nw)
    }

    fn run_gray_line(&self, line: &GrayImage) -> Result<Option<CompactRecOutput>> {
        if line.width() == 0 || line.height() == 0 {
            return Ok(None);
        }
        let (tensor, nw) =
            preprocess::rec_line_tensor_gray(line).context("grayscale rec preprocess failed")?;
        self.run_preprocessed(tensor, nw)
    }

    pub fn recognize(&self, line: &RgbImage) -> Result<String> {
        match self.run_line(line)? {
            None => Ok(String::new()),
            Some(output) => Ok(crate::vision::decode::ctc::ctc_greedy_decode_compact_spans(
                &output.rows,
                &self.dict,
            )
            .into_iter()
            .map(|span| self.dict.char_at(span.class_index))
            .collect()),
        }
    }

    pub fn recognize_words(&self, line: &RgbImage) -> Result<RecLine> {
        let crop_w = line.width();
        self.decode_words(crop_w, self.run_line(line)?)
    }

    pub fn recognize_words_gray(&self, line: &GrayImage) -> Result<RecLine> {
        self.decode_words(line.width(), self.run_gray_line(line)?)
    }

    pub fn recognize_words_gray_batch(&self, lines: &[GrayImage]) -> Result<Vec<RecLine>> {
        let mut groups = std::collections::BTreeMap::<u32, Vec<(usize, Tensor, u32, u32)>>::new();
        let mut results = vec![
            RecLine {
                text: String::new(),
                words: Vec::new(),
                confidence: None,
            };
            lines.len()
        ];
        for (index, line) in lines.iter().enumerate() {
            if line.width() == 0 || line.height() == 0 {
                continue;
            }
            let (tensor, nw) = preprocess::rec_line_tensor_gray(line)
                .context("grayscale batch rec preprocess failed")?;
            groups
                .entry(Self::bucket_for(nw))
                .or_default()
                .push((index, tensor, nw, line.width()));
        }
        for (bucket, group) in groups {
            let mut offset = 0;
            while offset < group.len() {
                let remaining = group.len() - offset;
                let graph_batch = REC_BATCH_SIZES
                    .iter()
                    .copied()
                    .find(|batch| *batch >= remaining.min(16))
                    .unwrap_or(16);
                let count = remaining.min(graph_batch);
                let chunk = &group[offset..offset + count];
                self.recognize_bucket_chunk(lines, chunk, bucket, graph_batch, &mut results)?;
                offset += count;
            }
        }
        Ok(results)
    }

    fn recognize_bucket_chunk(
        &self,
        lines: &[GrayImage],
        chunk: &[(usize, Tensor, u32, u32)],
        bucket: u32,
        graph_batch: usize,
        results: &mut [RecLine],
    ) -> Result<()> {
        let inputs = chunk
            .iter()
            .map(|(_, tensor, nw, _)| (tensor.clone(), *nw))
            .collect::<Vec<_>>();
        match self.run_preprocessed_batch(inputs, bucket, graph_batch) {
            Ok(outputs) => {
                for ((index, _, _, crop_width), output) in chunk.iter().zip(outputs) {
                    results[*index] = self.decode_words(*crop_width, Some(output))?;
                }
            }
            Err(_) => {
                for (index, _, _, _) in chunk {
                    results[*index] = self.recognize_words_gray(&lines[*index])?;
                }
            }
        }
        Ok(())
    }

    fn decode_words(&self, crop_w: u32, output: Option<CompactRecOutput>) -> Result<RecLine> {
        let Some(output) = output else {
            return Ok(RecLine {
                text: String::new(),
                words: Vec::new(),
                confidence: None,
            });
        };
        let spans =
            crate::vision::decode::ctc::ctc_greedy_decode_compact_spans(&output.rows, &self.dict);
        let timesteps = output.timesteps;
        let nw = output.nw;
        let bucket = output.bucket;

        // Content fills the first nw/bucket of the timesteps; the rest is padding.
        let content_t = (timesteps as f32 * nw as f32 / bucket.max(1) as f32).max(1.0);
        let step_px = crop_w as f32 / content_t;
        let x_of = |t: usize| -> u32 {
            ((t as f32 / content_t) * crop_w as f32)
                .round()
                .clamp(0.0, crop_w as f32) as u32
        };

        let mut text = String::new();
        let mut words = Vec::new();
        let mut cur = String::new();
        let mut cur_start: Option<usize> = None;
        let mut cur_last = 0usize;
        let mut cur_confidence = 0.0_f32;
        let mut cur_glyphs = 0_u32;
        let mut line_confidence = 0.0_f32;
        let mut line_glyphs = 0_u32;
        let flush = |cur: &mut String,
                     start: Option<usize>,
                     last: usize,
                     confidence: &mut f32,
                     glyphs: &mut u32,
                     words: &mut Vec<RecWord>| {
            if let Some(s) = start
                && !cur.is_empty()
            {
                let x0 = x_of(s).min(crop_w.saturating_sub(1));
                let x1 = (x_of(last) + step_px.ceil() as u32).clamp(x0.saturating_add(1), crop_w);
                words.push(RecWord {
                    text: std::mem::take(cur),
                    x0,
                    x1,
                    confidence: *confidence / (*glyphs).max(1) as f32,
                });
            }
            cur.clear();
            *confidence = 0.0;
            *glyphs = 0;
        };
        for span in &spans {
            let glyph = self.dict.char_at(span.class_index);
            text.push_str(glyph);
            if glyph == " " {
                flush(
                    &mut cur,
                    cur_start,
                    cur_last,
                    &mut cur_confidence,
                    &mut cur_glyphs,
                    &mut words,
                );
                cur_start = None;
            } else {
                if cur_start.is_none() {
                    cur_start = Some(span.timestep);
                }
                cur_last = span.timestep;
                cur.push_str(glyph);
                cur_confidence += span.confidence;
                cur_glyphs += 1;
                line_confidence += span.confidence;
                line_glyphs += 1;
            }
        }
        flush(
            &mut cur,
            cur_start,
            cur_last,
            &mut cur_confidence,
            &mut cur_glyphs,
            &mut words,
        );

        Ok(RecLine {
            text: text.trim().to_string(),
            words,
            confidence: (line_glyphs > 0).then_some(line_confidence / line_glyphs as f32),
        })
    }

    pub fn recognize_lines(&self, lines: &[RgbImage]) -> Result<Vec<String>> {
        lines.iter().map(|line| self.recognize(line)).collect()
    }
}

fn pad_rec_width(tensor: Tensor, nw: u32, bucket: u32) -> Tensor {
    if nw == bucket {
        return tensor;
    }
    let h = REC_HEIGHT as usize;
    let nw = nw as usize;
    let bw = bucket as usize;
    let mut data = vec![0.0f32; 3 * h * bw];
    for c in 0..3 {
        for y in 0..h {
            let src = (c * h + y) * nw;
            let dst = (c * h + y) * bw;
            data[dst..dst + nw].copy_from_slice(&tensor.data[src..src + nw]);
        }
    }
    Tensor {
        shape: vec![1, 3, h, bw],
        data,
    }
}

// v6 loses accuracy squashed to 960 on 300 DPI scans; 1280 matches TurboOCR's cap for the same weights.
fn det_limit_side(generation: PpOcrGeneration) -> u32 {
    match generation {
        PpOcrGeneration::V5 => 960,
        PpOcrGeneration::V6 => 1280,
    }
}

const DET_CACHE_CAP: usize = 3;

#[derive(Debug, Clone, Copy)]
pub struct TextBox {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub score: f32,
}

impl TextBox {
    pub fn crop_rect(&self, img_w: u32, img_h: u32) -> (u32, u32, u32, u32) {
        let x0 = self.x0.floor().clamp(0.0, img_w as f32) as u32;
        let y0 = self.y0.floor().clamp(0.0, img_h as f32) as u32;
        let x1 = self.x1.ceil().clamp(0.0, img_w as f32) as u32;
        let y1 = self.y1.ceil().clamp(0.0, img_h as f32) as u32;
        (x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0))
    }
}

struct DetGraph {
    in_w: u32,
    in_h: u32,
    graph: PreparedGraph,
    compiled: CompiledGraph,
}

pub struct Detector {
    model: ModelProto,
    db: crate::vision::decode::db::DbConfig,
    limit_side: u32,
    cache: Mutex<Vec<DetGraph>>,
}

impl Detector {
    pub fn from_bytes(model_bytes: &[u8]) -> Result<Self> {
        Self::from_bytes_for_generation(model_bytes, PpOcrGeneration::V5)
    }

    pub fn from_bytes_for_generation(
        model_bytes: &[u8],
        generation: PpOcrGeneration,
    ) -> Result<Self> {
        let model = load_model_from_bytes(model_bytes).context("failed to load det model bytes")?;
        Self::from_model(model, generation)
    }

    pub fn from_path(model_path: impl AsRef<Path>) -> Result<Self> {
        let model = load_model(model_path.as_ref())
            .with_context(|| format!("failed to load det model {:?}", model_path.as_ref()))?;
        Self::from_model(model, PpOcrGeneration::V5)
    }

    fn from_model(model: ModelProto, generation: PpOcrGeneration) -> Result<Self> {
        let report = ModelReport::from_model(&model).context("failed to inspect det model")?;
        if !report.rejection_reasons.is_empty() {
            bail!(
                "det model is not compatible with lege-vision: {}",
                report.rejection_reasons.join("; ")
            );
        }
        Ok(Self {
            model,
            db: crate::vision::decode::db::DbConfig::for_generation(generation),
            limit_side: det_limit_side(generation),
            cache: Mutex::new(Vec::new()),
        })
    }

    fn build_for(&self, in_w: u32, in_h: u32, related: Option<&CompiledGraph>) -> Result<DetGraph> {
        let dims = [1, 3, in_h as i64, in_w as i64];
        let graph = PreparedGraph::from_model_with_input_dims(&self.model, Some(&dims))
            .with_context(|| format!("failed to prepare det graph for {in_w}x{in_h}"))?;
        let compiled = match related {
            Some(parent) => parent.build_related(&graph),
            None => pollster::block_on(CompiledGraph::build(&graph)),
        }
        .with_context(|| format!("failed to compile det graph for {in_w}x{in_h}"))?;
        Ok(DetGraph {
            in_w,
            in_h,
            graph,
            compiled,
        })
    }

    pub fn detect(&self, image: &RgbImage) -> Result<Vec<TextBox>> {
        let (iw, ih) = image.dimensions();
        if iw == 0 || ih == 0 {
            return Ok(Vec::new());
        }
        let det = preprocess::det_input_tensor(image, self.limit_side)
            .context("det preprocess failed")?;

        self.detect_preprocessed(det)
    }

    pub fn detect_gray(&self, image: &GrayImage) -> Result<Vec<TextBox>> {
        let (iw, ih) = image.dimensions();
        if iw == 0 || ih == 0 {
            return Ok(Vec::new());
        }
        let det = preprocess::det_input_tensor_gray(image, self.limit_side)
            .context("grayscale det preprocess failed")?;

        self.detect_preprocessed(det)
    }

    fn detect_preprocessed(&self, det: preprocess::DetInput) -> Result<Vec<TextBox>> {
        let (outputs, out_name) = {
            let mut cache = self
                .cache
                .lock()
                .map_err(|_| anyhow::anyhow!("det cache poisoned"))?;
            match cache
                .iter()
                .position(|e| e.in_w == det.in_w && e.in_h == det.in_h)
            {
                Some(0) => {}
                Some(index) => {
                    let entry = cache.remove(index);
                    cache.insert(0, entry);
                }
                None => {
                    let entry = self.build_for(
                        det.in_w,
                        det.in_h,
                        cache.first().map(|entry| &entry.compiled),
                    )?;
                    cache.insert(0, entry);
                    cache.truncate(DET_CACHE_CAP);
                }
            }
            let out_name = cache[0]
                .graph
                .outputs
                .first()
                .context("det graph has no output")?
                .clone();
            let outputs = pollster::block_on(cache[0].compiled.run(&det.tensor))
                .context("det inference failed")?;
            (outputs, out_name)
        };

        let prob = outputs
            .get(&out_name)
            .with_context(|| format!("det output `{out_name}` missing"))?;
        let (pw, ph) = match prob.shape.as_slice() {
            [_, _, h, w] => (*w, *h),
            [h, w] => (*w, *h),
            other => bail!("unexpected det output shape {other:?}"),
        };
        let db_boxes = crate::vision::decode::db::boxes_from_prob(&prob.data, pw, ph, &self.db);
        Ok(db_boxes
            .into_iter()
            .map(|b| TextBox {
                x0: b.x0 * det.scale_x,
                y0: b.y0 * det.scale_y,
                x1: b.x1 * det.scale_x,
                y1: b.y1 * det.scale_y,
                score: b.score,
            })
            .collect())
    }
}

fn rgb_to_nhwc_gray_native(image: &RgbImage) -> Tensor {
    let w = image.width() as usize;
    let h = image.height() as usize;
    let mut data = vec![0.0f32; h * w];
    for (x, y, pixel) in image.enumerate_pixels() {
        let p = pixel.0;
        let luma = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
        data[y as usize * w + x as usize] = luma / 255.0;
    }
    Tensor {
        shape: vec![1, h, w, 1],
        data,
    }
}

fn nhwc_gray_tensor_to_image(tensor: &Tensor, cutoff: f32) -> Result<GrayImage> {
    if tensor.shape.len() != 4 || tensor.shape[0] != 1 || tensor.shape[3] != 1 {
        bail!(
            "expected NHWC grayscale tensor [1,H,W,1], got {:?}",
            tensor.shape
        );
    }
    let h = tensor.shape[1];
    let w = tensor.shape[2];
    let mut image = GrayImage::new(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let value = if tensor.data[y * w + x] > cutoff {
                255u8
            } else {
                0u8
            };
            image.put_pixel(x as u32, y as u32, Luma([value]));
        }
    }
    Ok(image)
}

fn graph_output<'a>(
    graph: &PreparedGraph,
    outputs: &'a std::collections::HashMap<String, Tensor>,
    index: usize,
) -> Result<&'a Tensor> {
    let name = graph
        .outputs
        .get(index)
        .with_context(|| format!("graph has no output at index {index}"))?;
    outputs
        .get(name)
        .with_context(|| format!("missing model output tensor `{name}`"))
}

#[cfg(all(test, feature = "layout-detection"))]
mod pp_doclayout_tests {
    use super::*;
    use crate::vision::onnx::load_model;
    use crate::vision::reference::Tensor;
    use crate::vision::runtime::compiled::CompiledGraph;
    use std::path::PathBuf;

    fn read_f32(path: &std::path::Path) -> Vec<f32> {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn pp_doclayout_matches_ort_golden() {
        let (Some(model), Some(golden)) = (
            std::env::var_os("LEGE_PP_MODEL"),
            std::env::var_os("LEGE_PP_GOLDEN"),
        ) else {
            eprintln!("skipping pp_doclayout conformance: set LEGE_PP_MODEL and LEGE_PP_GOLDEN");
            return;
        };
        let model_path = PathBuf::from(model);
        let golden = PathBuf::from(golden);

        let model = load_model(&model_path).expect("load prepared PP model");
        let report = ModelReport::from_model(&model).expect("inspect PP model");
        assert!(
            report.rejection_reasons.is_empty(),
            "PP model rejected by bridge: {:?}",
            report.rejection_reasons
        );
        let graph = PreparedGraph::from_model(&model).expect("prepare PP graph");
        assert_eq!(graph.inputs.first().map(String::as_str), Some("pp_image"));
        let ctx = pollster::block_on(GpuContext::shared()).expect("initialize GPU context");
        let compiled =
            CompiledGraph::build_layout_with_context(&graph, ctx).expect("compile PP graph");

        let input = Tensor::new(
            vec![1, 3, 640, 640],
            read_f32(&golden.join("input_1x3x640x640.f32")),
        )
        .expect("golden input");
        let outputs = pollster::block_on(compiled.run(&input)).expect("run PP graph");

        let boxes = outputs.get(&graph.outputs[0]).expect("boxes output");
        let scores = outputs.get(&graph.outputs[1]).expect("scores output");
        assert_eq!(boxes.shape, vec![1, 8500, 4], "boxes shape");
        assert_eq!(scores.shape, vec![1, 23, 8500], "scores shape");

        let gold_boxes = read_f32(&golden.join("boxes_1x8500x4.f32"));
        let gold_scores = read_f32(&golden.join("scores_1x23x8500.f32"));

        let score_diff = max_abs_diff(&scores.data, &gold_scores);
        const N: usize = 8500;
        const C: usize = 23;
        let mut box_rel = 0.0f32;
        for i in 0..N {
            let best = (0..C)
                .map(|c| gold_scores[c * N + i])
                .fold(0.0f32, f32::max);
            if best < 0.3 {
                continue;
            }
            for k in 0..4 {
                let (g, o) = (boxes.data[i * 4 + k], gold_boxes[i * 4 + k]);
                box_rel = box_rel.max((g - o).abs() / o.abs().max(1.0));
            }
        }
        eprintln!(
            "PP conformance: max score |diff|={score_diff:.5}, max box rel diff (detections)={box_rel:.5}"
        );

        assert!(score_diff < 0.02, "score drift too large: {score_diff}");
        assert!(box_rel < 0.02, "detection box drift too large: {box_rel}");
    }

    #[test]
    fn pp_rec_ops_match_ort_golden() {
        let (Some(model), Some(golden)) = (
            std::env::var_os("LEGE_REC_MODEL"),
            std::env::var_os("LEGE_REC_GOLDEN"),
        ) else {
            eprintln!("skipping pp_rec conformance: set LEGE_REC_MODEL and LEGE_REC_GOLDEN");
            return;
        };
        let golden = PathBuf::from(golden);
        let model = load_model(&PathBuf::from(model)).expect("load prepared rec model");
        assert!(
            ModelReport::from_model(&model)
                .expect("inspect rec model")
                .rejection_reasons
                .is_empty(),
            "rec model rejected — ReduceMean/AveragePool not accepted?"
        );
        let graph = PreparedGraph::from_model_with_input_dims(&model, Some(&[1, 3, 48, 320]))
            .expect("prepare rec graph");
        assert_eq!(
            graph.inputs.first().map(String::as_str),
            Some("pp_rec_image")
        );

        let input = Tensor::new(
            vec![1, 3, 48, 320],
            read_f32(&golden.join("input_1x3x48x320.f32")),
        )
        .expect("golden input");
        let gold = read_f32(&golden.join("output.f32"));
        let out_name = &graph.outputs[0];

        let cpu = graph.run_cpu(&input).expect("run rec on CPU reference");
        let cpu_diff = max_abs_diff(&cpu.get(out_name).expect("cpu out").data, &gold);

        let compiled = pollster::block_on(CompiledGraph::build(&graph)).expect("compile rec graph");
        let gpu = pollster::block_on(compiled.run(&input)).expect("run rec on GPU");
        let gpu_diff = max_abs_diff(&gpu.get(out_name).expect("gpu out").data, &gold);

        eprintln!("PP-rec conformance: CPU max|diff|={cpu_diff:.5}  GPU max|diff|={gpu_diff:.5}");
        assert!(cpu_diff < 1e-2, "CPU reference drift too large: {cpu_diff}");
        assert!(gpu_diff < 5e-2, "GPU drift too large: {gpu_diff}");
    }

    fn edit_distance(a: &str, b: &str) -> usize {
        let a: Vec<char> = a.chars().collect();
        let b: Vec<char> = b.chars().collect();
        let mut prev: Vec<usize> = (0..=b.len()).collect();
        let mut cur = vec![0usize; b.len() + 1];
        for (i, ca) in a.iter().enumerate() {
            cur[0] = i + 1;
            for (j, cb) in b.iter().enumerate() {
                let cost = usize::from(ca != cb);
                cur[j + 1] = (prev[j] + cost).min(prev[j + 1] + 1).min(cur[j] + 1);
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        prev[b.len()]
    }

    #[test]
    fn pp_rec_ctc_matches_python() {
        let (Some(model), Some(dict), Some(lines_dir)) = (
            std::env::var_os("LEGE_REC_MODEL"),
            std::env::var_os("LEGE_REC_DICT"),
            std::env::var_os("LEGE_REC_LINES"),
        ) else {
            eprintln!(
                "skipping pp_rec ctc parity: set LEGE_REC_MODEL, LEGE_REC_DICT, LEGE_REC_LINES"
            );
            return;
        };
        let lines_dir = PathBuf::from(lines_dir);
        let model = load_model(&PathBuf::from(model)).expect("load rec model");
        let dict_text = std::fs::read_to_string(PathBuf::from(dict)).expect("read dict");
        let dict = crate::vision::decode::ctc::CtcDict::from_dict_text(&dict_text);

        let tsv = std::fs::read_to_string(lines_dir.join("lines.tsv")).expect("read lines.tsv");
        let mut checked = 0usize;
        let mut exact = 0usize;
        let mut total_edits = 0usize;
        let mut total_chars = 0usize;
        for row in tsv.lines() {
            let Some((png, expected)) = row.split_once('\t') else {
                continue;
            };
            let img = image::open(lines_dir.join(png))
                .unwrap_or_else(|e| panic!("open {png}: {e}"))
                .to_rgb8();
            let (tensor, nw) =
                crate::vision::preprocess::rec_line_tensor(&img).expect("rec preprocess");
            let graph =
                PreparedGraph::from_model_with_input_dims(&model, Some(&[1, 3, 48, nw as i64]))
                    .expect("prepare rec graph");
            let outputs = graph.run_cpu(&tensor).expect("run rec CPU");
            let logits = outputs.get(&graph.outputs[0]).expect("rec output");
            let text = crate::vision::decode::ctc::ctc_greedy_decode(logits, &dict);
            let edits = edit_distance(&text, expected);
            if edits == 0 {
                exact += 1;
            } else {
                eprintln!("  {png}: {edits} edit(s)\n    rust: {text:?}\n    py:   {expected:?}");
            }
            total_edits += edits;
            total_chars += expected.chars().count();
            checked += 1;
        }
        assert!(checked > 0, "no golden lines checked");
        let cer = total_edits as f32 / total_chars.max(1) as f32;
        eprintln!(
            "pp_rec ctc parity: {exact}/{checked} exact, {total_edits} edits / {total_chars} chars \
             (CER {cer:.4})"
        );
        assert!(
            cer < 0.01,
            "rec CER {cer:.4} exceeds 1% — likely a decode defect"
        );
    }

    #[test]
    fn pp_rec_recognizer_gpu_matches_golden() {
        let (Some(model), Some(dict), Some(lines_dir)) = (
            std::env::var_os("LEGE_REC_MODEL"),
            std::env::var_os("LEGE_REC_DICT"),
            std::env::var_os("LEGE_REC_LINES"),
        ) else {
            eprintln!(
                "skipping RecRecognizer GPU test: set LEGE_REC_MODEL, LEGE_REC_DICT, LEGE_REC_LINES"
            );
            return;
        };
        let lines_dir = PathBuf::from(lines_dir);
        let rec = RecRecognizer::from_paths(PathBuf::from(model), PathBuf::from(dict))
            .expect("build RecRecognizer");
        let tsv = std::fs::read_to_string(lines_dir.join("lines.tsv")).expect("read lines.tsv");
        let mut checked = 0usize;
        let mut total_edits = 0usize;
        let mut total_chars = 0usize;
        for row in tsv.lines() {
            let Some((png, expected)) = row.split_once('\t') else {
                continue;
            };
            let img = image::open(lines_dir.join(png))
                .unwrap_or_else(|e| panic!("open {png}: {e}"))
                .to_rgb8();
            let text = rec.recognize(&img).expect("recognize");
            let edits = edit_distance(&text, expected);
            if edits != 0 {
                eprintln!("  {png}: {edits} edit(s)\n    gpu: {text:?}\n    py:  {expected:?}");
            }
            total_edits += edits;
            total_chars += expected.chars().count();
            checked += 1;
        }
        assert!(checked > 0, "no golden lines checked");
        let cer = total_edits as f32 / total_chars.max(1) as f32;
        eprintln!("RecRecognizer GPU: {checked} lines, CER {cer:.4}");
        assert!(cer < 0.01, "RecRecognizer GPU CER {cer:.4} exceeds 1%");
    }

    #[test]
    fn pp_det_prob_matches_golden() {
        let (Some(model), Some(golden)) = (
            std::env::var_os("LEGE_DET_MODEL"),
            std::env::var_os("LEGE_DET_GOLDEN"),
        ) else {
            eprintln!("skipping det golden: set LEGE_DET_MODEL and LEGE_DET_GOLDEN");
            return;
        };
        let golden = PathBuf::from(golden);
        let meta = std::fs::read_to_string(golden.join("meta.txt")).expect("read meta.txt");
        let nums: Vec<u64> = meta
            .split_whitespace()
            .map(|s| s.parse().expect("meta int"))
            .collect();
        let (in_w, in_h, n_boxes) = (nums[0] as i64, nums[1] as i64, nums[2] as usize);

        let model = load_model(&PathBuf::from(model)).expect("load det model");
        let graph = PreparedGraph::from_model_with_input_dims(&model, Some(&[1, 3, in_h, in_w]))
            .expect("prepare det graph");
        let input = Tensor::new(
            vec![1, 3, in_h as usize, in_w as usize],
            read_f32(&golden.join("input.f32")),
        )
        .expect("golden det input");
        let gold = read_f32(&golden.join("prob.f32"));
        let out_name = &graph.outputs[0];

        let cpu = graph.run_cpu(&input).expect("run det CPU");
        let cpu_diff = max_abs_diff(&cpu.get(out_name).expect("cpu out").data, &gold);
        let compiled = pollster::block_on(CompiledGraph::build(&graph)).expect("compile det graph");
        let gpu = pollster::block_on(compiled.run(&input)).expect("run det GPU");
        let gpu_diff = max_abs_diff(&gpu.get(out_name).expect("gpu out").data, &gold);
        eprintln!("PP-det prob parity: CPU max|diff|={cpu_diff:.5} GPU max|diff|={gpu_diff:.5}");
        assert!(cpu_diff < 1e-2, "CPU det drift too large: {cpu_diff}");
        assert!(gpu_diff < 5e-2, "GPU det drift too large: {gpu_diff}");

        let db = crate::vision::decode::db::DbConfig::default();
        let boxes =
            crate::vision::decode::db::boxes_from_prob(&gold, in_w as usize, in_h as usize, &db);
        eprintln!("PP-det DB boxes: rust={} python={n_boxes}", boxes.len());
        let lo = n_boxes.saturating_sub(n_boxes / 4 + 3);
        let hi = n_boxes + n_boxes / 4 + 3;
        assert!(
            (lo..=hi).contains(&boxes.len()),
            "rust box count {} outside [{lo},{hi}] of python {n_boxes}",
            boxes.len()
        );
    }

    #[test]
    fn pp_detector_page_smoke() {
        let (Some(model), Some(page)) = (
            std::env::var_os("LEGE_DET_MODEL"),
            std::env::var_os("LEGE_DET_PAGE"),
        ) else {
            eprintln!("skipping detector smoke: set LEGE_DET_MODEL and LEGE_DET_PAGE");
            return;
        };
        let det = Detector::from_path(PathBuf::from(model)).expect("build Detector");
        let mut img = image::open(PathBuf::from(page))
            .expect("open page")
            .to_rgb8();
        let boxes = det.detect(&img).expect("detect");
        eprintln!(
            "Detector: {} boxes on {}x{}",
            boxes.len(),
            img.width(),
            img.height()
        );
        assert!(!boxes.is_empty(), "detector found no boxes");
        if let Some(out) = std::env::var_os("LEGE_DET_DRAW") {
            for b in &boxes {
                draw_rect(&mut img, b.x0, b.y0, b.x1, b.y1, [255, 0, 0]);
            }
            img.save(PathBuf::from(out)).expect("save overlay");
        }
    }

    fn draw_rect(img: &mut RgbImage, x0: f32, y0: f32, x1: f32, y1: f32, c: [u8; 3]) {
        let (w, h) = img.dimensions();
        let x0 = x0.max(0.0) as u32;
        let y0 = y0.max(0.0) as u32;
        let x1 = (x1 as u32).min(w.saturating_sub(1));
        let y1 = (y1 as u32).min(h.saturating_sub(1));
        for t in 0..3u32 {
            for x in x0..=x1.min(w - 1) {
                if y0 + t < h {
                    img.put_pixel(x, y0 + t, image::Rgb(c));
                }
                if y1 >= t {
                    img.put_pixel(x, y1 - t, image::Rgb(c));
                }
            }
            for y in y0..=y1.min(h - 1) {
                if x0 + t < w {
                    img.put_pixel(x0 + t, y, image::Rgb(c));
                }
                if x1 >= t {
                    img.put_pixel(x1 - t, y, image::Rgb(c));
                }
            }
        }
    }

    #[test]
    fn pp_rec_gpu_latency_bench() {
        let (Some(model), Some(_)) = (
            std::env::var_os("LEGE_REC_MODEL"),
            std::env::var_os("LEGE_REC_BENCH"),
        ) else {
            eprintln!("skipping pp_rec latency bench: set LEGE_REC_MODEL and LEGE_REC_BENCH=1");
            return;
        };
        let model = load_model(&PathBuf::from(model)).expect("load rec model");

        let fill = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((i as f32 * 0.6180339887).fract() - 0.5) * 2.0)
                .collect()
        };

        let buckets = [160u32, 320, 480, 640, 960];
        const WARMUP: usize = 3;
        const ITERS: usize = 20;

        eprintln!("=== PP-rec GPU latency (single line) ===");
        let mut single_line_320_ms = 0.0f64;
        for &w in &buckets {
            let graph =
                PreparedGraph::from_model_with_input_dims(&model, Some(&[1, 3, 48, w as i64]))
                    .expect("prepare rec graph");
            let t_build = std::time::Instant::now();
            let compiled =
                pollster::block_on(CompiledGraph::build(&graph)).expect("compile rec graph");
            let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

            let input = Tensor::new(vec![1, 3, 48, w as usize], fill(3 * 48 * w as usize))
                .expect("bench input");
            for _ in 0..WARMUP {
                pollster::block_on(compiled.run(&input)).expect("warmup run");
            }
            let mut times = Vec::with_capacity(ITERS);
            for _ in 0..ITERS {
                let t = std::time::Instant::now();
                pollster::block_on(compiled.run(&input)).expect("timed run");
                times.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let median = times[times.len() / 2];
            let mean = times.iter().sum::<f64>() / times.len() as f64;
            if w == 320 {
                single_line_320_ms = median;
            }
            eprintln!(
                "  W={w:>4}: build={build_ms:>6.0}ms  run median={median:>6.2}ms mean={mean:>6.2}ms  ({} steps)",
                compiled.step_count()
            );
        }

        eprintln!("=== PP-rec GPU latency (batched, W=320) ===");
        for &b in &[4usize, 8, 16] {
            let graph =
                PreparedGraph::from_model_with_input_dims(&model, Some(&[b as i64, 3, 48, 320]))
                    .expect("prepare batched rec graph");
            let compiled = pollster::block_on(CompiledGraph::build(&graph))
                .expect("compile batched rec graph");
            let input = Tensor::new(vec![b, 3, 48, 320], fill(b * 3 * 48 * 320))
                .expect("batched bench input");
            for _ in 0..WARMUP {
                pollster::block_on(compiled.run(&input)).expect("warmup run");
            }
            let mut times = Vec::with_capacity(ITERS);
            for _ in 0..ITERS {
                let t = std::time::Instant::now();
                pollster::block_on(compiled.run(&input)).expect("timed run");
                times.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let median = times[times.len() / 2];
            let per_line = median / b as f64;
            let speedup = if per_line > 0.0 {
                single_line_320_ms / per_line
            } else {
                0.0
            };
            eprintln!(
                "  B={b:>2}: batch median={median:>6.2}ms  per-line={per_line:>5.2}ms  ({speedup:.1}x vs single)"
            );
        }
    }
}
