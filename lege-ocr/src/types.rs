use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct OcrResult {
    pub hocr: String,
    pub plain_text: String,
}

#[derive(Debug, Clone)]
pub struct TextRegion {
    pub page_index: usize,
    pub region_id: usize,
    pub class_name: Option<String>,
    pub bbox_highres: [u32; 4],
    pub confidence: f32,
}

#[derive(Debug, Clone)]
pub struct TextLineCrop {
    pub region_id: usize,
    pub line_index: usize,
    pub bbox_highres: [u32; 4],
    pub image_gray: image::GrayImage,
    pub baseline_y: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrWord {
    pub text: String,
    pub bbox_crop_local: [u32; 4],
    pub confidence: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrLineResult {
    pub text: String,
    pub confidence: Option<f32>,
    pub words: Vec<OcrWord>,
    pub bbox_highres: [u32; 4],
}

#[derive(Debug, Clone)]
pub struct SlowOcrPage {
    pub page_index: usize,
    pub hocr: String,
    pub regions: Vec<TextRegion>,
    pub lines: Vec<OcrLineResult>,
    pub blocks: Vec<crate::document::TextBlock>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SegmentationConfidence {
    High,
    Medium,
    Low,
}

impl SegmentationConfidence {
    pub fn meets_minimum(&self, minimum: &Self) -> bool {
        self.rank() >= minimum.rank()
    }

    fn rank(&self) -> u8 {
        match self {
            Self::Low => 0,
            Self::Medium => 1,
            Self::High => 2,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SegmentationResult {
    pub line_bboxes: Vec<[u32; 4]>,
    pub confidence: SegmentationConfidence,
}
