pub mod linearize;
mod types;

pub mod binarization;
pub mod color_processing;

pub use types::{BinarizationConfig, BinarizationOptions};

pub use binarization::{
    HeavySauvolaProcessor, binarize_gray, binarize_image, binarize_image_raw, binarizes_on_gpu,
};

pub use color_processing::{ImageRegionDitherMode, process_image_region};
