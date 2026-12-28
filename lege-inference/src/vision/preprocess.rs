use anyhow::Result;
#[cfg(feature = "layout-detection")]
use anyhow::bail;
use image::{GrayImage, RgbImage, imageops};

use crate::vision::reference;

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
const REC_MEAN: [f32; 3] = [0.5; 3];
const REC_STD: [f32; 3] = [0.5; 3];

fn normalize_rgb_nchw(image: &RgbImage, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let plane = image.width() as usize * image.height() as usize;
    let mut nchw = vec![0.0f32; 3 * plane];
    for (index, pixel) in image.pixels().enumerate() {
        for channel in 0..3 {
            nchw[channel * plane + index] =
                (pixel[channel] as f32 / 255.0 - mean[channel]) / std[channel];
        }
    }
    nchw
}

// Must stay value-identical to gray -> RGB then normalize_rgb_nchw.
fn normalize_gray_as_rgb_nchw(image: &GrayImage, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let plane = image.width() as usize * image.height() as usize;
    let mut nchw = vec![0.0f32; 3 * plane];
    for (index, pixel) in image.pixels().enumerate() {
        let value = pixel[0] as f32 / 255.0;
        for channel in 0..3 {
            nchw[channel * plane + index] = (value - mean[channel]) / std[channel];
        }
    }
    nchw
}

#[cfg(feature = "layout-detection")]
#[derive(Debug, Clone)]
pub(crate) struct PreprocessMeta {
    pub(crate) orig_w: u32,
    pub(crate) orig_h: u32,
    pub(crate) input_w: u32,
    pub(crate) input_h: u32,
}

#[cfg(feature = "layout-detection")]
pub(crate) struct PreprocessedImage {
    pub(crate) tensor: reference::Tensor,
    pub(crate) meta: PreprocessMeta,
}

#[cfg(feature = "layout-detection")]
pub(crate) fn stretch_imagenet_rgb(original: &RgbImage, size: u32) -> Result<PreprocessedImage> {
    let orig_w = original.width();
    let orig_h = original.height();
    if orig_w == 0 || orig_h == 0 {
        bail!("layout input image must be non-empty");
    }
    if size == 0 {
        bail!("layout input size must be non-zero");
    }

    let resized = imageops::resize(original, size, size, imageops::FilterType::Triangle);

    let nchw = normalize_rgb_nchw(&resized, IMAGENET_MEAN, IMAGENET_STD);

    Ok(PreprocessedImage {
        tensor: reference::Tensor::new(vec![1, 3, size as usize, size as usize], nchw)?,
        meta: PreprocessMeta {
            orig_w,
            orig_h,
            input_w: size,
            input_h: size,
        },
    })
}

pub(crate) fn rec_line_tensor(line: &RgbImage) -> Result<(reference::Tensor, u32)> {
    let (w, h) = line.dimensions();
    let nw = (((w as f32 * 48.0) / h.max(1) as f32).round() as u32).max(16);
    let resized = imageops::resize(line, nw, 48, imageops::FilterType::Triangle);
    let nchw = normalize_rgb_nchw(&resized, REC_MEAN, REC_STD);
    let tensor = reference::Tensor::new(vec![1, 3, 48, nw as usize], nchw)?;
    Ok((tensor, nw))
}

pub(crate) fn rec_line_tensor_gray(line: &GrayImage) -> Result<(reference::Tensor, u32)> {
    let (w, h) = line.dimensions();
    let nw = (((w as f32 * 48.0) / h.max(1) as f32).round() as u32).max(16);
    let resized = imageops::resize(line, nw, 48, imageops::FilterType::Triangle);
    let nchw = normalize_gray_as_rgb_nchw(&resized, REC_MEAN, REC_STD);
    let tensor = reference::Tensor::new(vec![1, 3, 48, nw as usize], nchw)?;
    Ok((tensor, nw))
}

pub(crate) struct DetInput {
    pub(crate) tensor: reference::Tensor,
    pub(crate) in_w: u32,
    pub(crate) in_h: u32,
    pub(crate) scale_x: f32,
    pub(crate) scale_y: f32,
}

// PaddleOCR DetResizeForTest (limit_type 'max', only shrinks, sides multiples of 32) + NormalizeImage.
pub(crate) fn det_input_tensor(image: &RgbImage, limit: u32) -> Result<DetInput> {
    let (w, h) = image.dimensions();
    let scale = (limit as f32 / w.max(h) as f32).min(1.0);
    let round32 = |v: f32| -> u32 { (((v / 32.0).round() as u32) * 32).max(32) };
    let in_w = round32(w as f32 * scale);
    let in_h = round32(h as f32 * scale);

    let resized = imageops::resize(image, in_w, in_h, imageops::FilterType::Triangle);
    let nchw = normalize_rgb_nchw(&resized, IMAGENET_MEAN, IMAGENET_STD);
    Ok(DetInput {
        tensor: reference::Tensor::new(vec![1, 3, in_h as usize, in_w as usize], nchw)?,
        in_w,
        in_h,
        scale_x: w as f32 / in_w as f32,
        scale_y: h as f32 / in_h as f32,
    })
}

pub(crate) fn det_input_tensor_gray(image: &GrayImage, limit: u32) -> Result<DetInput> {
    let (w, h) = image.dimensions();
    let scale = (limit as f32 / w.max(h) as f32).min(1.0);
    let round32 = |v: f32| -> u32 { (((v / 32.0).round() as u32) * 32).max(32) };
    let in_w = round32(w as f32 * scale);
    let in_h = round32(h as f32 * scale);

    let resized = imageops::resize(image, in_w, in_h, imageops::FilterType::Triangle);
    let nchw = normalize_gray_as_rgb_nchw(&resized, IMAGENET_MEAN, IMAGENET_STD);
    Ok(DetInput {
        tensor: reference::Tensor::new(vec![1, 3, in_h as usize, in_w as usize], nchw)?,
        in_w,
        in_h,
        scale_x: w as f32 / in_w as f32,
        scale_y: h as f32 / in_h as f32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgb};

    fn sample_gray() -> GrayImage {
        GrayImage::from_fn(47, 23, |x, y| {
            Luma([((x * 17 + y * 29 + x * y) % 256) as u8])
        })
    }

    fn replicated_rgb(gray: &GrayImage) -> RgbImage {
        RgbImage::from_fn(gray.width(), gray.height(), |x, y| {
            let value = gray.get_pixel(x, y)[0];
            Rgb([value; 3])
        })
    }

    #[test]
    fn grayscale_rec_preprocess_matches_replicated_rgb() {
        let gray = sample_gray();
        let rgb = replicated_rgb(&gray);
        let (gray_tensor, gray_width) = rec_line_tensor_gray(&gray).unwrap();
        let (rgb_tensor, rgb_width) = rec_line_tensor(&rgb).unwrap();
        assert_eq!(gray_width, rgb_width);
        assert_eq!(gray_tensor.shape, rgb_tensor.shape);
        assert_eq!(gray_tensor.data, rgb_tensor.data);
    }

    #[test]
    fn grayscale_det_preprocess_matches_replicated_rgb() {
        let gray = sample_gray();
        let rgb = replicated_rgb(&gray);
        let gray_det = det_input_tensor_gray(&gray, 960).unwrap();
        let rgb_det = det_input_tensor(&rgb, 960).unwrap();
        assert_eq!((gray_det.in_w, gray_det.in_h), (rgb_det.in_w, rgb_det.in_h));
        assert_eq!(gray_det.tensor.shape, rgb_det.tensor.shape);
        assert_eq!(gray_det.tensor.data, rgb_det.tensor.data);
        assert_eq!(gray_det.scale_x, rgb_det.scale_x);
        assert_eq!(gray_det.scale_y, rgb_det.scale_y);
    }

    #[test]
    #[cfg(feature = "layout-detection")]
    fn layout_preprocess_rejects_empty_images_and_zero_target() {
        assert!(stretch_imagenet_rgb(&RgbImage::new(0, 1), 640).is_err());
        assert!(stretch_imagenet_rgb(&RgbImage::new(1, 1), 0).is_err());
    }
}
