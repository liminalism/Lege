struct BinarizeParams {
    width: u32, height: u32, mode: u32, invert_output: u32,
    fixed_threshold: u32, sauvola_window: u32, bg_window: u32, otsu_threshold: u32,
    k_factor: f32, percentile_c: f32, padded_width: u32, padded_height: u32,
    integral_width: u32, sauvola_radius: u32, debug_mode: u32, threshold_scale: f32,
}

@group(0) @binding(0) var<uniform> params: BinarizeParams;
@group(0) @binding(1) var<storage, read> gray_src: array<u32>;
@group(0) @binding(2) var<storage, read> integral_buf: array<u32>;
@group(0) @binding(3) var<storage, read> integral_sq_buf: array<u32>;
@group(0) @binding(4) var<storage, read> bg_buf: array<u32>;
@group(0) @binding(5) var<storage, read_write> dst: array<u32>;

fn apply_invert(v: u32) -> u32 {
    if params.invert_output != 0u { return 255u - v; }
    return v;
}

// Wrapping u32 differences are exact: every true window sum (and sum of squares) is < 2^32.
fn integral_rect_u32(x0: u32, y0: u32, x1: u32, y1: u32) -> u32 {
    let iw = params.integral_width;
    let d = integral_buf[(y1 + 1u) * iw + (x1 + 1u)];
    let b = integral_buf[(y1 + 1u) * iw + x0];
    let c = integral_buf[y0 * iw + (x1 + 1u)];
    let a = integral_buf[y0 * iw + x0];
    return d + a - b - c;
}

fn integral_rect_sq_u32(x0: u32, y0: u32, x1: u32, y1: u32) -> u32 {
    let iw = params.integral_width;
    let d = integral_sq_buf[(y1 + 1u) * iw + (x1 + 1u)];
    let b = integral_sq_buf[(y1 + 1u) * iw + x0];
    let c = integral_sq_buf[y0 * iw + (x1 + 1u)];
    let a = integral_sq_buf[y0 * iw + x0];
    return d + a - b - c;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    if x >= params.width || y >= params.height { return; }

    let idx = y * params.width + x;

    if params.debug_mode == 9u { dst[idx] = 255u; return; }
    if params.debug_mode == 7u { dst[idx] = x & 255u; return; }
    if params.debug_mode == 8u { dst[idx] = y & 255u; return; }

    let g_u = gray_src[idx] & 255u;
    let g = f32(g_u);

    // Original (x,y) sits at padded (x+r, y+r), so the window corners are (x,y)..(x+2r, y+2r).
    let r = params.sauvola_radius;
    let x1 = x + 2u * r;
    let y1 = y + 2u * r;

    let sum_u = integral_rect_u32(x, y, x1, y1);
    let sum_sq = integral_rect_sq_u32(x, y, x1, y1);
    let area = f32(params.sauvola_window * params.sauvola_window);
    let mean = f32(sum_u) / area;
    let variance = (f32(sum_sq) / area) - mean * mean;
    let stddev = sqrt(max(variance, 0.0));
    let sauvola_thr = mean * (1.0 + params.k_factor * (stddev / 127.0 - 1.0));
    let sauvola_bin = select(0u, 255u, g > sauvola_thr * params.threshold_scale);

    let bg = max(bg_buf[idx] & 255u, 1u);
    let normalized = u32(clamp(params.percentile_c / f32(bg) * g, 0.0, 255.0));
    let otsu_bin = select(0u, 255u, normalized > params.otsu_threshold);

    let fused = select(0u, 255u, sauvola_bin != 0u && otsu_bin != 0u);

    if params.debug_mode == 0u {
        dst[idx] = apply_invert(fused);
    } else if params.debug_mode == 1u {
        dst[idx] = apply_invert(sauvola_bin);
    } else if params.debug_mode == 2u {
        dst[idx] = apply_invert(otsu_bin);
    } else if params.debug_mode == 3u {
        dst[idx] = bg;
    } else if params.debug_mode == 4u {
        dst[idx] = normalized;
    } else if params.debug_mode == 5u {
        dst[idx] = u32(clamp(mean, 0.0, 255.0));
    } else if params.debug_mode == 6u {
        dst[idx] = u32(clamp(stddev, 0.0, 255.0));
    } else {
        dst[idx] = apply_invert(fused);
    }
}
