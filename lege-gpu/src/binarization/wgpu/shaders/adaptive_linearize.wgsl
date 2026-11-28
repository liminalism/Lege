struct BinarizeParams {
    width: u32, height: u32, mode: u32, invert_output: u32,
    fixed_threshold: u32, sauvola_window: u32, bg_window: u32, otsu_threshold: u32,
    k_factor: f32, percentile_c: f32, padded_width: u32, padded_height: u32,
    integral_width: u32, sauvola_radius: u32, debug_mode: u32, _pad0: u32,
}

@group(0) @binding(0) var<uniform> params: BinarizeParams;
@group(0) @binding(1) var<storage, read> rgba_src: array<u32>;
@group(0) @binding(2) var<storage, read_write> gray_dst: array<u32>;
@group(0) @binding(3) var<storage, read> srgb_lut: array<f32>;

fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.0031308 { return 12.92 * c; }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    if x >= params.width || y >= params.height { return; }
    let idx = y * params.width + x;

    let w = rgba_src[idx];
    let r_u = w & 0xFFu;
    let g_u = (w >> 8u) & 0xFFu;
    let b_u = (w >> 16u) & 0xFFu;

    let r_lin = srgb_lut[r_u];
    let g_lin = srgb_lut[g_u];
    let b_lin = srgb_lut[b_u];

    let y_lin = 0.2126 * r_lin + 0.7152 * g_lin + 0.0722 * b_lin;
    let y_srgb = linear_to_srgb(y_lin);

    gray_dst[idx] = u32(clamp(y_srgb * 255.0 + 0.5, 0.0, 255.0));
}
