//! Pointwise activation kernels: Relu, HardSwish, HardSigmoid, Sqrt, Erf, Pow.
//! Same binding layout as `sigmoid.rs`: one input, one output, a params buffer.

pub(crate) const RELU_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    out[i] = max(0.0, inp[i]);
}
"#;

pub(crate) const HARDSWISH_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    let x = inp[i];
    out[i] = x * clamp(x / 6.0 + 0.5, 0.0, 1.0);
}
"#;

pub(crate) const HARDSIGMOID_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    let alpha = bitcast<f32>(params[1]);
    let beta  = bitcast<f32>(params[2]);
    out[i] = clamp(alpha * inp[i] + beta, 0.0, 1.0);
}
"#;

pub(crate) const SQRT_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    out[i] = sqrt(inp[i]);
}
"#;

// Abramowitz & Stegun 7.1.26; `reference::erf` must match term for term (CPU/GPU parity).
pub(crate) const ERF_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    let x = inp[i];
    let t = 1.0 / (1.0 + 0.3275911 * abs(x));
    let poly = t * (0.254829592
             + t * (-0.284496736
             + t * (1.421413741
             + t * (-1.453152027
             + t * 1.061405429))));
    let magnitude = 1.0 - poly * exp(-x * x);
    out[i] = select(-magnitude, magnitude, x >= 0.0);
}
"#;

// WGSL pow is undefined for x < 0: the sign is rebuilt for integer exponents (as Rust powf).
pub(crate) const POW_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    let x = inp[i];
    let e = bitcast<f32>(params[1]);
    if x >= 0.0 {
        out[i] = pow(x, e);
    } else if e == round(e) {
        // Integer exponent: |x|^e with sign from odd/even parity.
        let mag = pow(-x, e);
        let odd = (e - 2.0 * floor(e * 0.5)) != 0.0;
        out[i] = select(mag, -mag, odd);
    } else {
        out[i] = pow(x, e);
    }
}
"#;

pub(crate) const NEG_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    out[i] = -inp[i];
}
"#;

pub(crate) const ABS_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    out[i] = abs(inp[i]);
}
"#;

pub(crate) const NOT_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    out[i] = select(0.0, 1.0, inp[i] == 0.0);
}
"#;

pub(crate) const TANH_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    let x = inp[i];
    let c = clamp(x, -20.0, 20.0);
    let e = exp(-2.0 * abs(c));
    let m = (1.0 - e) / (1.0 + e);
    out[i] = select(-m, m, x >= 0.0);
}
"#;

pub(crate) const GELU_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    let x = inp[i];
    let z = x * 0.70710678118654752;
    let t = 1.0 / (1.0 + 0.3275911 * abs(z));
    let poly = t * (0.254829592
             + t * (-0.284496736
             + t * (1.421413741
             + t * (-1.453152027
             + t * 1.061405429))));
    let mag = 1.0 - poly * exp(-z * z);
    let erf_z = select(-mag, mag, z >= 0.0);
    out[i] = 0.5 * x * (1.0 + erf_z);
}
"#;

pub(crate) const GELU_TANH_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    let x = inp[i];
    let inner = 0.7978846 * (x + 0.044715 * x * x * x);
    let c = clamp(inner, -20.0, 20.0);
    let e = exp(-2.0 * abs(c));
    let m = (1.0 - e) / (1.0 + e);
    let th = select(-m, m, inner >= 0.0);
    out[i] = 0.5 * x * (1.0 + th);
}
"#;

pub(crate) const CAST_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    let x = inp[i];
    let mode = params[1];
    if mode == 1u {
        out[i] = trunc(x);
    } else if mode == 2u {
        out[i] = select(0.0, 1.0, x != 0.0);
    } else {
        out[i] = x;
    }
}
"#;

pub(crate) const CLIP_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 256u + gid.x;
    if i >= params[0] { return; }
    let lo = bitcast<f32>(params[1]);
    let hi = bitcast<f32>(params[2]);
    out[i] = clamp(inp[i], lo, hi);
}
"#;
