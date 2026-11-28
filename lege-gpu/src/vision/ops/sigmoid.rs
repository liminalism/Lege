pub(crate) const SIGMOID_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params[0] { return; }
    out[i] = 1.0 / (1.0 + exp(-inp[i]));
}
"#;

pub(crate) const SILU_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<f32>;
@group(0) @binding(1) var<storage, read_write> out    : array<f32>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params[0] { return; }
    let x = inp[i];
    out[i] = x / (1.0 + exp(-x));
}
"#;

pub(crate) const SIGMOID_VEC4_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out    : array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params[0] { return; }
    let x = inp[i];
    out[i] = vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-x));
}
"#;

pub(crate) const SILU_VEC4_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       inp    : array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out    : array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>       params : array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params[0] { return; }
    let x = inp[i];
    out[i] = x / (vec4<f32>(1.0) + exp(-x));
}
"#;
