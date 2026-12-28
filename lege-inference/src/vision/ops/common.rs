//! Shared tensor index utilities used across op implementations.

pub(crate) fn c_strides_raw(shape: &[usize]) -> Vec<usize> {
    let rank = shape.len();
    let mut s = vec![1usize; rank];
    for d in (0..rank.saturating_sub(1)).rev() {
        s[d] = s[d + 1] * shape[d + 1];
    }
    s
}

pub(crate) fn c_strides_u32(shape: &[usize]) -> [u32; 6] {
    let raw = c_strides_raw(shape);
    let mut out = [1u32; 6];
    for (d, &s) in raw.iter().enumerate() {
        out[d] = s as u32;
    }
    out
}

pub(crate) fn broadcast_strides_u32(out_shape: &[usize], in_shape: &[usize]) -> [u32; 6] {
    let rank = out_shape.len();
    let pad = rank - in_shape.len();
    let padded: Vec<usize> = (0..pad)
        .map(|_| 1usize)
        .chain(in_shape.iter().copied())
        .collect();
    let raw = c_strides_raw(&padded);
    let mut out = [0u32; 6];
    for d in 0..rank {
        out[d] = if padded[d] == 1 { 0 } else { raw[d] as u32 };
    }
    out
}

#[cfg(test)]
pub(crate) fn f32_from_bytes(bytes: &[u8]) -> Vec<f32> {
    bytemuck::cast_slice(bytes).to_vec()
}

const MAX_GROUPS_PER_DIM: u32 = 65535;

// Flat kernels index gid.y * num_workgroups.x * WG + gid.x and guard i >= n.
pub(crate) fn linear_grid(groups: usize) -> (u32, u32, u32) {
    let groups = (groups as u32).max(1);
    if groups <= MAX_GROUPS_PER_DIM {
        (groups, 1, 1)
    } else {
        (MAX_GROUPS_PER_DIM, groups.div_ceil(MAX_GROUPS_PER_DIM), 1)
    }
}
