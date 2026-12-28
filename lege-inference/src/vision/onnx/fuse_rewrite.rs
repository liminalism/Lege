//! Fuses PyTorch transformer op chains into `LayerNorm`, `FlashAttention`, and `FusedMatMul`. A
//! value is absorbed only when its producer is its sole reader and it is not a graph output; the
//! fused op takes the slot of the last op it absorbs, so every input it reads is produced before it.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::Result;

use crate::vision::onnx::types::{
    Activation, ElementwiseKind, PlannedOp, PlannedOpKind, UnaryKind,
};
use crate::vision::reference::{Tensor, widen_f16_tensor};

pub(crate) fn fuse_transformer_ops(
    ops: Vec<PlannedOp>,
    graph_outputs: &[String],
    known_shapes: &mut BTreeMap<String, Vec<i64>>,
    constants: &mut HashMap<String, Tensor>,
    constants_f16: &mut HashMap<String, (Vec<usize>, Vec<u16>)>,
) -> Result<Vec<PlannedOp>> {
    let mut g = Fuser {
        ops: ops.into_iter().map(Some).collect(),
        producer: HashMap::new(),
        readers: HashMap::new(),
        outputs: graph_outputs.iter().cloned().collect(),
        known_shapes,
        constants,
        constants_f16,
        fresh: 0,
        verified_band_tables: HashMap::new(),
    };
    g.index();
    for i in 0..g.ops.len() {
        if g.is_ln_start(i) {
            g.try_layer_norm(i)?;
        }
    }
    for i in 0..g.ops.len() {
        g.try_flash_attention(i)?;
    }
    for i in 0..g.ops.len() {
        g.try_matmul(i)?;
    }
    g.prune_dead_ops();
    Ok(g.ops.into_iter().flatten().collect())
}

struct Fuser<'a> {
    ops: Vec<Option<PlannedOp>>,
    producer: HashMap<String, usize>,
    readers: HashMap<String, Vec<usize>>,
    outputs: HashSet<String>,
    known_shapes: &'a mut BTreeMap<String, Vec<i64>>,
    constants: &'a mut HashMap<String, Tensor>,
    constants_f16: &'a mut HashMap<String, (Vec<usize>, Vec<u16>)>,
    fresh: usize,
    verified_band_tables: HashMap<String, Option<(usize, f32)>>,
}

struct Mm {
    a: String,
    b: String,
    a_shape: Vec<i64>,
    b_shape: Vec<i64>,
    alpha: f32,
    trans_b: bool,
    n: usize,
    bias: Option<Vec<f32>>,
    residual: Option<(String, Vec<i64>)>,
    act: Activation,
    out: String,
    out_shape: Vec<i64>,
    slot: usize,
}

impl Fuser<'_> {
    fn index(&mut self) {
        self.producer.clear();
        self.readers.clear();
        for (i, op) in self.ops.iter().enumerate() {
            let Some(op) = op else { continue };
            for o in &op.outputs {
                self.producer.insert(o.clone(), i);
            }
            for v in &op.inputs {
                let r = self.readers.entry(v.clone()).or_default();
                if r.last() != Some(&i) {
                    r.push(i);
                }
            }
        }
    }

    fn op(&self, i: usize) -> Option<&PlannedOp> {
        self.ops.get(i)?.as_ref()
    }

    fn sole_reader(&self, value: &str) -> Option<usize> {
        if self.outputs.contains(value) {
            return None;
        }
        match self.readers.get(value).map(Vec::as_slice) {
            Some([only]) => {
                let op = self.op(*only)?;
                (op.inputs.iter().filter(|v| *v == value).count() == 1).then_some(*only)
            }
            _ => None,
        }
    }

    fn constant(&self, name: &str) -> Option<Cow<'_, Tensor>> {
        if let Some(t) = self.constants.get(name) {
            return Some(Cow::Borrowed(t));
        }
        let (shape, bits) = self.constants_f16.get(name)?;
        widen_f16_tensor(shape, bits).ok().map(Cow::Owned)
    }

    fn other_const(&self, op: &PlannedOp, value: &str) -> Option<Tensor> {
        if op.inputs.len() != 2 {
            return None;
        }
        let other = if op.inputs[0] == value {
            &op.inputs[1]
        } else if op.inputs[1] == value {
            &op.inputs[0]
        } else {
            return None;
        };
        self.constant(other).map(Cow::into_owned)
    }

    fn other_input<'b>(op: &'b PlannedOp, value: &str) -> Option<&'b String> {
        match op.inputs.as_slice() {
            [x, y] if x == value => Some(y),
            [x, y] if y == value => Some(x),
            _ => None,
        }
    }

    fn add_constant(&mut self, stem: &str, shape: Vec<usize>, data: Vec<f32>) -> Result<String> {
        self.fresh += 1;
        let name = format!("{stem}__fused{}", self.fresh);
        self.known_shapes
            .insert(name.clone(), shape.iter().map(|&d| d as i64).collect());
        self.constants
            .insert(name.clone(), Tensor::new(shape, data)?);
        Ok(name)
    }

    fn remove(&mut self, i: usize) {
        self.ops[i] = None;
    }

    fn is_ln_start(&self, i: usize) -> bool {
        matches!(
            self.op(i).map(|op| &op.kind),
            Some(PlannedOpKind::ReduceSum {
                mean: true,
                keepdims: true,
                ..
            })
        )
    }

    fn reader_kind(&self, value: &str) -> Option<(usize, &PlannedOp)> {
        let i = self.sole_reader(value)?;
        Some((i, self.op(i)?))
    }

    fn try_layer_norm(&mut self, i: usize) -> Result<()> {
        let Some(plan) = self.match_layer_norm(i) else {
            return Ok(());
        };
        let LnMatch {
            x,
            x_shape,
            axis,
            epsilon,
            gamma,
            beta,
            chain,
            tail,
        } = plan;
        let dim = x_shape[axis] as usize;
        let tail_op = self.op(tail).expect("tail op");
        let (out, out_shape, name) = (
            tail_op.outputs[0].clone(),
            tail_op.output_shapes[0].clone(),
            tail_op.name.clone(),
        );
        let g = self.add_constant(&format!("{out}__ln_gamma"), vec![dim], gamma)?;
        let b = self.add_constant(&format!("{out}__ln_beta"), vec![dim], beta)?;
        for &c in &chain {
            self.remove(c);
        }
        self.ops[tail] = Some(PlannedOp {
            name: format!("{name}/layernorm"),
            inputs: vec![x, g, b],
            outputs: vec![out],
            input_shapes: vec![x_shape, vec![dim as i64], vec![dim as i64]],
            output_shapes: vec![out_shape],
            kind: PlannedOpKind::LayerNorm { axis, epsilon },
        });
        self.index();
        Ok(())
    }

    fn match_layer_norm(&self, i: usize) -> Option<LnMatch> {
        let r1 = self.op(i)?;
        let PlannedOpKind::ReduceSum { axis, .. } = r1.kind else {
            return None;
        };
        let x = r1.inputs.first()?.clone();
        let x_shape = r1.input_shapes.first()?.clone();
        let rank = x_shape.len();
        let mean = &r1.outputs[0];
        let (sub_i, sub) = self.reader_kind(mean)?;
        if !matches!(sub.kind, PlannedOpKind::Elementwise(ElementwiseKind::Sub))
            || sub.inputs != [x.clone(), mean.clone()]
        {
            return None;
        }
        let d = &sub.outputs[0];
        let readers = self.readers.get(d)?;
        if readers.len() != 2 || self.outputs.contains(d) {
            return None;
        }
        let (mut pow_i, mut div_i) = (None, None);
        for &r in readers {
            match &self.op(r)?.kind {
                PlannedOpKind::Unary(UnaryKind::Pow { exponent }) if *exponent == 2.0 => {
                    pow_i = Some(r)
                }
                PlannedOpKind::Elementwise(ElementwiseKind::Div) => div_i = Some(r),
                _ => return None,
            }
        }
        let (pow_i, div_i) = (pow_i?, div_i?);
        let (r2_i, r2) = self.reader_kind(&self.op(pow_i)?.outputs[0])?;
        match r2.kind {
            PlannedOpKind::ReduceSum {
                axis: a2,
                keepdims: true,
                mean: true,
            } if a2 == axis => {}
            _ => return None,
        }
        let (add_i, add) = self.reader_kind(&r2.outputs[0])?;
        let eps = self.other_const(add, &r2.outputs[0])?;
        if !matches!(add.kind, PlannedOpKind::Elementwise(ElementwiseKind::Add))
            || eps.data.len() != 1
        {
            return None;
        }
        let (sqrt_i, sqrt) = self.reader_kind(&add.outputs[0])?;
        if !matches!(sqrt.kind, PlannedOpKind::Unary(UnaryKind::Sqrt)) {
            return None;
        }
        let div = self.op(div_i)?;
        if self.sole_reader(&sqrt.outputs[0]) != Some(div_i)
            || div.inputs != [d.clone(), sqrt.outputs[0].clone()]
        {
            return None;
        }
        let dim = x_shape[axis] as usize;
        let mut chain = vec![i, sub_i, pow_i, r2_i, add_i, sqrt_i, div_i];
        let mut tail = div_i;
        let (mut gamma, mut beta) = (vec![1.0; dim], vec![0.0; dim]);
        if let Some((mul_i, mul)) = self.reader_kind(&div.outputs[0])
            && matches!(mul.kind, PlannedOpKind::Elementwise(ElementwiseKind::Mul))
            && let Some(g) = self
                .other_const(mul, &div.outputs[0])
                .and_then(|t| axis_vector(&t, rank, axis, dim))
        {
            gamma = g;
            chain.push(mul_i);
            tail = mul_i;
            if let Some((badd_i, badd)) = self.reader_kind(&mul.outputs[0])
                && matches!(badd.kind, PlannedOpKind::Elementwise(ElementwiseKind::Add))
                && let Some(b) = self
                    .other_const(badd, &mul.outputs[0])
                    .and_then(|t| axis_vector(&t, rank, axis, dim))
            {
                beta = b;
                chain.push(badd_i);
                tail = badd_i;
            }
        }
        if self.op(tail)?.output_shapes[0] != x_shape {
            return None;
        }
        chain.retain(|&c| c != tail);
        Some(LnMatch {
            x,
            x_shape,
            axis,
            epsilon: eps.data[0],
            gamma,
            beta,
            chain,
            tail,
        })
    }

    fn try_flash_attention(&mut self, i: usize) -> Result<()> {
        let Some(qk_op) = self.op(i) else {
            return Ok(());
        };
        if !matches!(qk_op.kind, PlannedOpKind::MatMul)
            || qk_op.input_shapes.len() != 2
            || qk_op.output_shapes.len() != 1
        {
            return Ok(());
        }
        let q_shape = qk_op.input_shapes[0].clone();
        let kt_shape = qk_op.input_shapes[1].clone();
        let qk_shape = qk_op.output_shapes[0].clone();
        if q_shape.len() != 4 || kt_shape.len() != 4 || qk_shape.len() != 4 {
            return Ok(());
        }
        let [b, h, l_q, d] = [q_shape[0], q_shape[1], q_shape[2], q_shape[3]];
        let [kb, kh, kd, l_k] = [kt_shape[0], kt_shape[1], kt_shape[2], kt_shape[3]];
        if b <= 0 || h <= 0 || l_q <= 0 || l_k <= 0 || d <= 0 || d > 64 {
            return Ok(());
        }
        if (kb, kh, kd) != (b, h, d) || qk_shape != [b, h, l_q, l_k] {
            return Ok(());
        }

        let q_name = qk_op.inputs[0].clone();
        let kt_name = qk_op.inputs[1].clone();
        let mut cur_val = qk_op.outputs[0].clone();
        let mut removed = vec![i];

        // Optional post-MatMul scale: Mul(qk, scalar) / Mul(scalar, qk) or Div(qk, scalar).
        let mut scale = 1.0f32;
        let mut saw_post_scale = false;
        if let Some((next_i, next_op)) = self.reader_kind(&cur_val)
            && next_op.output_shapes[0] == qk_shape
        {
            match &next_op.kind {
                PlannedOpKind::Elementwise(ElementwiseKind::Mul) => {
                    if let Some(c) = self.other_const(next_op, &cur_val)
                        && c.data.len() == 1
                    {
                        scale = c.data[0];
                        cur_val = next_op.outputs[0].clone();
                        removed.push(next_i);
                        saw_post_scale = true;
                    }
                }
                PlannedOpKind::Elementwise(ElementwiseKind::Div)
                    if next_op.inputs[0] == cur_val =>
                {
                    if let Some(c) = self.constant(&next_op.inputs[1])
                        && c.data.len() == 1
                        && c.data[0] != 0.0
                    {
                        scale = 1.0 / c.data[0];
                        cur_val = next_op.outputs[0].clone();
                        removed.push(next_i);
                        saw_post_scale = true;
                    }
                }
                _ => {}
            }
        }

        // Optional additive attention bias: Add(cur_val, attn_bias) or Add(attn_bias, cur_val).
        let mut bias: Option<(String, Vec<i64>)> = None;
        if let Some((next_i, next_op)) = self.reader_kind(&cur_val)
            && matches!(next_op.kind, PlannedOpKind::Elementwise(ElementwiseKind::Add))
            && next_op.output_shapes[0] == qk_shape
            && let Some(other) = Self::other_input(next_op, &cur_val).cloned()
            && let Some(other_shape) = self.known_shapes.get(&other).cloned()
            && is_broadcastable_4d(&other_shape, [b, h, l_q, l_k])
        {
            bias = Some((other, other_shape));
            cur_val = next_op.outputs[0].clone();
            removed.push(next_i);
        }

        // Preserve pre-scaled ViT attention (`Mul(Q, s) @ Mul(K, s) -> Softmax`) for `FusedMatMul`.
        if !saw_post_scale && bias.is_none() {
            let has_pre_mul = [&q_name, &kt_name].iter().any(|name| {
                self.producer
                    .get(*name)
                    .and_then(|&pi| self.op(pi))
                    .is_some_and(|pop| {
                        matches!(pop.kind, PlannedOpKind::Elementwise(ElementwiseKind::Mul))
                    })
            });
            if has_pre_mul {
                return Ok(());
            }
        }

        // Mandatory Softmax(axis = 3).
        let Some((sm_i, sm_op)) = self.reader_kind(&cur_val) else {
            return Ok(());
        };
        if !matches!(sm_op.kind, PlannedOpKind::Softmax { axis: 3 })
            || sm_op.output_shapes[0] != qk_shape
        {
            return Ok(());
        }
        cur_val = sm_op.outputs[0].clone();
        removed.push(sm_i);

        // Mandatory MatMul(sm, V).
        let Some((ctx_i, ctx_op)) = self.reader_kind(&cur_val) else {
            return Ok(());
        };
        if !matches!(ctx_op.kind, PlannedOpKind::MatMul)
            || ctx_op.inputs.len() != 2
            || ctx_op.inputs[0] != cur_val
            || ctx_op.input_shapes[1] != [b, h, l_k, d]
            || ctx_op.output_shapes[0] != [b, h, l_q, d]
        {
            return Ok(());
        }

        let ctx_name = ctx_op.name.clone();
        let ctx_out = ctx_op.outputs[0].clone();
        let ctx_out_shape = ctx_op.output_shapes[0].clone();
        let v_name = ctx_op.inputs[1].clone();
        let v_shape = ctx_op.input_shapes[1].clone();

        // Absorb K_t = Transpose(K, [0, 1, 3, 2]) when qk is its sole reader.
        let (k_name, k_shape, k_transposed) = if self.sole_reader(&kt_name) == Some(i)
            && let Some(&t_i) = self.producer.get(&kt_name)
            && let Some(t_op) = self.op(t_i)
            && matches!(t_op.kind, PlannedOpKind::Transpose { ref perm } if perm == &[0, 1, 3, 2])
            && t_op.input_shapes[0] == [b, h, l_k, d]
        {
            removed.push(t_i);
            (t_op.inputs[0].clone(), t_op.input_shapes[0].clone(), false)
        } else {
            (kt_name, kt_shape, true)
        };

        // Fold local-band bias (`Add(global_bias, Slice(local_band_table))`) into window masking.
        let mut local_window_radius = None;
        let mut neg_mask_value = 0.0f32;
        if let Some((ref bias_name, _)) = bias
            && let Some((global_name, global_shape, radius, neg_val)) =
                self.match_local_band_bias(bias_name, [b, h, l_q, l_k])
        {
            bias = Some((global_name, global_shape));
            local_window_radius = Some(radius);
            neg_mask_value = neg_val;
        }

        let mut inputs = vec![q_name, k_name, v_name];
        let mut input_shapes = vec![q_shape, k_shape, v_shape];
        let has_bias = bias.is_some();
        if let Some((bias_name, bias_shape)) = bias {
            inputs.push(bias_name);
            input_shapes.push(bias_shape);
        }

        for r in removed {
            self.ops[r] = None;
        }
        self.ops[ctx_i] = Some(PlannedOp {
            name: format!("{ctx_name}/flash_attn"),
            inputs,
            outputs: vec![ctx_out],
            input_shapes,
            output_shapes: vec![ctx_out_shape],
            kind: PlannedOpKind::FlashAttention {
                scale,
                k_transposed,
                local_window_radius,
                neg_mask_value,
                has_bias,
            },
        });
        self.index();
        Ok(())
    }

    fn match_local_band_bias(
        &mut self,
        bias_name: &str,
        target: [i64; 4],
    ) -> Option<(String, Vec<i64>, usize, f32)> {
        let add_i = *self.producer.get(bias_name)?;
        let add_op = self.op(add_i)?;
        if !matches!(add_op.kind, PlannedOpKind::Elementwise(ElementwiseKind::Add))
            || add_op.inputs.len() != 2
        {
            return None;
        }
        let pairs = [
            (add_op.inputs[0].clone(), add_op.inputs[1].clone()),
            (add_op.inputs[1].clone(), add_op.inputs[0].clone()),
        ];
        for (global_cand, slice_cand) in pairs {
            let Some(global_shape) = self.known_shapes.get(&global_cand).cloned() else {
                continue;
            };
            if !is_broadcastable_4d(&global_shape, target) {
                continue;
            }
            if let Some((radius, neg_val)) = self.match_sliced_band_table(&slice_cand, target) {
                return Some((global_cand, global_shape, radius, neg_val));
            }
        }
        None
    }

    fn match_sliced_band_table(
        &mut self,
        slice_out: &str,
        target: [i64; 4],
    ) -> Option<(usize, f32)> {
        let mut cur = slice_out.to_owned();
        let mut saw_slice = false;
        for _ in 0..4 {
            let Some(&pi) = self.producer.get(&cur) else {
                break;
            };
            let Some(pop) = self.op(pi) else {
                return None;
            };
            let PlannedOpKind::Slice {
                axes,
                starts,
                ends,
                steps,
            } = &pop.kind
            else {
                return None;
            };
            if pop.inputs.len() != 1
                || steps.iter().any(|&s| s != 1)
                || starts.iter().any(|&s| s != 0)
                || axes.iter().any(|&a| a != 2 && a != 3)
            {
                return None;
            }
            for (&ax, &end) in axes.iter().zip(ends.iter()) {
                if end < target[ax] {
                    return None;
                }
            }
            saw_slice = true;
            cur = pop.inputs[0].clone();
        }
        if !saw_slice {
            return None;
        }
        let slice_shape = self.known_shapes.get(slice_out)?;
        if slice_shape != &[1, 1, target[2], target[3]] {
            return None;
        }
        if let Some(&cached) = self.verified_band_tables.get(&cur) {
            return cached;
        }
        let verified = self
            .constant(&cur)
            .and_then(|t| detect_symmetric_band_table(&t, target[2] as usize, target[3] as usize));
        self.verified_band_tables.insert(cur, verified);
        verified
    }

    fn prune_dead_ops(&mut self) {
        let mut live: HashSet<String> = self.outputs.iter().cloned().collect();
        for i in (0..self.ops.len()).rev() {
            let Some(op) = self.ops[i].as_ref() else {
                continue;
            };
            let any_live_out = op.outputs.iter().any(|out| live.contains(out));
            if !any_live_out {
                self.ops[i] = None;
            } else {
                for inp in &op.inputs {
                    live.insert(inp.clone());
                }
            }
        }
        self.constants.retain(|name, _| live.contains(name));
        self.constants_f16.retain(|name, _| live.contains(name));
        self.index();
    }

    fn start_mm(&self, i: usize) -> Option<Mm> {
        let op = self.op(i)?;
        let shape_n = |b: &[i64], trans_b: bool| -> Option<usize> {
            let r = b.len();
            if r < 2 {
                return None;
            }
            Some(if trans_b { b[r - 2] } else { b[r - 1] } as usize)
        };
        let (alpha, trans_b, bias) = match &op.kind {
            PlannedOpKind::MatMul => {
                if op.input_shapes[0].len() < 2 || op.input_shapes[1].len() < 2 {
                    return None;
                }
                (1.0, false, None)
            }
            PlannedOpKind::Gemm {
                alpha,
                beta,
                trans_a: false,
                trans_b,
            } => {
                let n = shape_n(&op.input_shapes[1], *trans_b)?;
                let bias = match op.inputs.get(2) {
                    None => None,
                    Some(c) => {
                        let c = self.constant(c)?;
                        let last = c.shape.last().copied().unwrap_or(1);
                        let per_col = c.data.len() == n && last == n;
                        if c.data.len() == 1 {
                            Some(vec![beta * c.data[0]; n])
                        } else if per_col {
                            Some(c.data.iter().map(|v| beta * v).collect())
                        } else {
                            return None;
                        }
                    }
                };
                (*alpha, *trans_b, bias)
            }
            _ => return None,
        };
        let n = shape_n(&op.input_shapes[1], trans_b)?;
        Some(Mm {
            a: op.inputs[0].clone(),
            b: op.inputs[1].clone(),
            a_shape: op.input_shapes[0].clone(),
            b_shape: op.input_shapes[1].clone(),
            alpha,
            trans_b,
            n,
            bias,
            residual: None,
            act: Activation::None,
            out: op.outputs[0].clone(),
            out_shape: op.output_shapes[0].clone(),
            slot: i,
        })
    }

    fn try_matmul(&mut self, i: usize) -> Result<()> {
        let Some(mut mm) = self.start_mm(i) else {
            return Ok(());
        };
        let mut removed = Vec::new();
        for which in [0, 1] {
            let v = if which == 0 { &mm.a } else { &mm.b };
            let Some(&p) = self.producer.get(v) else {
                continue;
            };
            let Some(op) = self.op(p) else { continue };
            if !matches!(op.kind, PlannedOpKind::Elementwise(ElementwiseKind::Mul))
                || self.sole_reader(v) != Some(i)
            {
                continue;
            }
            let (x, s) = match op.inputs.as_slice() {
                [x, s] | [s, x] if self.constant(s).is_some_and(|t| t.data.len() == 1) => {
                    (x.clone(), self.constant(s).unwrap().data[0])
                }
                _ => continue,
            };
            let x_shape = op.input_shapes[op.inputs.iter().position(|n| *n == x).unwrap()].clone();
            if x_shape != op.output_shapes[0] {
                continue;
            }
            mm.alpha *= s;
            if which == 0 {
                mm.a = x;
                mm.a_shape = x_shape;
            } else {
                mm.b = x;
                mm.b_shape = x_shape;
            }
            removed.push(p);
        }
        while let Some(step) = self.absorb_step(&mut mm)? {
            removed.extend(step);
        }
        if removed.is_empty() {
            return Ok(());
        }
        self.emit(i, mm, &removed)
    }

    fn absorb_step(&mut self, mm: &mut Mm) -> Result<Option<Vec<usize>>> {
        let plain = mm.act == Activation::None && mm.residual.is_none();
        if plain && let Some(gelu) = self.match_gelu(&mm.out, &mm.out_shape) {
            let last = *gelu.last().unwrap();
            let op = self.op(last).unwrap();
            mm.out = op.outputs[0].clone();
            mm.out_shape = op.output_shapes[0].clone();
            mm.act = Activation::Gelu;
            mm.slot = last;
            return Ok(Some(gelu));
        }
        let Some(mut r) = self.sole_reader(&mm.out) else {
            return Ok(None);
        };
        let mut through = Vec::new();
        let mut value = mm.out.clone();
        let mut value_shape = mm.out_shape.clone();
        if let Some(op) = self.op(r)
            && matches!(op.kind, PlannedOpKind::Reshape { .. })
        {
            value = op.outputs[0].clone();
            value_shape = op.output_shapes[0].clone();
            through.push(r);
            match self.sole_reader(&value) {
                Some(next) => r = next,
                None => return Ok(None),
            }
        }
        let (action, out, out_shape) = {
            let op = self.op(r).unwrap();
            let action = match &op.kind {
                PlannedOpKind::Unary(UnaryKind::Relu) if plain && through.is_empty() => Next::Relu,
                PlannedOpKind::Elementwise(ElementwiseKind::Mul) => {
                    match self.other_const(op, &value) {
                        Some(c) => Next::ConstMul(c),
                        None => return Ok(None),
                    }
                }
                PlannedOpKind::Elementwise(ElementwiseKind::Add) => {
                    match self.other_const(op, &value) {
                        Some(c) => Next::ConstAdd(c),
                        None => match Self::other_input(op, &value) {
                            Some(o)
                                if op.input_shapes.iter().all(|s| *s == op.output_shapes[0]) =>
                            {
                                Next::Residual(o.clone())
                            }
                            _ => return Ok(None),
                        },
                    }
                }
                PlannedOpKind::Split { axis, sizes }
                    if plain && through.is_empty() && *axis + 1 == op.input_shapes[0].len() =>
                {
                    Next::Split(sizes.clone())
                }
                _ => return Ok(None),
            };
            (action, op.outputs[0].clone(), op.output_shapes[0].clone())
        };
        match action {
            Next::Relu => mm.act = Activation::Relu,
            Next::ConstMul(c) | Next::ConstAdd(c) if !plain => {
                let _ = c;
                return Ok(None);
            }
            Next::ConstMul(c) => {
                let Some(col) = self.column_values(&c, &value_shape, &out_shape, mm.n) else {
                    return Ok(None);
                };
                if c.data.len() == 1 {
                    mm.alpha *= col[0];
                } else if !self.scale_columns(mm, &col)? {
                    return Ok(None);
                }
                if let Some(b) = &mut mm.bias {
                    b.iter_mut().zip(&col).for_each(|(b, s)| *b *= s);
                }
            }
            Next::ConstAdd(c) => {
                let Some(col) = self.column_values(&c, &value_shape, &out_shape, mm.n) else {
                    return Ok(None);
                };
                let b = mm.bias.get_or_insert_with(|| vec![0.0; mm.n]);
                b.iter_mut().zip(&col).for_each(|(b, c)| *b += c);
            }
            Next::Residual(other) => {
                if mm.residual.is_some() {
                    return Ok(None);
                }
                mm.residual = Some((other, out_shape.clone()));
            }
            Next::Split(sizes) => return self.absorb_split_biases(mm, r, sizes),
        }
        mm.out = out;
        mm.out_shape = out_shape;
        mm.slot = r;
        through.push(r);
        Ok(Some(through))
    }

    fn column_values(
        &self,
        c: &Tensor,
        value_shape: &[i64],
        out_shape: &[i64],
        n: usize,
    ) -> Option<Vec<f32>> {
        if value_shape != out_shape || value_shape.last() != Some(&(n as i64)) {
            return None;
        }
        if c.data.len() == 1 {
            return Some(vec![c.data[0]; n]);
        }
        let rank = value_shape.len();
        axis_vector(c, rank, rank - 1, n)
    }

    fn scale_columns(&mut self, mm: &mut Mm, col: &[f32]) -> Result<bool> {
        let Some(w) = self.constant(&mm.b).map(Cow::into_owned) else {
            return Ok(false);
        };
        if w.shape.len() != 2 {
            return Ok(false);
        }
        let (rows, cols) = (w.shape[0], w.shape[1]);
        let shape = w.shape;
        let mut data = w.data;
        for r in 0..rows {
            for c in 0..cols {
                data[r * cols + c] *= if mm.trans_b { col[r] } else { col[c] };
            }
        }
        let old_b = mm.b.clone();
        mm.b = self.add_constant(&old_b, shape, data)?;
        let other_readers =
            self.readers.get(&old_b).is_some_and(|r| r.len() > 1) || mm.a == old_b;
        if let Some((f16_shape, bits)) = self.constants_f16.remove(&old_b)
            && other_readers
        {
            self.constants
                .insert(old_b, widen_f16_tensor(&f16_shape, &bits)?);
        }
        Ok(true)
    }

    fn absorb_split_biases(
        &mut self,
        mm: &mut Mm,
        split_i: usize,
        sizes: Vec<i64>,
    ) -> Result<Option<Vec<usize>>> {
        let split = self.op(split_i).unwrap();
        let rank = split.input_shapes[0].len();
        let mut bias = Vec::with_capacity(mm.n);
        let mut adds = Vec::new();
        for (piece, &size) in split.outputs.iter().zip(&sizes) {
            let Some((ai, add)) = self.reader_kind(piece) else {
                return Ok(None);
            };
            if !matches!(add.kind, PlannedOpKind::Elementwise(ElementwiseKind::Add)) {
                return Ok(None);
            }
            let Some(v) = self
                .other_const(add, piece)
                .and_then(|c| axis_vector(&c, rank, rank - 1, size as usize))
            else {
                return Ok(None);
            };
            if add.output_shapes[0] != split.output_shapes[adds.len()] {
                return Ok(None);
            }
            bias.extend(v);
            adds.push((ai, add.outputs[0].clone()));
        }
        if bias.len() != mm.n {
            return Ok(None);
        }
        let b = mm.bias.get_or_insert_with(|| vec![0.0; mm.n]);
        b.iter_mut().zip(&bias).for_each(|(b, c)| *b += c);
        let split = self.ops[split_i].as_mut().unwrap();
        for (k, (_, out)) in adds.iter().enumerate() {
            split.outputs[k] = out.clone();
        }
        let removed: Vec<usize> = adds.iter().map(|(ai, _)| *ai).collect();
        for &ai in &removed {
            self.ops[ai] = None;
        }
        self.index();
        Ok(Some(removed))
    }

    fn match_gelu(&self, y: &str, y_shape: &[i64]) -> Option<Vec<usize>> {
        if self.outputs.contains(y) {
            return None;
        }
        let readers = self.readers.get(y)?;
        if readers.len() != 2 {
            return None;
        }
        let near = |a: f32, b: f32| (a - b).abs() < 1e-4 * b.abs().max(1.0);
        let is_scale_in = |i: usize| -> bool {
            let Some(op) = self.op(i) else { return false };
            let Some(c) = self.other_const(op, y) else {
                return false;
            };
            if c.data.len() != 1 || op.inputs[0] != y {
                return false;
            }
            match op.kind {
                PlannedOpKind::Elementwise(ElementwiseKind::Div) => {
                    near(c.data[0], std::f32::consts::SQRT_2)
                }
                PlannedOpKind::Elementwise(ElementwiseKind::Mul) => {
                    near(c.data[0], std::f32::consts::FRAC_1_SQRT_2)
                }
                _ => false,
            }
        };
        let (scale_i, mul_i) = match readers.as_slice() {
            [p, q] if is_scale_in(*p) => (*p, *q),
            [p, q] if is_scale_in(*q) => (*q, *p),
            _ => return None,
        };
        let (erf_i, erf) = self.reader_kind(&self.op(scale_i)?.outputs[0])?;
        if !matches!(erf.kind, PlannedOpKind::Unary(UnaryKind::Erf)) {
            return None;
        }
        let (one_i, one) = self.reader_kind(&erf.outputs[0])?;
        let c = self.other_const(one, &erf.outputs[0])?;
        if !matches!(one.kind, PlannedOpKind::Elementwise(ElementwiseKind::Add))
            || c.data.len() != 1
            || !near(c.data[0], 1.0)
        {
            return None;
        }
        let mul = self.op(mul_i)?;
        if !matches!(mul.kind, PlannedOpKind::Elementwise(ElementwiseKind::Mul))
            || self.sole_reader(&one.outputs[0]) != Some(mul_i)
            || Self::other_input(mul, y) != Some(&one.outputs[0])
        {
            return None;
        }
        let (half_i, half) = self.reader_kind(&mul.outputs[0])?;
        let c = self.other_const(half, &mul.outputs[0])?;
        if !matches!(half.kind, PlannedOpKind::Elementwise(ElementwiseKind::Mul))
            || c.data.len() != 1
            || !near(c.data[0], 0.5)
            || half.output_shapes[0] != y_shape
        {
            return None;
        }
        Some(vec![scale_i, erf_i, one_i, mul_i, half_i])
    }

    fn emit(&mut self, i: usize, mm: Mm, removed: &[usize]) -> Result<()> {
        let name = self.op(i).unwrap().name.clone();
        let mut inputs = vec![mm.a.clone(), mm.b.clone()];
        let mut input_shapes = vec![mm.a_shape.clone(), mm.b_shape.clone()];
        let has_bias = mm.bias.is_some();
        if let Some(bias) = mm.bias {
            let b = self.add_constant(&format!("{}__bias", mm.out), vec![mm.n], bias)?;
            inputs.push(b);
            input_shapes.push(vec![mm.n as i64]);
        }
        let has_residual = mm.residual.is_some();
        if let Some((r, shape)) = mm.residual {
            inputs.push(r);
            input_shapes.push(shape);
        }
        for &r in removed {
            self.ops[r] = None;
        }
        self.ops[i] = None;
        self.ops[mm.slot] = Some(PlannedOp {
            name: format!("{name}/fused"),
            inputs,
            outputs: vec![mm.out],
            input_shapes,
            output_shapes: vec![mm.out_shape.clone()],
            kind: PlannedOpKind::FusedMatMul {
                alpha: mm.alpha,
                trans_b: mm.trans_b,
                has_bias,
                has_residual,
                act: mm.act,
                out_shape: mm.out_shape.iter().map(|&d| d as usize).collect(),
            },
        });
        self.index();
        Ok(())
    }
}

enum Next {
    Relu,
    ConstMul(Tensor),
    ConstAdd(Tensor),
    Residual(String),
    Split(Vec<i64>),
}

struct LnMatch {
    x: String,
    x_shape: Vec<i64>,
    axis: usize,
    epsilon: f32,
    gamma: Vec<f32>,
    beta: Vec<f32>,
    chain: Vec<usize>,
    tail: usize,
}

fn axis_vector(t: &Tensor, rank: usize, axis: usize, dim: usize) -> Option<Vec<f32>> {
    if t.shape.len() > rank || t.data.len() != dim {
        return None;
    }
    let pad = rank - t.shape.len();
    let ok = (0..rank).all(|d| {
        let size = if d < pad { 1 } else { t.shape[d - pad] };
        if d == axis { size == dim } else { size == 1 }
    });
    ok.then(|| t.data.clone())
}

fn is_broadcastable_4d(shape: &[i64], target: [i64; 4]) -> bool {
    if shape.len() > 4 {
        return false;
    }
    let pad = 4 - shape.len();
    for (idx, &dim) in shape.iter().enumerate() {
        if dim <= 0 {
            return false;
        }
        let target_dim = target[pad + idx];
        if dim != 1 && dim != target_dim {
            return false;
        }
    }
    true
}

fn detect_symmetric_band_table(table: &Tensor, min_q: usize, min_k: usize) -> Option<(usize, f32)> {
    if table.shape.len() != 4 || table.shape[0] != 1 || table.shape[1] != 1 {
        return None;
    }
    let h_t = table.shape[2];
    let w_t = table.shape[3];
    if h_t < min_q || w_t < min_k || h_t == 0 || w_t == 0 || table.data[0] != 0.0 {
        return None;
    }
    let first_nonzero = (0..w_t).find(|&k| table.data[k] != 0.0)?;
    let radius = first_nonzero.checked_sub(1)?;
    let neg_val = table.data[first_nonzero];
    if !neg_val.is_finite() || neg_val >= -1e3 {
        return None;
    }
    for q in 0..h_t {
        let row = &table.data[q * w_t..(q + 1) * w_t];
        for (k, &val) in row.iter().enumerate() {
            let expected = if q.abs_diff(k) <= radius { 0.0 } else { neg_val };
            if (val - expected).abs() > 1e-3 {
                return None;
            }
        }
    }
    Some((radius, neg_val))
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};

    use super::fuse_transformer_ops;
    use crate::vision::onnx::graph::PreparedGraph;
    use crate::vision::onnx::types::{ElementwiseKind, PlannedOp, PlannedOpKind, UnaryKind};
    use crate::vision::ops::test_util::{assert_gpu_matches_cpu_with, coop_gemm_active, values};
    use crate::vision::reference::Tensor;

    struct B {
        ops: Vec<PlannedOp>,
        shapes: BTreeMap<String, Vec<i64>>,
        consts: HashMap<String, Tensor>,
    }

    impl B {
        fn new(x: &[usize]) -> Self {
            let mut shapes = BTreeMap::new();
            shapes.insert("x".into(), x.iter().map(|&d| d as i64).collect());
            Self {
                ops: vec![],
                shapes,
                consts: HashMap::new(),
            }
        }
        fn c(&mut self, name: &str, shape: &[usize], data: Vec<f32>) -> String {
            self.shapes
                .insert(name.into(), shape.iter().map(|&d| d as i64).collect());
            self.consts
                .insert(name.into(), Tensor::new(shape.to_vec(), data).unwrap());
            name.into()
        }
        fn op(
            &mut self,
            kind: PlannedOpKind,
            ins: &[&str],
            out: &str,
            out_shape: &[usize],
        ) -> String {
            let os: Vec<i64> = out_shape.iter().map(|&d| d as i64).collect();
            self.shapes.insert(out.into(), os.clone());
            self.ops.push(PlannedOp {
                name: out.into(),
                inputs: ins.iter().map(|s| s.to_string()).collect(),
                outputs: vec![out.into()],
                input_shapes: ins.iter().map(|s| self.shapes[*s].clone()).collect(),
                output_shapes: vec![os],
                kind,
            });
            out.into()
        }
        fn graph(self, out: &str) -> PreparedGraph {
            PreparedGraph {
                inputs: vec!["x".into()],
                outputs: vec![out.into()],
                known_shapes: self.shapes,
                planned_ops: self.ops,
                constants: self.consts,
                constants_f16: HashMap::new(),
                constants_quant: HashMap::new(),
                host_gathers: Vec::new(),
            }
        }
    }

    fn ew(k: ElementwiseKind) -> PlannedOpKind {
        PlannedOpKind::Elementwise(k)
    }

    fn reduce_mean(axis: usize) -> PlannedOpKind {
        PlannedOpKind::ReduceSum {
            axis,
            keepdims: true,
            mean: true,
        }
    }

    fn vit_block(t: usize, d: usize, h: usize) -> PreparedGraph {
        let hd = d / h;
        let mut b = B::new(&[1, t, d]);
        let ln = |b: &mut B, x: &str, p: &str| -> String {
            let m = b.op(reduce_mean(2), &[x], &format!("{p}m"), &[1, t, 1]);
            let s = b.op(
                ew(ElementwiseKind::Sub),
                &[x, &m],
                &format!("{p}s"),
                &[1, t, d],
            );
            let q = b.op(
                PlannedOpKind::Unary(UnaryKind::Pow { exponent: 2.0 }),
                &[&s],
                &format!("{p}q"),
                &[1, t, d],
            );
            let v = b.op(reduce_mean(2), &[&q], &format!("{p}v"), &[1, t, 1]);
            let e = b.c(&format!("{p}eps"), &[], vec![1e-6]);
            let ve = b.op(
                ew(ElementwiseKind::Add),
                &[&v, &e],
                &format!("{p}ve"),
                &[1, t, 1],
            );
            let sd = b.op(
                PlannedOpKind::Unary(UnaryKind::Sqrt),
                &[&ve],
                &format!("{p}sd"),
                &[1, t, 1],
            );
            let n = b.op(
                ew(ElementwiseKind::Div),
                &[&s, &sd],
                &format!("{p}n"),
                &[1, t, d],
            );
            let g = b.c(&format!("{p}g"), &[d], values(d, 21));
            let ng = b.op(
                ew(ElementwiseKind::Mul),
                &[&n, &g],
                &format!("{p}ng"),
                &[1, t, d],
            );
            let be = b.c(&format!("{p}be"), &[d], values(d, 22));
            b.op(
                ew(ElementwiseKind::Add),
                &[&ng, &be],
                &format!("{p}out"),
                &[1, t, d],
            )
        };
        let x1 = ln(&mut b, "x", "ln1");
        let wqkv = b.c("wqkv", &[d, 3 * d], values(d * 3 * d, 31));
        let qkv = b.op(PlannedOpKind::MatMul, &[&x1, &wqkv], "qkv", &[1, t, 3 * d]);
        b.shapes.insert("q0".into(), vec![1, t as i64, d as i64]);
        b.shapes.insert("k0".into(), vec![1, t as i64, d as i64]);
        b.shapes.insert("v0".into(), vec![1, t as i64, d as i64]);
        b.ops.push(PlannedOp {
            name: "split".into(),
            inputs: vec![qkv.clone()],
            outputs: vec!["q0".into(), "k0".into(), "v0".into()],
            input_shapes: vec![vec![1, t as i64, 3 * d as i64]],
            output_shapes: vec![vec![1, t as i64, d as i64]; 3],
            kind: PlannedOpKind::Split {
                axis: 2,
                sizes: vec![d as i64; 3],
            },
        });
        let mut qkvs = vec![];
        for (i, n) in ["q0", "k0", "v0"].iter().enumerate() {
            let bias = b.c(&format!("{n}b"), &[d], values(d, 40 + i as u32));
            let a = b.op(
                ew(ElementwiseKind::Add),
                &[&bias, n],
                &format!("{n}a"),
                &[1, t, d],
            );
            let r = b.op(
                PlannedOpKind::Reshape {
                    target: vec![1, t as i64, h as i64, hd as i64],
                },
                &[&a],
                &format!("{n}r"),
                &[1, t, h, hd],
            );
            let perm = if i == 1 {
                vec![0, 2, 3, 1]
            } else {
                vec![0, 2, 1, 3]
            };
            let os = if i == 1 {
                vec![1, h, hd, t]
            } else {
                vec![1, h, t, hd]
            };
            qkvs.push(b.op(
                PlannedOpKind::Transpose { perm },
                &[&r],
                &format!("{n}t"),
                &os,
            ));
        }
        let s = b.c("scale", &[], vec![(hd as f32).powf(-0.25)]);
        let qs = b.op(
            ew(ElementwiseKind::Mul),
            &[&qkvs[0], &s],
            "qs",
            &[1, h, t, hd],
        );
        let ks = b.op(
            ew(ElementwiseKind::Mul),
            &[&qkvs[1], &s],
            "ks",
            &[1, h, hd, t],
        );
        let att = b.op(PlannedOpKind::MatMul, &[&qs, &ks], "att", &[1, h, t, t]);
        let sm = b.op(
            PlannedOpKind::Softmax { axis: 3 },
            &[&att],
            "sm",
            &[1, h, t, t],
        );
        let av = b.op(
            PlannedOpKind::MatMul,
            &[&sm, &qkvs[2]],
            "av",
            &[1, h, t, hd],
        );
        let at = b.op(
            PlannedOpKind::Transpose {
                perm: vec![0, 2, 1, 3],
            },
            &[&av],
            "at",
            &[1, t, h, hd],
        );
        let a2 = b.op(
            PlannedOpKind::Reshape {
                target: vec![t as i64, d as i64],
            },
            &[&at],
            "a2",
            &[t, d],
        );
        let gemm = |b: &mut B, x: &str, k: usize, n: usize, p: &str| -> String {
            let w = b.c(&format!("{p}w"), &[k, n], values(k * n, 50 + n as u32));
            let c = b.c(&format!("{p}c"), &[n], values(n, 60 + n as u32));
            b.op(
                PlannedOpKind::Gemm {
                    alpha: 1.0,
                    beta: 1.0,
                    trans_a: false,
                    trans_b: false,
                },
                &[x, &w, &c],
                &format!("{p}y"),
                &[t, n],
            )
        };
        let o = gemm(&mut b, &a2, d, d, "proj");
        let o3 = b.op(
            PlannedOpKind::Reshape {
                target: vec![1, t as i64, d as i64],
            },
            &[&o],
            "o3",
            &[1, t, d],
        );
        let l1 = b.c("ls1", &[d], values(d, 70));
        let ol = b.op(ew(ElementwiseKind::Mul), &[&o3, &l1], "ol", &[1, t, d]);
        let r1 = b.op(ew(ElementwiseKind::Add), &[&ol, "x"], "r1", &[1, t, d]);
        let x2 = ln(&mut b, &r1, "ln2");
        let x2f = b.op(
            PlannedOpKind::Reshape {
                target: vec![t as i64, d as i64],
            },
            &[&x2],
            "x2f",
            &[t, d],
        );
        let f1 = gemm(&mut b, &x2f, d, 4 * d, "fc1");
        let k2 = b.c("sqrt2", &[], vec![std::f32::consts::SQRT_2]);
        let g1 = b.op(ew(ElementwiseKind::Div), &[&f1, &k2], "g1", &[t, 4 * d]);
        let g2 = b.op(
            PlannedOpKind::Unary(UnaryKind::Erf),
            &[&g1],
            "g2",
            &[t, 4 * d],
        );
        let one = b.c("one", &[], vec![1.0]);
        let g3 = b.op(ew(ElementwiseKind::Add), &[&g2, &one], "g3", &[t, 4 * d]);
        let g4 = b.op(ew(ElementwiseKind::Mul), &[&f1, &g3], "g4", &[t, 4 * d]);
        let half = b.c("half", &[], vec![0.5]);
        let g5 = b.op(ew(ElementwiseKind::Mul), &[&g4, &half], "g5", &[t, 4 * d]);
        let f2 = gemm(&mut b, &g5, 4 * d, d, "fc2");
        let f3 = b.op(
            PlannedOpKind::Reshape {
                target: vec![1, t as i64, d as i64],
            },
            &[&f2],
            "f3",
            &[1, t, d],
        );
        let l2 = b.c("ls2", &[d], values(d, 71));
        let fl = b.op(ew(ElementwiseKind::Mul), &[&f3, &l2], "fl", &[1, t, d]);
        b.op(ew(ElementwiseKind::Add), &[&fl, &r1], "out", &[1, t, d]);
        b.graph("out")
    }

    fn count(g: &PreparedGraph, label: &str) -> usize {
        g.planned_ops
            .iter()
            .filter(|o| o.kind.label() == label)
            .count()
    }

    #[test]
    fn vit_block_fuses_and_matches_unfused_reference() {
        let (t, d, h) = (37, 64, 4);
        let plain = vit_block(t, d, h);
        let input = Tensor::new(vec![1, t, d], values(t * d, 3)).unwrap();
        let want = plain.run_cpu(&input).unwrap()["out"].clone();

        let mut fused = vit_block(t, d, h);
        fused.planned_ops = fuse_transformer_ops(
            std::mem::take(&mut fused.planned_ops),
            &fused.outputs.clone(),
            &mut fused.known_shapes,
            &mut fused.constants,
            &mut fused.constants_f16,
        )
        .unwrap();
        assert_eq!(count(&fused, "LayerNorm"), 2);
        assert_eq!(count(&fused, "FusedMatMul"), 5);
        for gone in [
            "Erf",
            "Pow",
            "Sqrt",
            "Add",
            "Mul",
            "Div",
            "Sub",
            "ReduceSum",
        ] {
            assert_eq!(count(&fused, gone), 0, "{gone} left after fusion");
        }
        let got = fused.run_cpu(&input).unwrap()["out"].clone();
        let worst = want
            .data
            .iter()
            .zip(&got.data)
            .map(|(a, b)| (a - b).abs() / (1.0 + a.abs()))
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "fused CPU differs from unfused: {worst}");
        // The tensor-core path rounds every GEMM operand to f16 and this block chains seven GEMMs.
        let tol = if coop_gemm_active() { 2e-2 } else { 1e-4 };
        assert_gpu_matches_cpu_with(&fused, input, tol);
    }

    #[test]
    fn scale_columns_widens_f16_weight_and_removes_stale_f16_entry() {
        use crate::vision::ops::test_util::{values_f16, values_f16_bits};

        let (m, k, n) = (4usize, 16usize, 8usize);
        let mut graph = PreparedGraph {
            inputs: vec!["x".into()],
            outputs: vec!["y".into()],
            known_shapes: BTreeMap::from([
                ("x".into(), vec![m as i64, k as i64]),
                ("w".into(), vec![k as i64, n as i64]),
                ("mm".into(), vec![m as i64, n as i64]),
                ("col_scale".into(), vec![n as i64]),
                ("y".into(), vec![m as i64, n as i64]),
            ]),
            planned_ops: vec![
                PlannedOp {
                    name: "mm".into(),
                    inputs: vec!["x".into(), "w".into()],
                    outputs: vec!["mm".into()],
                    input_shapes: vec![vec![m as i64, k as i64], vec![k as i64, n as i64]],
                    output_shapes: vec![vec![m as i64, n as i64]],
                    kind: PlannedOpKind::MatMul,
                },
                PlannedOp {
                    name: "mul".into(),
                    inputs: vec!["mm".into(), "col_scale".into()],
                    outputs: vec!["y".into()],
                    input_shapes: vec![vec![m as i64, n as i64], vec![n as i64]],
                    output_shapes: vec![vec![m as i64, n as i64]],
                    kind: PlannedOpKind::Elementwise(ElementwiseKind::Mul),
                },
            ],
            constants: HashMap::from([(
                "col_scale".into(),
                Tensor::new(vec![n], values(n, 77)).unwrap(),
            )]),
            constants_f16: HashMap::from([("w".into(), (vec![k, n], values_f16_bits(k * n, 31)))]),
            constants_quant: HashMap::new(),
            host_gathers: Vec::new(),
        };

        let input = Tensor::new(vec![m, k], values_f16(m * k, 5)).unwrap();
        let want = graph.run_cpu(&input).unwrap()["y"].clone();

        graph.planned_ops = fuse_transformer_ops(
            std::mem::take(&mut graph.planned_ops),
            &graph.outputs.clone(),
            &mut graph.known_shapes,
            &mut graph.constants,
            &mut graph.constants_f16,
        )
        .unwrap();

        assert!(
            !graph.constants_f16.contains_key("w"),
            "stale F16 entry `w` must be removed after scale_columns"
        );
        assert_eq!(count(&graph, "FusedMatMul"), 1);
        let fused_w = &graph.planned_ops[0].inputs[1];
        assert!(
            graph.constants.contains_key(fused_w),
            "widened scaled weight `{fused_w}` must live in F32 constants"
        );
        let got = graph.run_cpu(&input).unwrap()["y"].clone();
        let worst = want
            .data
            .iter()
            .zip(&got.data)
            .map(|(a, b)| (a - b).abs() / (1.0 + a.abs()))
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-5, "CPU parity mismatch: {worst}");
        let tol = if coop_gemm_active() { 2e-2 } else { 1e-4 };
        assert_gpu_matches_cpu_with(&graph, input, tol);
    }

    #[test]
    fn modernbert_attention_fuses_folds_local_band_prunes_dead_ops_and_matches_cpu() {
        use crate::vision::ops::test_util::assert_gpu_matches_cpu_named;

        let (bsz, h, seq, d) = (2usize, 4usize, 40usize, 64usize);
        let max_seq = 96usize;
        let radius = 16usize;
        let mut band_data = Vec::with_capacity(max_seq * max_seq);
        for q in 0..max_seq {
            for k in 0..max_seq {
                band_data.push(if q.abs_diff(k) <= radius { 0.0 } else { -10000.0 });
            }
        }

        let mut b = B::new(&[bsz, h, seq, d]);
        b.shapes.insert(
            "k_in".into(),
            vec![bsz as i64, h as i64, seq as i64, d as i64],
        );
        b.shapes.insert(
            "v_in".into(),
            vec![bsz as i64, h as i64, seq as i64, d as i64],
        );
        b.shapes
            .insert("global_bias".into(), vec![bsz as i64, 1, 1, seq as i64]);

        let table = b.c("local_band_table", &[1, 1, max_seq, max_seq], band_data);
        let s1 = b.op(
            PlannedOpKind::Slice {
                axes: vec![2],
                starts: vec![0],
                ends: vec![seq as i64],
                steps: vec![1],
            },
            &[&table],
            "local_band_s1",
            &[1, 1, seq, max_seq],
        );
        let s2 = b.op(
            PlannedOpKind::Slice {
                axes: vec![3],
                starts: vec![0],
                ends: vec![seq as i64],
                steps: vec![1],
            },
            &[&s1],
            "local_band_ll",
            &[1, 1, seq, seq],
        );
        let local_bias = b.op(
            ew(ElementwiseKind::Add),
            &["global_bias", &s2],
            "local_attn_bias",
            &[bsz, 1, seq, seq],
        );
        let scale0 = b.c("scale0", &[], vec![0.125]);
        let kt0 = b.op(
            PlannedOpKind::Transpose {
                perm: vec![0, 1, 3, 2],
            },
            &["k_in"],
            "kt0",
            &[bsz, h, d, seq],
        );
        let qk0 = b.op(PlannedOpKind::MatMul, &["x", &kt0], "qk0", &[bsz, h, seq, seq]);
        let qk_sc0 = b.op(
            ew(ElementwiseKind::Mul),
            &[&qk0, &scale0],
            "qk_sc0",
            &[bsz, h, seq, seq],
        );
        let qk_m0 = b.op(
            ew(ElementwiseKind::Add),
            &[&qk_sc0, &local_bias],
            "qk_m0",
            &[bsz, h, seq, seq],
        );
        let sm0 = b.op(
            PlannedOpKind::Softmax { axis: 3 },
            &[&qk_m0],
            "sm0",
            &[bsz, h, seq, seq],
        );
        let ctx0 = b.op(
            PlannedOpKind::MatMul,
            &[&sm0, "v_in"],
            "ctx0",
            &[bsz, h, seq, d],
        );

        // Second layer consumes `local_attn_bias` with reversed Add operands and shares `kt1` externally.
        let scale1 = b.c("scale1", &[], vec![0.125]);
        let kt1 = b.op(
            PlannedOpKind::Transpose {
                perm: vec![0, 1, 3, 2],
            },
            &["k_in"],
            "kt1",
            &[bsz, h, d, seq],
        );
        let qk1 = b.op(
            PlannedOpKind::MatMul,
            &[&ctx0, &kt1],
            "qk1",
            &[bsz, h, seq, seq],
        );
        let qk_sc1 = b.op(
            ew(ElementwiseKind::Mul),
            &[&scale1, &qk1],
            "qk_sc1",
            &[bsz, h, seq, seq],
        );
        let qk_m1 = b.op(
            ew(ElementwiseKind::Add),
            &[&local_bias, &qk_sc1],
            "qk_m1",
            &[bsz, h, seq, seq],
        );
        let sm1 = b.op(
            PlannedOpKind::Softmax { axis: 3 },
            &[&qk_m1],
            "sm1",
            &[bsz, h, seq, seq],
        );
        let _out = b.op(
            PlannedOpKind::MatMul,
            &[&sm1, "v_in"],
            "out",
            &[bsz, h, seq, d],
        );

        let mut plain = b.graph("out");
        plain.inputs = vec![
            "x".into(),
            "k_in".into(),
            "v_in".into(),
            "global_bias".into(),
        ];

        let runtime_inputs = HashMap::from([
            (
                "x".into(),
                Tensor::new(vec![bsz, h, seq, d], values(bsz * h * seq * d, 3)).unwrap(),
            ),
            (
                "k_in".into(),
                Tensor::new(vec![bsz, h, seq, d], values(bsz * h * seq * d, 19)).unwrap(),
            ),
            (
                "v_in".into(),
                Tensor::new(vec![bsz, h, seq, d], values(bsz * h * seq * d, 41)).unwrap(),
            ),
            (
                "global_bias".into(),
                Tensor::new(vec![bsz, 1, 1, seq], vec![0.0; bsz * seq]).unwrap(),
            ),
        ]);
        let want = plain.run_cpu_named(&runtime_inputs).unwrap()["out"].clone();

        let mut fused = plain;
        fused.planned_ops = fuse_transformer_ops(
            std::mem::take(&mut fused.planned_ops),
            &fused.outputs.clone(),
            &mut fused.known_shapes,
            &mut fused.constants,
            &mut fused.constants_f16,
        )
        .unwrap();

        assert_eq!(count(&fused, "FlashAttention"), 2);
        assert_eq!(count(&fused, "Transpose"), 0);
        assert_eq!(count(&fused, "Slice"), 0);
        assert_eq!(count(&fused, "Add"), 0);
        assert_eq!(count(&fused, "Mul"), 0);
        assert_eq!(count(&fused, "Softmax"), 0);
        assert_eq!(count(&fused, "MatMul"), 0);
        assert_eq!(count(&fused, "FusedMatMul"), 0);
        assert!(
            !fused.constants.contains_key("local_band_table"),
            "dead local_band_table must be pruned"
        );
        for op in &fused.planned_ops {
            assert!(
                matches!(
                    op.kind,
                    PlannedOpKind::FlashAttention {
                        scale,
                        k_transposed: false,
                        local_window_radius: Some(r),
                        neg_mask_value,
                        has_bias: true,
                    } if (scale - 0.125).abs() < 1e-6
                        && r == radius
                        && (neg_mask_value + 10000.0).abs() < 1e-3
                ),
                "unexpected fused op: {:?}",
                op.kind
            );
            assert_eq!(op.inputs[3], "global_bias");
        }

        let got = fused.run_cpu_named(&runtime_inputs).unwrap()["out"].clone();
        let worst = want
            .data
            .iter()
            .zip(&got.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-5, "fused FlashAttention CPU differs from unfused: {worst}");
        assert_gpu_matches_cpu_named(&fused, &runtime_inputs, 1e-4);
    }

    #[test]
    fn flash_attention_skips_d_gt_64_and_falls_back_cleanly() {
        let (bsz, h, seq, d) = (1usize, 2usize, 16usize, 80usize);
        let mut b = B::new(&[bsz, h, seq, d]);
        b.shapes.insert("kt".into(), vec![bsz as i64, h as i64, d as i64, seq as i64]);
        b.shapes.insert("v".into(), vec![bsz as i64, h as i64, seq as i64, d as i64]);
        let s = b.c("scale", &[], vec![0.125]);
        let qk = b.op(PlannedOpKind::MatMul, &["x", "kt"], "qk", &[bsz, h, seq, seq]);
        let qk_sc = b.op(
            ew(ElementwiseKind::Mul),
            &[&qk, &s],
            "qk_sc",
            &[bsz, h, seq, seq],
        );
        let sm = b.op(
            PlannedOpKind::Softmax { axis: 3 },
            &[&qk_sc],
            "sm",
            &[bsz, h, seq, seq],
        );
        let _out = b.op(PlannedOpKind::MatMul, &[&sm, "v"], "out", &[bsz, h, seq, d]);

        let mut g = b.graph("out");
        g.inputs = vec!["x".into(), "kt".into(), "v".into()];
        g.planned_ops = fuse_transformer_ops(
            std::mem::take(&mut g.planned_ops),
            &g.outputs.clone(),
            &mut g.known_shapes,
            &mut g.constants,
            &mut g.constants_f16,
        )
        .unwrap();
        assert_eq!(count(&g, "FlashAttention"), 0);
        assert_eq!(count(&g, "Softmax"), 1);
    }
}
