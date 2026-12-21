//! Plan-time types: op kinds, conv/pool params, elementwise ops.
//! These are leaf types; nothing in this module imports other crate submodules.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum WeightQuantMode {
    F16,
    Q8_0,
    Q4_0,
    Q4_1,
    Q4_K,
}

impl WeightQuantMode {
    pub fn from_env() -> Self {
        match std::env::var("LEGE_WEIGHT_QUANT")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some(v) if v.eq_ignore_ascii_case("f16") => Self::F16,
            Some(v) if v.eq_ignore_ascii_case("q8_0") => Self::Q8_0,
            Some(v) if v.eq_ignore_ascii_case("q4_0") => Self::Q4_0,
            Some(v) if v.eq_ignore_ascii_case("q4_1") => Self::Q4_1,
            Some(v) if v.eq_ignore_ascii_case("q4_k") => Self::Q4_K,
            _ => Self::Q8_0,
        }
    }
}

#[derive(Debug, Clone)]
#[allow(non_camel_case_types)]
pub(crate) enum QuantizedWeightData {
    Q8_0 {
        shape: Vec<usize>,
        words: Vec<u32>,
    },
    Q4_0 {
        shape: Vec<usize>,
        words: Vec<u32>,
    },
    Q4_K {
        shape: Vec<usize>,
        k_pad: usize,
        words: Vec<u32>,
    },
}

impl QuantizedWeightData {
    pub(crate) fn words(&self) -> &[u32] {
        match self {
            Self::Q8_0 { words, .. } | Self::Q4_0 { words, .. } | Self::Q4_K { words, .. } => words,
        }
    }

    pub(crate) fn byte_len(&self) -> u64 {
        (self.words().len() * std::mem::size_of::<u32>()) as u64
    }

    pub(crate) fn mode(&self) -> WeightQuantMode {
        match self {
            Self::Q8_0 { .. } => WeightQuantMode::Q8_0,
            Self::Q4_0 { .. } => WeightQuantMode::Q4_0,
            Self::Q4_K { .. } => WeightQuantMode::Q4_K,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum TensorConst {
    Int64(Vec<i64>),
    Float32(Vec<f32>),
    Float16(Vec<u16>),
}

#[derive(Debug)]
pub(crate) struct PlannedOp {
    pub(crate) name: String,
    pub(crate) inputs: Vec<String>,
    pub(crate) outputs: Vec<String>,
    pub(crate) input_shapes: Vec<Vec<i64>>,
    pub(crate) output_shapes: Vec<Vec<i64>>,
    pub(crate) kind: PlannedOpKind,
}

#[derive(Debug)]
pub(crate) enum PlannedOpKind {
    Conv2d(Conv2dPlan),
    WinogradInputTransform,
    WinogradBatchedGemm,
    WinogradOutputTransform {
        use_bias: bool,
        h: usize,
        w: usize,
    },
    Elementwise(ElementwiseKind),
    Unary(UnaryKind),
    Concat {
        axis: usize,
    },
    Split {
        axis: usize,
        sizes: Vec<i64>,
    },
    Slice {
        axes: Vec<usize>,
        starts: Vec<i64>,
        ends: Vec<i64>,
        steps: Vec<i64>,
    },
    Reshape {
        target: Vec<i64>,
    },
    Transpose {
        perm: Vec<usize>,
    },
    MaxPool2d(Pool2dPlan),
    AvgPool2d(Pool2dPlan),
    ResizeNearest {
        scales: Vec<f32>,
    },
    ResizeLinear {
        sizes: Vec<i64>,
        align_corners: bool,
    },
    Pad {
        pads: Vec<i64>,
        mode: PadMode,
        value: f32,
    },
    PRelu,
    Unsqueeze {
        axes: Vec<usize>,
    },
    Squeeze {
        axes: Vec<usize>,
    },
    GridSample {
        align_corners: bool,
    },
    MatMul,
    Gemm {
        alpha: f32,
        beta: f32,
        trans_a: bool,
        trans_b: bool,
    },
    Softmax {
        axis: usize,
    },
    GlobalAveragePool,
    // Inclusive, forward only (exclusive = 0, reverse = 0).
    CumSum {
        axis: usize,
    },
    ReduceSum {
        axis: usize,
        keepdims: bool,
        mean: bool,
    },
    // DCR mode (not CRD); patchify_rewrite depends on this channel order.
    SpaceToDepth {
        blocksize: usize,
    },
    DepthToSpace {
        blocksize: usize,
    },
    ReduceMax {
        axis: usize,
        keepdims: bool,
    },
    Tile {
        out_shape: Vec<usize>,
    },
    Expand {
        out_shape: Vec<usize>,
    },
    Where,
    Gather {
        axis: usize,
        indices: Vec<usize>,
        out_shape: Vec<usize>,
    },
    GatherDynamic {
        axis: usize,
    },
    GatherElements {
        axis: usize,
    },
    Trilu {
        upper: bool,
        k: i64,
    },
    TopK {
        axis: usize,
        k: usize,
        largest: bool,
    },
    // act(alpha*(a@b) + bias) + residual; inputs a, b, bias (if has_bias), residual (if has_residual).
    FusedMatMul {
        alpha: f32,
        trans_b: bool,
        has_bias: bool,
        has_residual: bool,
        act: Activation,
        out_shape: Vec<usize>,
    },
    LayerNorm {
        axis: usize,
        epsilon: f32,
    },
    /// Fused scaled dot-product attention (`Q @ K^T * scale + bias -> Softmax -> @ V`).
    FlashAttention {
        scale: f32,
        k_transposed: bool,
        local_window_radius: Option<usize>,
        neg_mask_value: f32,
        has_bias: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Activation {
    None,
    // Exact erf GELU, not the tanh approximation.
    Gelu,
    Relu,
}

impl Activation {
    pub(crate) fn code(self) -> u32 {
        match self {
            Activation::None => 0,
            Activation::Gelu => 1,
            Activation::Relu => 2,
        }
    }
}

impl PlannedOpKind {
    pub(crate) fn label(&self) -> &'static str {
        match self {
            PlannedOpKind::Conv2d(_) => "Conv2d",
            PlannedOpKind::WinogradInputTransform => "WinogradInputTransform",
            PlannedOpKind::WinogradBatchedGemm => "WinogradBatchedGemm",
            PlannedOpKind::WinogradOutputTransform { .. } => "WinogradOutputTransform",
            PlannedOpKind::Elementwise(ElementwiseKind::Add) => "Add",
            PlannedOpKind::Elementwise(ElementwiseKind::Mul) => "Mul",
            PlannedOpKind::Elementwise(ElementwiseKind::Sub) => "Sub",
            PlannedOpKind::Elementwise(ElementwiseKind::Div) => "Div",
            PlannedOpKind::Elementwise(ElementwiseKind::Max) => "Max",
            PlannedOpKind::Elementwise(ElementwiseKind::Min) => "Min",
            PlannedOpKind::Elementwise(ElementwiseKind::Equal) => "Equal",
            PlannedOpKind::Elementwise(ElementwiseKind::Less) => "Less",
            PlannedOpKind::Elementwise(ElementwiseKind::LessOrEqual) => "LessOrEqual",
            PlannedOpKind::Elementwise(ElementwiseKind::Greater) => "Greater",
            PlannedOpKind::Elementwise(ElementwiseKind::GreaterOrEqual) => "GreaterOrEqual",
            PlannedOpKind::Elementwise(ElementwiseKind::And) => "And",
            PlannedOpKind::Elementwise(ElementwiseKind::Or) => "Or",
            PlannedOpKind::Unary(UnaryKind::Identity) => "Identity",
            PlannedOpKind::Unary(UnaryKind::Sigmoid) => "Sigmoid",
            PlannedOpKind::Unary(UnaryKind::Relu) => "Relu",
            PlannedOpKind::Unary(UnaryKind::HardSwish) => "HardSwish",
            PlannedOpKind::Unary(UnaryKind::HardSigmoid { .. }) => "HardSigmoid",
            PlannedOpKind::Unary(UnaryKind::Sqrt) => "Sqrt",
            PlannedOpKind::Unary(UnaryKind::Erf) => "Erf",
            PlannedOpKind::Unary(UnaryKind::Exp) => "Exp",
            PlannedOpKind::Unary(UnaryKind::Sin) => "Sin",
            PlannedOpKind::Unary(UnaryKind::Cos) => "Cos",
            PlannedOpKind::Unary(UnaryKind::Pow { .. }) => "Pow",
            PlannedOpKind::Unary(UnaryKind::Neg) => "Neg",
            PlannedOpKind::Unary(UnaryKind::Abs) => "Abs",
            PlannedOpKind::Unary(UnaryKind::Tanh) => "Tanh",
            PlannedOpKind::Unary(UnaryKind::Not) => "Not",
            PlannedOpKind::Unary(UnaryKind::Gelu) => "Gelu",
            PlannedOpKind::Unary(UnaryKind::GeluTanh) => "GeluTanh",
            PlannedOpKind::Unary(UnaryKind::Cast { .. }) => "Cast",
            PlannedOpKind::Unary(UnaryKind::Clip { .. }) => "Clip",
            PlannedOpKind::Concat { .. } => "Concat",
            PlannedOpKind::Split { .. } => "Split",
            PlannedOpKind::Slice { .. } => "Slice",
            PlannedOpKind::Reshape { .. } => "Reshape",
            PlannedOpKind::Transpose { .. } => "Transpose",
            PlannedOpKind::MaxPool2d(_) => "MaxPool2d",
            PlannedOpKind::AvgPool2d(_) => "AvgPool2d",
            PlannedOpKind::ResizeNearest { .. } => "ResizeNearest",
            PlannedOpKind::ResizeLinear { .. } => "ResizeLinear",
            PlannedOpKind::Pad { .. } => "Pad",
            PlannedOpKind::PRelu => "PRelu",
            PlannedOpKind::Unsqueeze { .. } => "Unsqueeze",
            PlannedOpKind::Squeeze { .. } => "Squeeze",
            PlannedOpKind::GridSample { .. } => "GridSample",
            PlannedOpKind::MatMul => "MatMul",
            PlannedOpKind::Gemm { .. } => "Gemm",
            PlannedOpKind::Softmax { .. } => "Softmax",
            PlannedOpKind::GlobalAveragePool => "GlobalAveragePool",
            PlannedOpKind::CumSum { .. } => "CumSum",
            PlannedOpKind::ReduceSum { .. } => "ReduceSum",
            PlannedOpKind::SpaceToDepth { .. } => "SpaceToDepth",
            PlannedOpKind::DepthToSpace { .. } => "DepthToSpace",
            PlannedOpKind::ReduceMax { .. } => "ReduceMax",
            PlannedOpKind::Tile { .. } => "Tile",
            PlannedOpKind::Expand { .. } => "Expand",
            PlannedOpKind::Where => "Where",
            PlannedOpKind::Gather { .. } => "Gather",
            PlannedOpKind::GatherDynamic { .. } => "GatherDynamic",
            PlannedOpKind::GatherElements { .. } => "GatherElements",
            PlannedOpKind::Trilu { .. } => "Trilu",
            PlannedOpKind::TopK { .. } => "TopK",
            PlannedOpKind::FusedMatMul { .. } => "FusedMatMul",
            PlannedOpKind::LayerNorm { .. } => "LayerNorm",
            PlannedOpKind::FlashAttention { .. } => "FlashAttention",
        }
    }
}

#[derive(Debug)]
pub(crate) enum PadMode {
    Constant,
    Reflect,
}

#[derive(Debug, Clone)]
pub(crate) struct Conv2dPlan {
    pub(crate) group: i64,
    pub(crate) pads: [i64; 4],
    pub(crate) strides: [i64; 2],
    pub(crate) dilations: [i64; 2],
    pub(crate) kernel_shape: [i64; 2],
}

#[derive(Debug)]
pub(crate) struct Pool2dPlan {
    pub(crate) pads: [i64; 4],
    pub(crate) strides: [i64; 2],
    pub(crate) dilations: [i64; 2],
    pub(crate) kernel_shape: [i64; 2],
}

#[derive(Debug)]
pub(crate) enum ElementwiseKind {
    Add,
    Mul,
    Sub,
    Div,
    Max,
    Min,
    Equal,
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
    And,
    Or,
}

#[derive(Debug)]
pub(crate) enum UnaryKind {
    Identity,
    Sigmoid,
    Relu,
    HardSwish,
    HardSigmoid { alpha: f32, beta: f32 },
    Sqrt,
    Erf,
    Pow { exponent: f32 },
    Exp,
    Sin,
    Cos,
    Neg,
    Abs,
    Tanh,
    Not,
    Gelu,
    GeluTanh,
    Cast { to: i64 },
    Clip { min: f32, max: f32 },
}
