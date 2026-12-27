use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BinarizationOptions {
    pub invert: bool,
    pub invert_input: bool,
    #[serde(default)]
    pub blank_threshold: Option<u8>,
    #[serde(default)]
    pub disable_gpu: bool,
    #[serde(default)]
    pub adaptive: bool,
    pub text_weight: Option<u8>,
}

#[derive(Clone, Debug, Default)]
pub struct BinarizationConfig {
    pub invert: bool,
    pub invert_input: bool,
    pub force_cpu: bool,
    pub fast: bool,
    pub text_weight: Option<u8>,
}
