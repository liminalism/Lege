const INTERNAL_VERSION: &str = env!("CARGO_PKG_VERSION");

pub fn display_version() -> &'static str {
    match option_env!("LEGE_EXTERNAL_VERSION") {
        Some(external_version) if !external_version.is_empty() && external_version != "0.0.0" => {
            external_version
        }
        _ => INTERNAL_VERSION,
    }
}
