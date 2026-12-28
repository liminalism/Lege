//! Shared wgpu backend/instance policy for every lege-inference compute path. `WGPU_BACKEND`
//! (`vulkan`, `metal`, `all`) is for diagnostics; anything else, `dx12` included, warns and uses
//! the platform default. `WGPU_PREFER_INTEGRATED` swaps discrete/integrated order;
//! `WGPU_ADAPTER_SKIP` drops name-matched adapters.

pub fn requested_backends() -> wgpu::Backends {
    let Ok(raw) = std::env::var("WGPU_BACKEND") else {
        return default_backends();
    };
    let mut backends = wgpu::Backends::empty();
    for part in raw.split(',').map(|part| part.trim().to_ascii_lowercase()) {
        match part.as_str() {
            "vulkan" | "vk" => backends |= wgpu::Backends::VULKAN,
            "metal" | "mtl" => backends |= wgpu::Backends::METAL,
            "all" => backends |= wgpu::Backends::all(),
            "" => {}
            other => {
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| {
                    eprintln!(
                        "wgpu: WGPU_BACKEND `{other}` is not supported (Lege runs on Vulkan, or Metal on macOS); ignoring it"
                    )
                });
            }
        }
    }
    if backends.is_empty() {
        default_backends()
    } else {
        backends
    }
}

#[cfg(target_os = "windows")]
fn default_backends() -> wgpu::Backends {
    wgpu::Backends::VULKAN
}

#[cfg(target_os = "macos")]
fn default_backends() -> wgpu::Backends {
    wgpu::Backends::METAL
}

// Must match the cfg on the `android` module.
#[cfg(all(target_os = "android", feature = "android"))]
fn default_backends() -> wgpu::Backends {
    crate::android::default_backends()
}

#[cfg(not(any(
    target_os = "windows",
    target_os = "macos",
    all(target_os = "android", feature = "android")
)))]
fn default_backends() -> wgpu::Backends {
    wgpu::Backends::VULKAN
}

pub fn create_instance() -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = requested_backends();
    wgpu::Instance::new(desc)
}

#[cfg(any(test, feature = "presentation"))]
pub(crate) fn adapter_type_preference(device_type: wgpu::DeviceType) -> u8 {
    let prefer_integrated = std::env::var_os("WGPU_PREFER_INTEGRATED").is_some_and(|value| {
        let value = value.to_string_lossy();
        value != "0" && !value.eq_ignore_ascii_case("false")
    });
    preference(device_type, prefer_integrated)
}

pub(crate) fn preference(device_type: wgpu::DeviceType, prefer_integrated: bool) -> u8 {
    match (device_type, prefer_integrated) {
        (wgpu::DeviceType::IntegratedGpu, true) => 0,
        (wgpu::DeviceType::DiscreteGpu, true) => 1,
        (wgpu::DeviceType::DiscreteGpu, false) => 0,
        (wgpu::DeviceType::IntegratedGpu, false) => 1,
        (wgpu::DeviceType::Other, _) => 2,
        (wgpu::DeviceType::VirtualGpu, _) => 3,
        (wgpu::DeviceType::Cpu, _) => 4,
    }
}

pub(crate) fn adapter_skip_filters() -> Vec<String> {
    std::env::var("WGPU_ADAPTER_SKIP")
        .ok()
        .map(|value| {
            value
                .split(',')
                .map(str::trim)
                .filter(|part| !part.is_empty())
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

pub(crate) fn adapter_is_skipped(name: &str, filters: &[String]) -> bool {
    filters
        .iter()
        .any(|filter| adapter_name_matches(name, filter))
}

#[cfg(feature = "presentation")]
pub(crate) fn sort_adapters_by_preference(adapters: &mut [wgpu::Adapter]) {
    adapters.sort_by_key(|adapter| adapter_type_preference(adapter.get_info().device_type));
}

pub(crate) fn adapter_name_matches(name: &str, filter: &str) -> bool {
    name.to_ascii_lowercase()
        .contains(&filter.to_ascii_lowercase())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_adapter_order_prefers_discrete_hardware() {
        let original = std::env::var_os("WGPU_PREFER_INTEGRATED");
        unsafe {
            std::env::remove_var("WGPU_PREFER_INTEGRATED");
        }
        let mut types = [
            wgpu::DeviceType::Cpu,
            wgpu::DeviceType::IntegratedGpu,
            wgpu::DeviceType::VirtualGpu,
            wgpu::DeviceType::DiscreteGpu,
            wgpu::DeviceType::Other,
        ];
        types.sort_by_key(|device_type| adapter_type_preference(*device_type));
        match original {
            Some(value) => unsafe { std::env::set_var("WGPU_PREFER_INTEGRATED", value) },
            None => unsafe { std::env::remove_var("WGPU_PREFER_INTEGRATED") },
        }

        assert_eq!(
            types,
            [
                wgpu::DeviceType::DiscreteGpu,
                wgpu::DeviceType::IntegratedGpu,
                wgpu::DeviceType::Other,
                wgpu::DeviceType::VirtualGpu,
                wgpu::DeviceType::Cpu,
            ]
        );
    }

    #[test]
    fn adapter_skip_matches_name_fragments() {
        assert!(adapter_is_skipped(
            "NVIDIA GeForce RTX 4060",
            &["4060".to_string()]
        ));
        assert!(!adapter_is_skipped(
            "Intel(R) Iris(R) Xe Graphics",
            &["4060".to_string()]
        ));
    }

    #[test]
    fn explicit_adapter_name_filter_is_case_insensitive_and_partial() {
        assert!(adapter_name_matches("NVIDIA GeForce RTX 4060", "rtx 4060"));
        assert!(adapter_name_matches(
            "Intel(R) Iris(R) Xe Graphics",
            "INTEL"
        ));
        assert!(!adapter_name_matches("NVIDIA GeForce RTX 4060", "Intel"));
    }
}
