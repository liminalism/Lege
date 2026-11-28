use super::config::PipelineConfig;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineRuntimeLimits {
    pub page_workers: usize,
    pub channel_capacity: usize,
    pub render_buffer: usize,
    pub inference_buffer: usize,
    pub process_workers: usize,
    pub djvu_encode_workers: usize,
}

impl PipelineRuntimeLimits {
    pub fn from_config(config: &PipelineConfig) -> Self {
        let requested_workers = config.max_parallel_pages().unwrap_or(4).max(1);
        let adaptive = AdaptiveConcurrency::detect();
        let page_workers = requested_workers.min(adaptive.cpu_workers).max(1);
        let channel_capacity = page_workers;

        Self {
            page_workers,
            channel_capacity,
            render_buffer: channel_capacity,
            inference_buffer: channel_capacity,
            process_workers: page_workers,
            djvu_encode_workers: page_workers,
        }
    }

    pub fn djvu_from_config(config: &PipelineConfig) -> Self {
        let requested_workers = config.max_parallel_pages().unwrap_or(4).max(1);
        let adaptive = AdaptiveConcurrency::detect();
        let cpu_workers = requested_workers.min(adaptive.cpu_workers).max(1);
        let encode_workers = (cpu_workers / 3).max(1);
        let process_workers = cpu_workers.saturating_sub(encode_workers).max(1);
        let channel_capacity = cpu_workers;

        Self {
            page_workers: cpu_workers,
            channel_capacity,
            render_buffer: channel_capacity,
            inference_buffer: channel_capacity,
            process_workers,
            djvu_encode_workers: encode_workers,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AdaptiveConcurrency {
    pub io_workers: usize,
    pub cpu_workers: usize,
}

impl AdaptiveConcurrency {
    pub fn detect() -> Self {
        let cores = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(2)
            .max(1);
        let ram_gb = crate::pipeline::helper_functions::get_available_ram_gb();
        Self::from_specs(cores, ram_gb)
    }

    pub fn from_specs(cores: usize, ram_gb: usize) -> Self {
        let cores = cores.max(1);
        let ram_gb = if ram_gb == 0 { 4 } else { ram_gb };

        let cpu_by_cores = if cores >= 16 {
            4
        } else if cores >= 8 {
            3
        } else if cores >= 4 {
            2
        } else {
            1
        };
        let cpu_by_ram = (ram_gb / 2).max(1);
        let cpu_workers = cpu_by_cores.min(cpu_by_ram).max(1);

        let io_target = cpu_workers.saturating_mul(2).max(2);
        let io_by_ram = (ram_gb * 2).max(2);
        let io_workers = io_target.min(cores).min(io_by_ram).min(16).max(cpu_workers);

        Self {
            io_workers,
            cpu_workers,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{AdaptiveConcurrency, PipelineRuntimeLimits};
    use crate::pipeline::config::PipelineConfig;

    #[test]
    fn adaptive_concurrency_follows_cores_and_ram() {
        for (cores, ram_gb, cpu_workers, io_workers) in [
            (4, 8, 2, 2..=4),
            (16, 32, 4, 4..=16),
            (2, 2, 1, 1..=2),
            (24, 4, 2, 0..=usize::MAX),
            (8, 0, 2, 2..=usize::MAX),
        ] {
            let a = AdaptiveConcurrency::from_specs(cores, ram_gb);
            assert_eq!(a.cpu_workers, cpu_workers, "{cores} cores, {ram_gb} GB");
            assert!(
                io_workers.contains(&a.io_workers),
                "{cores} cores, {ram_gb} GB"
            );
        }
    }

    #[test]
    fn runtime_limits_follow_config() {
        let mut config = PipelineConfig::new().expect("config");
        config.max_parallel_pages = Some(3);
        config.channel_buffer_size = Some(2);

        let limits = PipelineRuntimeLimits::from_config(&config);

        assert!((1..=3).contains(&limits.page_workers));
        assert_eq!(limits.channel_capacity, limits.page_workers);
        assert_eq!(limits.render_buffer, limits.page_workers);
        assert_eq!(limits.inference_buffer, limits.page_workers);
        assert_eq!(limits.process_workers, limits.page_workers);
        assert_eq!(limits.djvu_encode_workers, limits.page_workers);
    }

    #[test]
    fn djvu_runtime_limits_split_rayon_heavy_stages() {
        let mut config = PipelineConfig::new().expect("config");
        config.max_parallel_pages = Some(4);
        config.channel_buffer_size = Some(16);

        let limits = PipelineRuntimeLimits::djvu_from_config(&config);

        assert!(limits.page_workers >= 1);
        assert!(limits.process_workers >= 1);
        assert!(limits.djvu_encode_workers >= 1);
        assert!(limits.process_workers + limits.djvu_encode_workers <= limits.page_workers.max(2));
        assert_eq!(limits.channel_capacity, limits.page_workers);
    }
}
