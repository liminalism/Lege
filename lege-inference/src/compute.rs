//! Process-wide GPU context: every compute path must use it rather than request its own device
//! (identical adapter selection and fallback; concurrent Vulkan device creation is unstable).

use std::sync::Arc;

use anyhow::Result;

pub use wgpu;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdapterInfo {
    pub name: Arc<str>,
    pub backend: wgpu::Backend,
    pub device_type: wgpu::DeviceType,
    pub supports_timestamps: bool,
}

impl AdapterInfo {
    pub fn is_hardware_gpu(&self) -> bool {
        matches!(
            self.device_type,
            wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
        )
    }
}

#[derive(Clone)]
pub struct SharedGpuContext {
    inner: crate::vision::runtime::device::GpuContext,
}

impl std::fmt::Debug for SharedGpuContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedGpuContext")
            .field("adapter", &self.adapter_info())
            .finish_non_exhaustive()
    }
}

impl SharedGpuContext {
    pub fn get() -> Result<Self> {
        pollster::block_on(Self::get_async())
    }

    pub async fn get_async() -> Result<Self> {
        Ok(Self {
            inner: crate::vision::runtime::device::GpuContext::shared().await?,
        })
    }

    pub fn device(&self) -> &Arc<wgpu::Device> {
        &self.inner.device
    }

    pub fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.inner.queue
    }

    pub fn adapter_info(&self) -> AdapterInfo {
        AdapterInfo {
            name: Arc::clone(&self.inner.adapter_name),
            backend: self.inner.adapter_backend,
            device_type: self.inner.adapter_device_type,
            supports_timestamps: self.inner.supports_timestamps,
        }
    }

    pub fn is_lost(&self) -> bool {
        self.inner.is_lost()
    }

    pub fn device_loss_reason(&self) -> Option<Arc<str>> {
        self.inner.device_loss_reason()
    }

    pub fn wait(&self) -> Result<()> {
        self.inner.wait()
    }

    // Unlike `wait`, later submissions from other GPU clients do not become a dependency.
    pub fn wait_for_submission(&self, submission: wgpu::SubmissionIndex) -> Result<()> {
        self.inner.wait_for_submission(submission)
    }
}
