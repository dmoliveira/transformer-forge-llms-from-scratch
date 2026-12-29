use anyhow::Result;
#[cfg(any(target_os = "linux", target_vendor = "apple"))]
pub(crate) fn cpu_ms() -> Result<f64> {
    use rustix::time::{clock_gettime, ClockId};
    let value = clock_gettime(ClockId::ProcessCPUTime);
    Ok(value.tv_sec as f64 * 1000. + value.tv_nsec as f64 * 1e-6)
}

#[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
pub(crate) fn cpu_ms() -> Result<f64> {
    anyhow::bail!("This benchmark supports process CPU clocks on Linux and Apple platforms")
}
