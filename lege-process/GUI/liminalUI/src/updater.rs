use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

pub const MANIFEST_URL: &str =
    "https://github.com/liminalism/lege/releases/latest/download/update.json";
const MAX_MANIFEST_BYTES: u64 = 64 * 1024;
const MAX_DOWNLOAD_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateInfo {
    pub version: String,
    pub url: String,
    pub crc32: u32,
    pub blake3: Option<String>,
    pub size: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateCheck {
    UpToDate,
    Available(UpdateInfo),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApplyOutcome {
    OpenedInBrowser,
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    AppliedRestartRecommended,
    #[cfg_attr(not(target_os = "windows"), allow(dead_code))]
    RestartingNow,
}

#[derive(Debug, Clone, Deserialize)]
struct Manifest {
    version: String,
    targets: BTreeMap<String, TargetAsset>,
}

#[derive(Debug, Clone, Deserialize)]
struct TargetAsset {
    url: String,
    crc32: String,
    #[serde(default)]
    blake3: Option<String>,
    #[serde(default)]
    size: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct UpdateState {
    installed_version: String,
    installed_crc32: String,
}

pub fn current_target_key() -> &'static str {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        "windows-x86_64"
    }
    #[cfg(all(target_os = "windows", target_arch = "aarch64"))]
    {
        "windows-aarch64"
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        if std::env::var_os("APPIMAGE").is_some() {
            "linux-x86_64-appimage"
        } else {
            "linux-x86_64"
        }
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        if std::env::var_os("APPIMAGE").is_some() {
            "linux-aarch64-appimage"
        } else {
            "linux-aarch64"
        }
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        "macos-aarch64"
    }
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        "macos-x86_64"
    }
    #[cfg(not(any(
        all(
            target_os = "windows",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ),
        all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ),
        all(
            target_os = "macos",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ),
    )))]
    {
        "unknown"
    }
}

pub fn parse_semver(version: &str) -> Option<(u32, u32, u32)> {
    let trimmed = version
        .trim()
        .trim_start_matches('v')
        .trim_start_matches('V');
    let core = trimmed.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next()?.parse::<u32>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u32>().ok()?;
    Some((major, minor, patch))
}

pub fn parse_crc32_hex(hex: &str) -> Option<u32> {
    let trimmed = hex.trim().trim_start_matches("0x").trim_start_matches("0X");
    if trimmed.is_empty() || trimmed.len() > 8 {
        return None;
    }
    u32::from_str_radix(trimmed, 16).ok()
}

pub fn is_update_available(
    current_version: &str,
    remote_version: &str,
    local_crc32: Option<u32>,
    remote_crc32: u32,
) -> bool {
    let (Some(current), Some(remote)) =
        (parse_semver(current_version), parse_semver(remote_version))
    else {
        return false;
    };
    if remote > current {
        return true;
    }
    if remote == current {
        return local_crc32.is_some_and(|local| local != remote_crc32);
    }
    false
}

fn update_state_path() -> PathBuf {
    lege_ipc::data_dir().join("update_state.json")
}

fn load_installed_crc32(current_version: &str) -> Option<u32> {
    #[cfg(target_os = "linux")]
    if let Some(appimage) = std::env::var_os("APPIMAGE").map(PathBuf::from)
        && let Ok((crc, _)) = hash_file(&appimage)
    {
        return Some(crc);
    }

    let raw = fs::read_to_string(update_state_path()).ok()?;
    let state: UpdateState = serde_json::from_str(&raw).ok()?;
    if parse_semver(&state.installed_version) == parse_semver(current_version) {
        parse_crc32_hex(&state.installed_crc32)
    } else {
        None
    }
}

fn save_installed_state(version: &str, crc32: u32) {
    let path = update_state_path();
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    if fs::create_dir_all(parent).is_err() {
        return;
    }
    let state = UpdateState {
        installed_version: version.to_string(),
        installed_crc32: format!("{crc32:08x}"),
    };
    if let Ok(mut tmp) = tempfile::NamedTempFile::new_in(parent)
        && serde_json::to_writer_pretty(tmp.as_file_mut(), &state).is_ok()
    {
        let _ = tmp.as_file().sync_all();
        let _ = tmp.persist(&path);
    }
}

#[cfg(target_os = "windows")]
fn has_windows_package_identity() -> bool {
    use windows::Win32::Foundation::{
        APPMODEL_ERROR_NO_PACKAGE, ERROR_INSUFFICIENT_BUFFER, ERROR_SUCCESS,
    };
    use windows::Win32::Storage::Packaging::Appx::GetCurrentPackageFullName;

    let mut length: u32 = 0;
    // SAFETY: Passing `None` with `length = 0` is the documented Win32 query to test
    // whether the current process has MSIX/AppX package identity without writing to a buffer.
    let err = unsafe { GetCurrentPackageFullName(&mut length, None) };
    err != APPMODEL_ERROR_NO_PACKAGE && (err == ERROR_INSUFFICIENT_BUFFER || err == ERROR_SUCCESS)
}

#[cfg(any(target_os = "windows", test))]
fn dir_has_appx_manifest(dir: &Path) -> bool {
    dir.join("AppxManifest.xml").is_file() || dir.join("appxmanifest.xml").is_file()
}

#[cfg(any(target_os = "windows", test))]
fn is_store_install_path(exe_path: &Path) -> bool {
    if exe_path.components().any(|component| {
        matches!(
            component,
            std::path::Component::Normal(name)
                if name.to_string_lossy().eq_ignore_ascii_case("WindowsApps")
        )
    }) {
        return true;
    }
    let Some(exe_dir) = exe_path.parent() else {
        return false;
    };
    if dir_has_appx_manifest(exe_dir) {
        return true;
    }
    exe_dir.parent().is_some_and(dir_has_appx_manifest)
}

/// Returns `true` when running from a Microsoft Store / MSIX packaged installation.
///
/// Uses the authoritative Win32 `GetCurrentPackageFullName` AppModel identity check first,
/// and also checks for a `WindowsApps` install path or an accompanying `AppxManifest.xml`
/// next to the executable (or its parent directory) as a fallback.
pub fn is_microsoft_store_install() -> bool {
    static IS_STORE: OnceLock<bool> = OnceLock::new();
    *IS_STORE.get_or_init(|| {
        #[cfg(target_os = "windows")]
        {
            if has_windows_package_identity() {
                return true;
            }
            if let Ok(exe) = std::env::current_exe()
                && is_store_install_path(&exe)
            {
                return true;
            }
            false
        }
        #[cfg(not(target_os = "windows"))]
        {
            false
        }
    })
}

/// Returns `true` when the built-in GitHub Releases updater is allowed to run.
///
/// Disabled for Microsoft Store / MSIX installs because Store packages are updated
/// exclusively by Microsoft Store.
pub fn is_updater_enabled() -> bool {
    !is_microsoft_store_install()
}

pub fn cleanup_old_windows_binary() {
    if !is_updater_enabled() {
        return;
    }
    #[cfg(target_os = "windows")]
    if let Ok(exe) = std::env::current_exe() {
        let old = exe.with_extension("exe.old");
        if old.exists() {
            let _ = fs::remove_file(old);
        }
    }
}

fn http_agent(timeout: Duration) -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .timeout_connect(Some(Duration::from_secs(5)))
        .user_agent(format!("Lege/{}", crate::version::display_version()))
        .build();
    config.into()
}

pub fn check_for_update() -> Result<UpdateCheck, String> {
    if !is_updater_enabled() {
        return Ok(UpdateCheck::UpToDate);
    }
    let agent = http_agent(Duration::from_secs(12));
    let mut response = agent
        .get(MANIFEST_URL)
        .call()
        .map_err(|err| format!("Update check failed: {err}"))?;
    let mut body = Vec::new();
    response
        .body_mut()
        .as_reader()
        .take(MAX_MANIFEST_BYTES + 1)
        .read_to_end(&mut body)
        .map_err(|err| format!("Failed reading update manifest: {err}"))?;
    if body.len() as u64 > MAX_MANIFEST_BYTES {
        return Err("Update manifest exceeded size limit".to_string());
    }
    let text =
        String::from_utf8(body).map_err(|err| format!("Update manifest is not UTF-8: {err}"))?;
    evaluate_manifest_json(
        &text,
        crate::version::display_version(),
        current_target_key(),
        load_installed_crc32(crate::version::display_version()),
    )
}

fn evaluate_manifest_json(
    json: &str,
    current_version: &str,
    target_key: &str,
    local_crc32: Option<u32>,
) -> Result<UpdateCheck, String> {
    let manifest: Manifest =
        serde_json::from_str(json).map_err(|err| format!("Invalid update manifest: {err}"))?;
    let Some(target) = manifest.targets.get(target_key) else {
        return Ok(UpdateCheck::UpToDate);
    };
    if !target.url.starts_with("https://") {
        return Err("Update manifest download URL must use HTTPS".to_string());
    }
    let crc32 = parse_crc32_hex(&target.crc32)
        .ok_or_else(|| format!("Invalid CRC32 in update manifest: {}", target.crc32))?;
    if !is_update_available(current_version, &manifest.version, local_crc32, crc32) {
        return Ok(UpdateCheck::UpToDate);
    }
    Ok(UpdateCheck::Available(UpdateInfo {
        version: manifest.version,
        url: target.url.clone(),
        crc32,
        blake3: target.blake3.clone(),
        size: target.size,
    }))
}

#[cfg(any(target_os = "linux", test))]
fn hash_file(path: &Path) -> Result<(u32, String), String> {
    let mut file = fs::File::open(path).map_err(|err| format!("Cannot read file: {err}"))?;
    let mut crc = crc32fast::Hasher::new();
    let mut b3 = blake3::Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|err| format!("Failed hashing file: {err}"))?;
        if n == 0 {
            break;
        }
        crc.update(&buf[..n]);
        b3.update(&buf[..n]);
    }
    Ok((crc.finalize(), b3.finalize().to_hex().to_string()))
}

fn download_and_verify(
    info: &UpdateInfo,
    dest_dir: &Path,
) -> Result<tempfile::NamedTempFile, String> {
    if !info.url.starts_with("https://") {
        return Err("Refusing non-HTTPS update download".to_string());
    }
    let agent = http_agent(Duration::from_secs(180));
    let mut response = agent
        .get(&info.url)
        .call()
        .map_err(|err| format!("Update download failed: {err}"))?;
    let mut tmp = tempfile::NamedTempFile::new_in(dest_dir)
        .map_err(|err| format!("Cannot create temporary update file: {err}"))?;
    let mut crc = crc32fast::Hasher::new();
    let mut b3 = blake3::Hasher::new();
    let mut total: u64 = 0;
    let mut buf = [0u8; 64 * 1024];
    let mut reader = response.body_mut().as_reader();
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|err| format!("Update download interrupted: {err}"))?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > MAX_DOWNLOAD_BYTES {
            return Err("Update archive exceeded maximum download size".to_string());
        }
        crc.update(&buf[..n]);
        b3.update(&buf[..n]);
        tmp.as_file_mut()
            .write_all(&buf[..n])
            .map_err(|err| format!("Failed writing update file: {err}"))?;
    }
    tmp.as_file()
        .sync_all()
        .map_err(|err| format!("Failed flushing update file: {err}"))?;

    if let Some(expected_size) = info.size
        && total != expected_size
    {
        return Err(format!(
            "Update size mismatch: expected {expected_size} bytes, got {total}"
        ));
    }
    let actual_crc = crc.finalize();
    if actual_crc != info.crc32 {
        return Err(format!(
            "Update CRC32 mismatch: expected {:08x}, got {:08x}",
            info.crc32, actual_crc
        ));
    }
    if let Some(expected_b3) = &info.blake3 {
        let actual_b3 = b3.finalize().to_hex().to_string();
        if !actual_b3.eq_ignore_ascii_case(expected_b3.trim()) {
            return Err("Update BLAKE3 checksum mismatch".to_string());
        }
    }
    Ok(tmp)
}

fn dir_is_writable(dir: &Path) -> bool {
    tempfile::NamedTempFile::new_in(dir).is_ok()
}

pub fn apply_or_open_update(info: &UpdateInfo, is_running: bool) -> Result<ApplyOutcome, String> {
    if !is_updater_enabled() {
        return Err("Updates are managed by Microsoft Store.".to_string());
    }
    if is_running {
        return Err("Wait for active processing to finish before updating.".to_string());
    }

    #[cfg(target_os = "linux")]
    if let Some(appimage) = std::env::var_os("APPIMAGE").map(PathBuf::from)
        && let Some(parent) = appimage.parent()
        && dir_is_writable(parent)
    {
        return apply_linux_appimage(info, &appimage, parent);
    }

    #[cfg(target_os = "windows")]
    if info.url.to_ascii_lowercase().ends_with(".zip")
        && let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
        && dir_is_writable(exe_dir)
    {
        return apply_windows_zip_update(info, &exe, exe_dir);
    }

    crate::backend::open_with_system(&info.url)
        .map_err(|err| format!("Cannot open update download: {err}"))?;
    Ok(ApplyOutcome::OpenedInBrowser)
}

#[cfg(target_os = "linux")]
fn apply_linux_appimage(
    info: &UpdateInfo,
    appimage: &Path,
    parent: &Path,
) -> Result<ApplyOutcome, String> {
    use std::os::unix::fs::PermissionsExt;

    let tmp = download_and_verify(info, parent)?;
    let perms = fs::Permissions::from_mode(0o755);
    fs::set_permissions(tmp.path(), perms)
        .map_err(|err| format!("Failed setting AppImage permissions: {err}"))?;
    tmp.persist(appimage)
        .map_err(|err| format!("Failed replacing AppImage: {}", err.error))?;
    save_installed_state(&info.version, info.crc32);
    Ok(ApplyOutcome::AppliedRestartRecommended)
}

#[cfg(target_os = "windows")]
fn apply_windows_zip_update(
    info: &UpdateInfo,
    current_exe: &Path,
    exe_dir: &Path,
) -> Result<ApplyOutcome, String> {
    let tmp = download_and_verify(info, exe_dir)?;
    let archive_file = fs::File::open(tmp.path())
        .map_err(|err| format!("Cannot reopen downloaded update zip: {err}"))?;
    let mut archive = zip::ZipArchive::new(archive_file)
        .map_err(|err| format!("Downloaded update is not a valid ZIP archive: {err}"))?;

    let mut exe_entries: Vec<(usize, String)> = Vec::new();
    for i in 0..archive.len() {
        let entry = archive
            .by_index(i)
            .map_err(|err| format!("Cannot inspect update archive entry: {err}"))?;
        if entry.is_dir() {
            continue;
        }
        let Some(name) = Path::new(entry.name()).file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if matches!(
            name.to_ascii_lowercase().as_str(),
            "lege-gui.exe" | "lege.exe"
        ) {
            exe_entries.push((i, name.to_string()));
        }
    }
    if !exe_entries
        .iter()
        .any(|(_, name)| name.eq_ignore_ascii_case("lege-gui.exe"))
    {
        return Err("Update archive does not contain lege-gui.exe".to_string());
    }

    let current_name = current_exe
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("lege-gui.exe");
    let backup = current_exe.with_extension("exe.old");
    if backup.exists() {
        let _ = fs::remove_file(&backup);
    }
    fs::rename(current_exe, &backup)
        .map_err(|err| format!("Cannot stage current executable for replacement: {err}"))?;

    let extract_result = (|| -> Result<(), String> {
        for (index, name) in &exe_entries {
            let mut entry = archive
                .by_index(*index)
                .map_err(|err| format!("Cannot read {name} from update zip: {err}"))?;
            let target_path = if name.eq_ignore_ascii_case("lege-gui.exe") {
                exe_dir.join(current_name)
            } else {
                exe_dir.join(name)
            };
            let mut staged = tempfile::NamedTempFile::new_in(exe_dir)
                .map_err(|err| format!("Cannot create staged {name}: {err}"))?;
            std::io::copy(&mut entry, staged.as_file_mut())
                .map_err(|err| format!("Failed extracting {name}: {err}"))?;
            staged
                .as_file()
                .sync_all()
                .map_err(|err| format!("Failed flushing {name}: {err}"))?;
            staged
                .persist(&target_path)
                .map_err(|err| format!("Failed installing {name}: {}", err.error))?;
        }
        Ok(())
    })();

    if let Err(err) = extract_result {
        let _ = fs::rename(&backup, current_exe);
        return Err(err);
    }

    save_installed_state(&info.version, info.crc32);
    let _ = std::process::Command::new(current_exe).spawn();
    Ok(ApplyOutcome::RestartingNow)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_parsing_and_update_comparison() {
        assert_eq!(parse_semver("1.6.2"), Some((1, 6, 2)));
        assert_eq!(parse_semver("v1.6.3-rc1"), Some((1, 6, 3)));
        assert!(is_update_available("1.6.2", "1.6.3", None, 0x1234));
        assert!(!is_update_available("1.6.2", "1.6.2", None, 0x1234));
        assert!(!is_update_available("1.6.2", "1.6.1", Some(0x9999), 0x1234));
        assert!(is_update_available("1.6.2", "1.6.2", Some(0x1111), 0x2222));
        assert!(!is_update_available("1.6.2", "1.6.2", Some(0x2222), 0x2222));
    }

    #[test]
    fn manifest_evaluation_validates_https_and_crc32() {
        let json = r#"{
            "version": "1.6.3",
            "targets": {
                "windows-x86_64": {
                    "url": "https://github.com/liminalism/lege/releases/download/v1.6.3/lege-windows-x64.zip",
                    "crc32": "8f3e2a10",
                    "size": 1024
                }
            }
        }"#;
        let check =
            evaluate_manifest_json(json, "1.6.2", "windows-x86_64", None).expect("valid manifest");
        assert_eq!(
            check,
            UpdateCheck::Available(UpdateInfo {
                version: "1.6.3".into(),
                url: "https://github.com/liminalism/lege/releases/download/v1.6.3/lege-windows-x64.zip".into(),
                crc32: 0x8f3e_2a10,
                blake3: None,
                size: Some(1024),
            })
        );
        assert_eq!(
            evaluate_manifest_json(json, "1.6.3", "windows-x86_64", Some(0x8f3e_2a10))
                .expect("up to date"),
            UpdateCheck::UpToDate
        );

        let insecure = json.replace("https://", "http://");
        assert!(evaluate_manifest_json(&insecure, "1.6.2", "windows-x86_64", None).is_err());
    }

    #[test]
    fn hash_file_matches_crc32_and_blake3() {
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        let payload = b"lege-update-payload-1.6.3";
        tmp.write_all(payload).expect("write");
        let (crc, b3) = hash_file(tmp.path()).expect("hash");
        assert_eq!(crc, crc32fast::hash(payload));
        assert_eq!(b3, blake3::hash(payload).to_hex().to_string());
    }

    #[test]
    fn detects_microsoft_store_install_from_manifest_or_windowsapps_path() {
        let normal = tempfile::tempdir().expect("tempdir");
        let normal_exe = normal.path().join("lege-gui.exe");
        assert!(!is_store_install_path(&normal_exe));

        let with_manifest = tempfile::tempdir().expect("tempdir");
        fs::write(with_manifest.path().join("AppxManifest.xml"), "<Package/>")
            .expect("write manifest");
        assert!(is_store_install_path(
            &with_manifest.path().join("lege-gui.exe")
        ));

        let nested_bin = tempfile::tempdir().expect("tempdir");
        fs::write(nested_bin.path().join("appxmanifest.xml"), "<Package/>")
            .expect("write lowercase manifest");
        let nested_exe = nested_bin.path().join("bin").join("lege-gui.exe");
        assert!(is_store_install_path(&nested_exe));

        let store_path = Path::new(
            "C:\\Program Files\\WindowsApps\\LegeApp.Lege_1.6.2.0_x64__abc\\lege-gui.exe",
        );
        assert!(is_store_install_path(store_path));

        // Unpackaged test binary must keep the updater enabled.
        assert!(is_updater_enabled());
    }
}
