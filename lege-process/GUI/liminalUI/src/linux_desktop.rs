//! Portable-zip desktop integration for Linux: FreeDesktop launchers need a PNG on
//! disk and a `.desktop` file, so on first run (and when the install path or icon
//! changes) the embedded PNG is extracted to the XDG data dirs and a menu entry
//! registered.

use std::fs;
use std::io;
use std::path::Path;

const DESKTOP_ID: &str = "lege.desktop";
const ICON_BASENAME: &str = "lege.png";

pub fn ensure_desktop_integration(icon_png: &[u8]) {
    if std::env::var_os("LEGE_SKIP_DESKTOP_INTEGRATION").is_some() {
        return;
    }
    if packaged_runtime_handles_desktop() {
        return;
    }
    if let Err(err) = ensure_desktop_integration_inner(icon_png) {
        eprintln!("lege-gui: desktop integration skipped: {err}");
    }
}

// AppImage/Flatpak/Snap own their desktop entry (current_exe is a transient mount); never overwrite it with a host path.
fn packaged_runtime_handles_desktop() -> bool {
    if std::env::var_os("APPIMAGE").is_some() || std::env::var_os("APPDIR").is_some() {
        return true;
    }
    if std::env::var_os("FLATPAK_ID").is_some() || std::env::var_os("SNAP").is_some() {
        return true;
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(s) = exe.to_str()
        && s.contains("/.mount_")
    {
        return true;
    }
    false
}

fn ensure_desktop_integration_inner(icon_png: &[u8]) -> io::Result<()> {
    let data_dir = dirs::data_local_dir()
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "XDG data local dir unavailable"))?;

    let icon_path = data_dir
        .join("icons")
        .join("hicolor")
        .join("256x256")
        .join("apps")
        .join(ICON_BASENAME);
    write_if_changed(&icon_path, icon_png)?;

    let exe = std::env::current_exe()?;
    let exe = fs::canonicalize(&exe).unwrap_or(exe);

    let desktop_dir = data_dir.join("applications");
    fs::create_dir_all(&desktop_dir)?;
    let desktop_path = desktop_dir.join(DESKTOP_ID);

    let desktop_body = desktop_entry(&exe, &icon_path);
    write_if_changed(&desktop_path, desktop_body.as_bytes())?;

    let _ = std::process::Command::new("update-desktop-database")
        .arg(&desktop_dir)
        .output();
    if let Some(hicolor_root) = icon_path
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
    {
        let _ = std::process::Command::new("gtk-update-icon-cache")
            .args(["-f", "-t"])
            .arg(hicolor_root)
            .output();
    }

    Ok(())
}

fn desktop_entry(exe: &Path, icon: &Path) -> String {
    let exec = shell_quote_path(exe);
    let icon_str = icon.display().to_string();
    format!(
        "\
[Desktop Entry]
Version=1.0
Type=Application
Name=Lege
Comment=Document processing for E-Ink readers
Exec=env LAUNCHED_FROM_GUI=1 {exec}
Icon={icon_str}
Terminal=false
Categories=Office;Graphics;
StartupNotify=true
MimeType=application/pdf;
StartupWMClass=lege-gui
"
    )
}

fn shell_quote_path(path: &Path) -> String {
    let s = path.display().to_string();
    if s.chars()
        .any(|c| c.is_whitespace() || matches!(c, '"' | '\'' | '\\' | '$' | '`'))
    {
        format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
    } else {
        s
    }
}

fn write_if_changed(path: &Path, contents: &[u8]) -> io::Result<bool> {
    if let Ok(existing) = fs::read(path)
        && existing == contents
    {
        return Ok(false);
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, contents)?;
    fs::rename(&tmp, path)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn desktop_entry_includes_absolute_icon_and_exec() {
        let body = desktop_entry(
            Path::new("/opt/lege/lege-gui"),
            Path::new("/home/u/.local/share/icons/hicolor/256x256/apps/lege.png"),
        );
        assert!(body.contains("Exec=env LAUNCHED_FROM_GUI=1 /opt/lege/lege-gui"));
        assert!(body.contains("Icon=/home/u/.local/share/icons/hicolor/256x256/apps/lege.png"));
        assert!(body.contains("StartupWMClass=lege-gui"));
    }

    #[test]
    fn spaces_in_path_are_quoted() {
        let body = desktop_entry(
            Path::new("/home/u/My Apps/lege-gui"),
            Path::new("/tmp/lege.png"),
        );
        assert!(body.contains("Exec=env LAUNCHED_FROM_GUI=1 \"/home/u/My Apps/lege-gui\""));
    }

    #[test]
    fn packaged_runtimes_are_detected_from_env() {
        let prev_appimage = std::env::var_os("APPIMAGE");
        // SAFETY: tests run single-threaded for this crate's bin tests by default;
        // we restore the previous value immediately.
        unsafe { std::env::set_var("APPIMAGE", "/tmp/Lege.AppImage") };
        assert!(packaged_runtime_handles_desktop());
        unsafe {
            match prev_appimage {
                Some(v) => std::env::set_var("APPIMAGE", v),
                None => std::env::remove_var("APPIMAGE"),
            }
        }
    }
}
