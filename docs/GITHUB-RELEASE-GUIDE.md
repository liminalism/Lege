# Lege GitHub Release & Updater Guide (Agent Runbook)

Consult this guide whenever the user asks for help preparing, packaging, or publishing a new GitHub release of Lege (`liminalism/Lege`).

> **Safety rule:** Never push commits/tags or publish a GitHub Release without explicit confirmation from the user. Draft/verify artifacts and `update.json` locally first.

---

## 1. How the built-in updater works

The GUI updater lives in `lege-process/GUI/liminalUI/src/updater.rs`.

- **Manifest URL:** `https://github.com/liminalism/lege/releases/latest/download/update.json`
  - Because it uses `/releases/latest/download/`, the GitHub Release **must be published and marked as Latest** (not Draft and not Pre-release) for clients to see it.
- **Version comparison:** Compares `manifest.version` (semver `major.minor.patch`, leading `v` stripped) against the running binary's `crate::version::display_version()` (sourced from `lege-process/external_version.txt` at build time via `build.rs`).
  - `remote > current` → update available.
  - `remote == current` → update available only if the client knows its installed CRC32 (Linux AppImage hashed directly, or Windows `update_state.json`) and it differs from `target.crc32`. Prefer bumping the patch version rather than reusing a tag.
- **Verification enforced before applying:**
  - `url` must start with `https://`.
  - Manifest must be ≤ 64 KiB; download must be ≤ 512 MiB.
  - `crc32` (IEEE CRC32 of the downloaded file) is **always** verified.
  - `size` (exact byte length) and `blake3` (hex digest) are verified whenever present.
- **How updates are applied by platform:**
  - **Windows portable / writable directory + `.zip` URL:** downloads & verifies the `.zip`, extracts `lege-gui.exe` (**required** inside the zip) and `lege.exe` (extracted alongside if present), renames the running exe to `.exe.old`, writes `update_state.json`, and relaunches. Next startup deletes `.exe.old`.
  - **Windows read-only directory (e.g. `Program Files`) or non-`.zip` URL (e.g. `.exe` installer):** opens `url` in the default browser.
  - **Windows Microsoft Store / MSIX:** updater is **completely disabled** (`GetCurrentPackageFullName` package identity check, plus `WindowsApps` path and `AppxManifest.xml` / `appxmanifest.xml` fallback). Store updates are handled exclusively through Microsoft Partner Center.
  - **Linux AppImage (`$APPIMAGE` set and parent directory writable):** downloads, verifies, `chmod 0755`, atomically replaces `$APPIMAGE`, and prompts the user to restart.
  - **Linux non-AppImage / macOS / read-only AppImage:** opens `url` in the default browser.

---

## 2. Pre-release version & dependency checklist

Before building release binaries:

1. **Refresh upstream git deps (if intended for this release):**
   - `exprim`, `jp2lam`, `jbig2enc-rust`, and `djvu_encoder` are pinned in `Cargo.lock` from `liminalism/exprim` (`main`). Run `cargo latest` (or `cargo update -p exprim`) only if the user wants to pull newer upstream commits.
2. **Keep every version location in sync** for the new version `X.Y.Z`:
   - `lege-process/external_version.txt` — exact `X.Y.Z` (no trailing whitespace/newline needed; `build.rs` trims it and embeds `LEGE_EXTERNAL_VERSION` and Windows `VERSIONINFO`).
   - `lege-process/Cargo.toml` — `[package].version = "X.Y.Z"`.
   - `lege-process/GUI/liminalUI/Cargo.toml` — `[package].version = "X.Y.Z"`.
   - `CHANGELOG.md` — add a `## X.Y.Z (YYYY-MM-DD)` entry summarizing user-facing changes (this also serves as the GitHub Release notes).
   - `lege-process/README.md` — update if it references a release version.
3. **Run verification tests:**
   ```powershell
   cargo test -p lege-gui-liminalui --lib
   cargo test -p lege --bin lege --no-default-features --features "jp2-lam,paddle-ocr,layout-detection,dewarp"
   cargo check --workspace
   ```
   On Linux, also run the PaddleOCR GPU gate (`scripts/test-paddle-ocr-gpu.sh`) — see `lege-misc/docs/linux-packaging.md`.

---

## 3. Building & packaging release assets

> **Never pass `-p lege` and `-p lege-gui-liminalui` in the same Cargo invocation** — both define a `lege-gui` binary and collide in `target/`. Build both binaries through the workspace default member `lege`.

### Windows (`windows-x86_64`)

```powershell
cargo build --release
```

Outputs:
- `target/release/lege.exe`
- `target/release/lege-gui.exe`

Package into a portable zip (e.g. `lege-X.Y.Z-windows-x86_64.zip`):
- Must contain **`lege-gui.exe`** and **`lege.exe`** (at the zip root or inside one subfolder — `apply_windows_zip_update()` matches by filename).
- **Never** include `AppxManifest.xml` or `appxmanifest.xml` in the portable zip (its presence disables the built-in updater).
- **Important limitation of in-place zip swapping:** `apply_windows_zip_update()` only extracts `lege-gui.exe` and `lege.exe` from the `.zip`. Embedded ONNX models, fonts, and localized UI strings are compiled into the executables, so normal releases work seamlessly. If a release ever requires updating external non-`.exe` files alongside the binaries, either point `windows-x86_64.url` at an installer `.exe` (which opens in the browser) or update `apply_windows_zip_update()` in `updater.rs` first.

### Linux (`linux-x86_64-appimage` and/or `linux-x86_64`)

See `lege-misc/docs/linux-packaging.md` for full prerequisites (`appimagetool`, `cargo deb`).

```bash
# AppImage (produces target/appimage/Lege-<version>-x86_64.AppImage)
cargo appimage

# Optional Debian package (.deb)
cargo build --release --package lege
cargo deb
```

### macOS (`macos-aarch64`, `macos-x86_64`)

Package the release archive (`.dmg` or `.tar.gz`/`.zip`) and include the corresponding target key in `update.json`. On macOS, clicking Update opens the download URL in the browser.

---

## 4. Generating `update.json`

### Schema & valid target keys

Only include keys for targets actually uploaded in this release (omitted keys make clients on that platform report up-to-date rather than erroring):

| Target key | When selected by `current_target_key()` |
|---|---|
| `windows-x86_64` | Windows x64 |
| `windows-aarch64` | Windows ARM64 |
| `linux-x86_64-appimage` | Linux x64 with `$APPIMAGE` set |
| `linux-x86_64` | Linux x64 without `$APPIMAGE` |
| `linux-aarch64-appimage` | Linux ARM64 with `$APPIMAGE` set |
| `linux-aarch64` | Linux ARM64 without `$APPIMAGE` |
| `macos-aarch64` | macOS Apple Silicon |
| `macos-x86_64` | macOS Intel |

Example `update.json`:

```json
{
  "version": "1.6.3",
  "targets": {
    "windows-x86_64": {
      "url": "https://github.com/liminalism/lege/releases/download/v1.6.3/lege-1.6.3-windows-x86_64.zip",
      "crc32": "8f3e2a10",
      "blake3": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
      "size": 45678901
    },
    "linux-x86_64-appimage": {
      "url": "https://github.com/liminalism/lege/releases/download/v1.6.3/Lege-1.6.3-x86_64.AppImage",
      "crc32": "1a2b3c4d",
      "size": 56789012
    }
  }
}
```

### Generator snippet (Python 3)

Run this against the staged release files to produce a verified `update.json` (uses `blake3` automatically if installed, otherwise omits it cleanly):

```python
import json, os, sys, zlib
from pathlib import Path

try:
    import blake3 as _blake3
except ImportError:
    _blake3 = None

# Usage: python gen_update_json.py <version> <repo> <target=path> [...]
# Example:
#   python gen_update_json.py 1.6.3 liminalism/lege \
#     windows-x86_64=dist/lege-1.6.3-windows-x86_64.zip \
#     linux-x86_64-appimage=dist/Lege-1.6.3-x86_64.AppImage
version = sys.argv[1].lstrip("vV")
repo = sys.argv[2]
tag = f"v{version}"

targets = {}
for spec in sys.argv[3:]:
    key, file_path = spec.split("=", 1)
    p = Path(file_path)
    assert p.is_file(), f"Missing asset: {p}"
    crc = 0
    b3 = _blake3.blake3() if _blake3 else None
    with p.open("rb") as f:
        while chunk := f.read(65536):
            crc = zlib.crc32(chunk, crc)
            if b3:
                b3.update(chunk)
    entry = {
        "url": f"https://github.com/{repo}/releases/download/{tag}/{p.name}",
        "crc32": f"{crc & 0xffffffff:08x}",
        "size": p.stat().st_size,
    }
    if b3:
        entry["blake3"] = b3.hexdigest()
    targets[key] = entry

manifest = {"version": version, "targets": targets}
out = Path("update.json")
out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(f"Wrote {out} ({out.stat().st_size} bytes) for {tag}")
```

Double-check before uploading:
- Every `url` filename matches the **exact** uploaded GitHub asset filename (GitHub replaces spaces in uploaded asset names with `.`, so avoid spaces in filenames).
- `update.json` is ≤ 64 KiB and every asset is ≤ 512 MiB.
- Every `url` starts with `https://`.

---

## 5. Committing, tagging, and publishing

1. **Commit via AKR** (repo hooks enforce AKR change tracking; never bypass hooks):
   ```powershell
   akr change begin -m "Release vX.Y.Z"
   git add <release-files>
   akr change prepare --staged
   akr git commit -m "Release vX.Y.Z"
   ```
2. **Tag and push** (after user confirms):
   ```powershell
   git tag vX.Y.Z
   git push origin main
   git push origin vX.Y.Z
   ```
3. **Publish GitHub Release with `update.json` attached** (after user confirms):
   ```powershell
   gh release create vX.Y.Z `
     dist/lege-X.Y.Z-windows-x86_64.zip `
     dist/Lege-X.Y.Z-x86_64.AppImage `
     dist/update.json `
     --repo liminalism/Lege `
     --title "Lege vX.Y.Z" `
     --notes-file release-notes.md `
     --latest
   ```
   *(If adding another platform's asset later to the same release, upload the new asset AND re-upload the updated `update.json` with `gh release upload vX.Y.Z <new-asset> update.json --clobber --repo liminalism/Lege`.)*

---

## 6. Post-release verification

After publishing, verify live endpoints before telling the user the release is done:

1. Fetch `https://github.com/liminalism/lege/releases/latest/download/update.json` and confirm:
   - HTTP 200 (after redirect).
   - Valid JSON with `"version": "X.Y.Z"`.
2. For every entry in `targets`:
   - `HEAD` (following redirects) the `url` and confirm HTTP 200 and `Content-Length == size`.
   - Confirm no asset URL returns 404 (most common mistake: tag name mismatch like `1.6.3` vs `v1.6.3`, or filename typo).
3. If a previous Windows portable binary is handy, launch it and confirm the header shows the `[ Update vX.Y.Z ]` badge (and confirm Microsoft Store / MSIX builds do **not**).

---

## 7. Microsoft Store (separate channel)

- Package the MSIX separately (with `AppxManifest.xml` matching the bumped version) and submit through Microsoft Partner Center.
- Do **not** put MSIX packages in `update.json` — Store installs disable the built-in updater automatically and receive updates exclusively via Microsoft Store.
