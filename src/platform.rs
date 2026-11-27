//! Operating-system specific bits: file sizes, the file manager and
//! keyboard shortcut labels.

use std::fs::Metadata;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::process::Command;
use std::time::UNIX_EPOCH;

/// Label for "show this item in the file manager".
#[cfg(target_os = "macos")]
pub const REVEAL_LABEL: &str = "Reveal in Finder";
#[cfg(windows)]
pub const REVEAL_LABEL: &str = "Show in Explorer";
#[cfg(not(any(target_os = "macos", windows)))]
pub const REVEAL_LABEL: &str = "Show in File Manager";

/// Prefix for keyboard shortcut hints (egui maps "command" to Ctrl off macOS).
pub const CMD: &str = if cfg!(target_os = "macos") { "⌘" } else { "Ctrl+" };

/// Directories that are never descended into unless they are the scan root:
/// other volumes and virtual filesystems.
#[cfg(target_os = "macos")]
pub const SKIP_DIRS: &[&str] = &["/Volumes", "/System/Volumes", "/dev"];
#[cfg(windows)]
pub const SKIP_DIRS: &[&str] = &[];
#[cfg(not(any(target_os = "macos", windows)))]
pub const SKIP_DIRS: &[&str] = &["/proc", "/sys", "/dev", "/run"];

/// Filesystems that belong to a scan. The macOS startup hierarchy can span the
/// System and Data volumes. SKIP_DIRS excludes the second path to Data itself.
pub struct ScanScope {
    #[cfg(unix)]
    root_device: Option<u64>,
    #[cfg(target_os = "macos")]
    data_device: Option<u64>,
}

impl ScanScope {
    pub fn new(_root: &Path, _metadata: Option<&Metadata>) -> Self {
        Self {
            #[cfg(unix)]
            root_device: _metadata.map(MetadataExt::dev),
            #[cfg(target_os = "macos")]
            data_device: (_root == Path::new("/"))
                .then(|| std::fs::metadata("/System/Volumes/Data").ok())
                .flatten()
                .map(|metadata| metadata.dev()),
        }
    }

    pub fn contains(&self, _metadata: &Metadata) -> bool {
        #[cfg(unix)]
        {
            let device = _metadata.dev();
            if self.root_device.is_none_or(|root| root == device) {
                return true;
            }
            #[cfg(target_os = "macos")]
            if self.data_device == Some(device) {
                return true;
            }
            false
        }
        #[cfg(not(unix))]
        true
    }
}

/// Space the file occupies on disk.
#[cfg(unix)]
pub fn disk_size(md: &Metadata) -> u64 {
    md.blocks() * 512
}
#[cfg(not(unix))]
pub fn disk_size(md: &Metadata) -> u64 {
    md.len()
}

/// Identity of a file with several hard links, so it is counted only once.
#[cfg(unix)]
pub fn hard_link_id(md: &Metadata) -> Option<(u64, u64)> {
    (md.nlink() > 1).then(|| (md.dev(), md.ino()))
}
#[cfg(not(unix))]
pub fn hard_link_id(_md: &Metadata) -> Option<(u64, u64)> {
    None
}

/// Modification time in seconds since the Unix epoch.
pub fn mtime(md: &Metadata) -> i64 {
    md.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs() as i64)
}

/// Shows the item selected in the system file manager.
pub fn reveal(path: &Path) {
    #[cfg(target_os = "macos")]
    let _ = Command::new("open").arg("-R").arg(path).spawn();
    #[cfg(windows)]
    let _ = Command::new("explorer").arg(format!("/select,{}", path.display())).spawn();
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        // The FileManager1 D-Bus interface highlights the item (Nautilus,
        // Dolphin, Nemo, …); fall back to opening the containing folder.
        let uri = format!("file://{}", path.display());
        let ok = Command::new("dbus-send")
            .args([
                "--session",
                "--dest=org.freedesktop.FileManager1",
                "--type=method_call",
                "/org/freedesktop/FileManager1",
                "org.freedesktop.FileManager1.ShowItems",
            ])
            .arg(format!("array:string:{uri}"))
            .arg("string:")
            .status()
            .is_ok_and(|s| s.success());
        if let (false, Some(parent)) = (ok, path.parent()) {
            let _ = Command::new("xdg-open").arg(parent).spawn();
        }
    }
}

/// Opens the item with its default application.
pub fn open(path: &Path) {
    #[cfg(target_os = "macos")]
    let _ = Command::new("open").arg(path).spawn();
    #[cfg(windows)]
    let _ = Command::new("explorer").arg(path).spawn();
    #[cfg(not(any(target_os = "macos", windows)))]
    let _ = Command::new("xdg-open").arg(path).spawn();
}

#[cfg(target_os = "macos")]
pub fn open_full_disk_access() -> std::io::Result<()> {
    let status = Command::new("/usr/bin/open")
        .arg("x-apple.systempreferences:com.apple.preference.security?Privacy_AllFiles")
        .status()?;
    if status.success() {
        Ok(())
    } else {
        Err(std::io::Error::other("System Settings could not open Full Disk Access"))
    }
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn startup_scope_includes_users_and_excludes_dev() {
    let root = Path::new("/");
    let root_metadata = std::fs::metadata(root).unwrap();
    let scope = ScanScope::new(root, Some(&root_metadata));
    assert!(scope.contains(&std::fs::metadata("/Users").unwrap()));
    assert!(!scope.contains(&std::fs::metadata("/dev").unwrap()));
}
