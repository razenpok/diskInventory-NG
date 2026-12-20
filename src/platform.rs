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

/// What a file cloned on APFS shares with its clones.
#[derive(Clone, Copy, Debug)]
pub struct Cloned {
    /// Bytes no clone shares with this file.
    pub unique: u64,
    /// For a file sharing every block: its clone family's id and how many
    /// files on the volume belong to it.
    pub family: Option<(u64, u32)>,
}

/// Clone details, or `None` for a file that was never cloned. Asking only
/// cloned files is faster, and keeps snapshots from zeroing every older file.
#[cfg(target_os = "macos")]
pub fn cloned(path: &Path) -> Option<Cloned> {
    use std::os::unix::ffi::OsStrExt;
    const EF_MAY_SHARE_BLOCKS: u64 = 0x1;
    const EF_SHARES_ALL_BLOCKS: u64 = 0x40;
    const ATTR_CMNEXT_CLONE_REFCNT: libc::attrgroup_t = 0x1000;
    #[derive(Clone, Copy)]
    #[repr(C, packed(4))]
    struct Clone {
        private_size: u64,
        id: u64,
        count: u32,
    }
    let path = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    let (returned, flags) = extended_attributes::<u64>(&path, libc::ATTR_CMNEXT_EXT_FLAGS)?;
    if returned & libc::ATTR_CMNEXT_EXT_FLAGS == 0 || flags & EF_MAY_SHARE_BLOCKS == 0 {
        return None;
    }
    let wanted = libc::ATTR_CMNEXT_PRIVATESIZE | libc::ATTR_CMNEXT_CLONEID | ATTR_CMNEXT_CLONE_REFCNT;
    // Kernels before clone counting reject the whole request.
    let (returned, clone) = extended_attributes::<Clone>(&path, wanted).or_else(|| {
        extended_attributes::<u64>(&path, libc::ATTR_CMNEXT_PRIVATESIZE)
            .map(|(returned, private_size)| (returned, Clone { private_size, id: 0, count: 0 }))
    })?;
    if returned & libc::ATTR_CMNEXT_PRIVATESIZE == 0 {
        return None;
    }
    let family = (flags & EF_SHARES_ALL_BLOCKS != 0
        && returned & libc::ATTR_CMNEXT_CLONEID != 0
        && returned & ATTR_CMNEXT_CLONE_REFCNT != 0)
        .then_some((clone.id, clone.count));
    Some(Cloned { unique: clone.private_size, family })
}

/// The `ATTR_CMNEXT_*` attributes in `wanted`, laid out in bit order as `T`
/// (invalid ones zeroed), and which of them the file system returned.
#[cfg(target_os = "macos")]
fn extended_attributes<T: Copy>(path: &std::ffi::CStr, wanted: libc::attrgroup_t) -> Option<(libc::attrgroup_t, T)> {
    #[repr(C, packed(4))]
    struct Reply<T> {
        length: u32,
        returned: libc::attribute_set_t,
        values: T,
    }
    let mut request = libc::attrlist {
        bitmapcount: libc::ATTR_BIT_MAP_COUNT,
        reserved: 0,
        commonattr: libc::ATTR_CMN_RETURNED_ATTRS,
        volattr: 0,
        dirattr: 0,
        fileattr: 0,
        forkattr: wanted,
    };
    let mut reply = std::mem::MaybeUninit::<Reply<T>>::zeroed();
    // SAFETY: `T` lays out exactly the attributes in `wanted`, packing keeps
    // unsupported ones in place, and the call writes at most the reply's size.
    let reply = unsafe {
        let status = libc::getattrlist(
            path.as_ptr(),
            (&raw mut request).cast(),
            reply.as_mut_ptr().cast(),
            std::mem::size_of::<Reply<T>>(),
            libc::FSOPT_NOFOLLOW | libc::FSOPT_ATTR_CMN_EXTENDED | libc::FSOPT_PACK_INVAL_ATTRS,
        );
        (status == 0).then(|| reply.assume_init())?
    };
    Some((reply.returned.forkattr, reply.values))
}
#[cfg(not(target_os = "macos"))]
pub fn cloned(_path: &Path) -> Option<Cloned> {
    None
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

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Storage {
    #[cfg(unix)]
    Local,
    #[cfg(target_os = "macos")]
    Compressed,
    #[cfg(unix)]
    Sparse,
    #[cfg(target_os = "macos")]
    CloudOnly,
    #[cfg(unix)]
    Other,
}

impl Storage {
    pub fn label(self) -> &'static str {
        match self {
            #[cfg(unix)]
            Self::Local => "Local",
            #[cfg(target_os = "macos")]
            Self::Compressed => "Compressed",
            #[cfg(unix)]
            Self::Sparse => "Sparse",
            #[cfg(target_os = "macos")]
            Self::CloudOnly => "Cloud only",
            #[cfg(unix)]
            Self::Other => "—",
        }
    }
}

impl Storage {
    /// A small code for packing into a node, never zero.
    pub fn code(self) -> u32 {
        match self {
            #[cfg(unix)]
            Self::Local => 1,
            #[cfg(target_os = "macos")]
            Self::Compressed => 2,
            #[cfg(unix)]
            Self::Sparse => 3,
            #[cfg(target_os = "macos")]
            Self::CloudOnly => 4,
            #[cfg(unix)]
            Self::Other => 5,
        }
    }

    pub fn from_code(code: u32) -> Option<Self> {
        match code {
            #[cfg(unix)]
            1 => Some(Self::Local),
            #[cfg(target_os = "macos")]
            2 => Some(Self::Compressed),
            #[cfg(unix)]
            3 => Some(Self::Sparse),
            #[cfg(target_os = "macos")]
            4 => Some(Self::CloudOnly),
            #[cfg(unix)]
            5 => Some(Self::Other),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
pub struct EntryDetails {
    pub identity: (u64, u64),
    pub owner: u32,
    pub group: u32,
    pub links: u32,
    pub mode: u16,
    pub storage: Storage,
}

#[cfg(unix)]
pub fn entry_details(metadata: &Metadata) -> Option<EntryDetails> {
    Some(EntryDetails {
        identity: (metadata.dev(), metadata.ino()),
        owner: metadata.uid(),
        group: metadata.gid(),
        links: u32::try_from(metadata.nlink()).unwrap_or(u32::MAX),
        mode: (metadata.mode() & 0o7777) as u16,
        storage: storage(metadata),
    })
}

#[cfg(not(unix))]
pub fn entry_details(_metadata: &Metadata) -> Option<EntryDetails> {
    None
}

#[cfg(unix)]
fn storage(metadata: &Metadata) -> Storage {
    if !metadata.is_file() {
        return Storage::Other;
    }
    #[cfg(target_os = "macos")]
    {
        const SF_DATALESS: u32 = 0x4000_0000;
        let flags = std::os::macos::fs::MetadataExt::st_flags(metadata);
        if flags & SF_DATALESS != 0 {
            return Storage::CloudOnly;
        }
        if flags & libc::UF_COMPRESSED != 0 {
            return Storage::Compressed;
        }
    }
    if disk_size(metadata) < metadata.len() {
        Storage::Sparse
    } else {
        Storage::Local
    }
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

pub fn reveal_many(paths: &[std::path::PathBuf]) {
    #[cfg(target_os = "macos")]
    for group in paths.chunks(128) {
        let _ = Command::new("/usr/bin/open").arg("-R").args(group).spawn();
    }
    #[cfg(not(target_os = "macos"))]
    for path in paths {
        reveal(path);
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
