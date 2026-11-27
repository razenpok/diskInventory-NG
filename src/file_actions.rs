//! Selection and background filesystem actions for the live scan.

use std::collections::HashSet;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver};

use crate::scan::Tree;

#[derive(Debug, Default)]
pub struct Selection {
    pub primary: Option<usize>,
    pub anchor: Option<usize>,
    pub members: HashSet<usize>,
}

impl Selection {
    pub fn replace(&mut self, idx: Option<usize>) {
        self.primary = idx;
        self.anchor = idx;
        self.members.clear();
        self.members.extend(idx);
    }

    pub fn click(
        &mut self,
        idx: usize,
        order: impl IntoIterator<Item = usize>,
        extend: bool,
        range: bool,
    ) {
        if range && let Some(anchor) = self.anchor {
            let mut in_range = false;
            let mut selection = Vec::new();
            for candidate in order {
                if candidate == anchor || candidate == idx {
                    selection.push(candidate);
                    if in_range || anchor == idx {
                        if !extend {
                            self.members.clear();
                        }
                        self.members.extend(selection);
                        self.primary = Some(idx);
                        return;
                    }
                    in_range = true;
                } else if in_range {
                    selection.push(candidate);
                }
            }
        }

        if !extend {
            self.replace(Some(idx));
        } else if self.members.remove(&idx) {
            if self.primary == Some(idx) {
                self.primary = self.members.iter().min().copied();
            }
            self.anchor = self.primary;
        } else {
            self.members.insert(idx);
            self.primary = Some(idx);
            self.anchor = Some(idx);
        }
    }

    /// Exclude the scan root and any child already covered by a selected folder.
    pub fn top_level(&self, tree: &Tree) -> Vec<usize> {
        let mut selected: Vec<_> = self
            .members
            .iter()
            .copied()
            .filter(|&idx| {
                idx != 0
                    && !std::iter::successors(tree.nodes[idx].parent(), |&parent| {
                        tree.nodes[parent].parent()
                    })
                    .any(|parent| parent != 0 && self.members.contains(&parent))
            })
            .collect();
        selected.sort_unstable();
        selected
    }
}

pub enum Action {
    Trash,
    Move(PathBuf),
}

impl Action {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Trash => "Move to Trash",
            Self::Move(_) => "Move",
        }
    }

    fn apply(&self, path: &Path) -> Result<(), String> {
        match self {
            Self::Trash => trash::delete(path).map_err(|error| error.to_string()),
            Self::Move(destination) => {
                move_to_folder(path, destination).map_err(|error| error.to_string())
            }
        }
    }
}

pub struct Request {
    pub action: Action,
    pub items: Vec<Item>,
}

pub struct Item {
    idx: usize,
    pub path: PathBuf,
    expected_identity: Option<(u64, u64)>,
}

impl Item {
    pub fn from_tree(tree: &Tree, idx: usize) -> Self {
        let path = tree.path(idx);
        let path = std::path::absolute(&path).unwrap_or(path);
        Self {
            idx,
            path,
            expected_identity: tree.nodes[idx].details.map(|details| details.identity),
        }
    }

    fn check_identity(&self) -> io::Result<()> {
        if let Some(expected) = self.expected_identity {
            let current = fs::symlink_metadata(&self.path)?;
            if crate::platform::entry_details(&current)
                .is_none_or(|details| details.identity != expected)
            {
                return Err(io::Error::other(
                    "The item has been replaced since the scan",
                ));
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct Progress {
    stop: AtomicBool,
    processed: AtomicUsize,
}

pub struct Outcome {
    pub action: Action,
    pub completed: Vec<usize>,
    pub failures: Vec<String>,
    pub total: usize,
    pub stopped: bool,
}

pub struct Job {
    progress: Arc<Progress>,
    reply: Receiver<Outcome>,
    label: &'static str,
    pub total: usize,
}

impl Job {
    pub fn start(request: Request) -> Self {
        let progress = Arc::new(Progress::default());
        let label = request.action.label();
        let total = request.items.len();
        let (send, reply) = mpsc::channel();
        let work_progress = progress.clone();
        std::thread::spawn(move || {
            let _ = send.send(run(request, &work_progress));
        });
        Self {
            progress,
            reply,
            label,
            total,
        }
    }

    pub fn label(&self) -> &'static str {
        self.label
    }

    pub fn processed(&self) -> usize {
        self.progress.processed.load(Ordering::Relaxed)
    }

    pub fn stop(&self) {
        self.progress.stop.store(true, Ordering::Relaxed);
    }

    pub fn poll(&self) -> Result<Outcome, mpsc::TryRecvError> {
        self.reply.try_recv()
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run(request: Request, progress: &Progress) -> Outcome {
    let Request { action, items } = request;
    let total = items.len();
    let mut completed = Vec::new();
    let mut failures = Vec::new();
    for item in items {
        if progress.stop.load(Ordering::Relaxed) {
            break;
        }
        match item
            .check_identity()
            .map_err(|error| error.to_string())
            .and_then(|()| action.apply(&item.path))
        {
            Ok(()) => completed.push(item.idx),
            Err(error) => failures.push(format!("{}: {error}", item.path.display())),
        }
        progress.processed.fetch_add(1, Ordering::Relaxed);
    }
    let stopped = completed.len() + failures.len() < total;
    Outcome {
        action,
        completed,
        failures,
        total,
        stopped,
    }
}

fn move_to_folder(source: &Path, folder: &Path) -> io::Result<()> {
    let folder = fs::canonicalize(folder)?;
    let metadata = fs::symlink_metadata(source)?;
    let name = source
        .file_name()
        .ok_or_else(|| io::Error::other("This item has no file name"))?;
    if metadata.is_dir() && folder.starts_with(fs::canonicalize(source)?) {
        return Err(io::Error::other("A folder cannot be moved inside itself"));
    }
    let target = folder.join(name);
    if let Err(error) = fs::symlink_metadata(&target) {
        if error.kind() != io::ErrorKind::NotFound {
            return Err(error);
        }
    } else {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "An item with this name already exists at the destination",
        ));
    }
    move_exclusive(source, &target, metadata.is_dir())
}

#[cfg(target_os = "macos")]
fn move_exclusive(source: &Path, target: &Path, is_dir: bool) -> io::Result<()> {
    use objc2::rc::autoreleasepool;
    use objc2_foundation::{NSFileManager, NSURL};
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let source = CString::new(source.as_os_str().as_bytes())?;
    let target = CString::new(target.as_os_str().as_bytes())?;
    let url = |path: &CString| {
        // NSURL copies the valid, NUL-terminated filesystem representation.
        unsafe {
            NSURL::fileURLWithFileSystemRepresentation_isDirectory_relativeToURL(
                std::ptr::NonNull::new(path.as_ptr().cast_mut()).unwrap(),
                is_dir,
                None,
            )
        }
    };
    autoreleasepool(|_| {
        NSFileManager::defaultManager()
            .moveItemAtURL_toURL_error(&url(&source), &url(&target))
            .map_err(|error| io::Error::other(error.localizedDescription().to_string()))
    })
}

#[cfg(target_os = "linux")]
fn move_exclusive(source: &Path, target: &Path, _is_dir: bool) -> io::Result<()> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let source = CString::new(source.as_os_str().as_bytes())?;
    let target = CString::new(target.as_os_str().as_bytes())?;
    // Both names are valid C strings and RENAME_NOREPLACE protects the target
    // even when another process creates it after the preflight check.
    let code = unsafe {
        libc::renameat2(
            libc::AT_FDCWD,
            source.as_ptr(),
            libc::AT_FDCWD,
            target.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(windows)]
fn move_exclusive(source: &Path, target: &Path, _is_dir: bool) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MoveFileW(source: *const u16, target: *const u16) -> i32;
    }

    let wide = |path: &Path| -> io::Result<Vec<u16>> {
        let mut path: Vec<_> = path.as_os_str().encode_wide().collect();
        if path.contains(&0) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid file path",
            ));
        }
        path.push(0);
        Ok(path)
    };
    let source = wide(source)?;
    let target = wide(target)?;
    // MoveFileW leaves an existing destination intact. The UTF-16 paths are
    // NUL-terminated and live for the duration of the call.
    let code = unsafe { MoveFileW(source.as_ptr(), target.as_ptr()) };
    if code != 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
fn move_exclusive(_source: &Path, _target: &Path, _is_dir: bool) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "Moving files is unavailable on this system",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_ranges_and_toggles_individual_rows() {
        let mut selection = Selection::default();
        selection.replace(Some(4));
        selection.click(2, [3, 2, 8, 4, 5], false, true);
        assert_eq!(selection.members, HashSet::from([2, 8, 4]));
        selection.click(8, [], true, false);
        assert_eq!(selection.members, HashSet::from([2, 4]));
        assert_eq!(selection.primary, Some(2));
    }

    #[test]
    fn moving_never_overwrites_and_stops_between_items() {
        let root = std::env::temp_dir().join(format!("dinv-move-test-{}", std::process::id()));
        let source = root.join("source");
        let target = root.join("target");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&target).unwrap();
        fs::write(source.join("taken"), b"original").unwrap();
        fs::write(target.join("taken"), b"existing").unwrap();
        fs::write(source.join("free"), b"contents").unwrap();

        let stopped = Progress::default();
        stopped.stop.store(true, Ordering::Relaxed);
        let planned = || Request {
            action: Action::Move(target.clone()),
            items: vec![
                Item {
                    idx: 1,
                    path: source.join("taken"),
                    expected_identity: None,
                },
                Item {
                    idx: 2,
                    path: source.join("free"),
                    expected_identity: None,
                },
            ],
        };
        assert!(run(planned(), &stopped).stopped);
        let outcome = run(planned(), &Progress::default());
        assert_eq!(outcome.completed, [2]);
        assert_eq!(outcome.failures.len(), 1);
        assert_eq!(fs::read(source.join("taken")).unwrap(), b"original");
        assert_eq!(fs::read(target.join("taken")).unwrap(), b"existing");
        assert_eq!(fs::read(target.join("free")).unwrap(), b"contents");
        assert!(move_to_folder(&root, &target).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn skips_replaced_items_and_avoids_selecting_children_twice() {
        use crate::scan::{Progress as ScanProgress, scan};

        let root = std::env::temp_dir().join(format!("dinv-stale-test-{}", std::process::id()));
        let parent = root.join("parent");
        let destination = root.join("destination");
        fs::create_dir_all(&parent).unwrap();
        fs::create_dir_all(&destination).unwrap();
        let original = parent.join("file");
        let replacement = parent.join("replacement");
        fs::write(&original, b"old").unwrap();
        fs::write(&replacement, b"new").unwrap();
        let tree = scan(&root, &ScanProgress::default()).unwrap();
        let parent_idx = tree.find_path(&parent).unwrap();
        let file_idx = tree.find_path(&original).unwrap();
        let selection = Selection {
            primary: Some(file_idx),
            anchor: Some(parent_idx),
            members: HashSet::from([parent_idx, file_idx]),
        };
        assert_eq!(selection.top_level(&tree), [parent_idx]);

        let item = Item::from_tree(&tree, file_idx);
        fs::rename(replacement, &original).unwrap();
        let outcome = run(
            Request {
                action: Action::Move(destination.clone()),
                items: vec![item],
            },
            &Progress::default(),
        );
        assert!(outcome.completed.is_empty());
        assert!(outcome.failures[0].contains("replaced since the scan"));
        assert_eq!(fs::read(original).unwrap(), b"new");
        assert!(!destination.join("file").exists());
        fs::remove_dir_all(root).unwrap();
    }
}
