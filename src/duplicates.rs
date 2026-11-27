//! Find same-size candidates and verify copies by hashing their contents.

use std::collections::{HashMap, HashSet};
use std::fs::{self, Metadata, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Duration;

use bytesize::ByteSize;
use eframe::egui;
use sha2::{Digest, Sha256};

use crate::scan::Tree;

#[derive(Clone)]
struct FileEntry {
    idx: usize,
    path: PathBuf,
    allocated: u64,
    has_hard_links: bool,
}

#[derive(Clone)]
struct Group {
    logical: u64,
    files: Vec<FileEntry>,
    hash: Option<[u8; 32]>,
}

/// Files of the same length. A disk can have millions of these, so they
/// hold only node indices; paths are built for the group being shown or
/// verified.
struct Candidates {
    logical: u64,
    files: Vec<u32>,
}

/// Paths in flight to the verification thread at most, so a large scan
/// never has every candidate path in memory at once.
const VERIFY_AHEAD: u64 = 20_000;

impl Candidates {
    fn with_paths(&self, tree: &Tree) -> Group {
        let files = self
            .files
            .iter()
            .map(|&idx| {
                let idx = idx as usize;
                let path = tree.path(idx);
                FileEntry {
                    idx,
                    path: std::path::absolute(&path).unwrap_or(path),
                    allocated: tree.entry_sizes(idx).allocated,
                    has_hard_links: tree.hard_link_id(idx).is_some(),
                }
            })
            .collect();
        Group { logical: self.logical, files, hash: None }
    }
}

impl Group {
    fn savings(&self) -> u64 {
        let mut sizes = self.files.iter().map(|file| {
            if file.has_hard_links {
                0
            } else {
                file.allocated
            }
        });
        let first = sizes.next().unwrap_or_default();
        let (total, smallest) = sizes.fold((first, first), |(total, smallest), size| {
            (total.saturating_add(size), smallest.min(size))
        });
        total - smallest
    }
}

#[derive(Default)]
struct Progress {
    cancel: AtomicBool,
    files: AtomicU64,
    bytes: AtomicU64,
}

struct Job {
    progress: Arc<Progress>,
    receiver: Receiver<Option<Report>>,
    total: usize,
    /// Feeds candidate groups to the verification thread; dropped once all
    /// groups are sent.
    feed: Option<Sender<Group>>,
    next_group: usize,
    sent_files: u64,
}

impl Drop for Job {
    fn drop(&mut self) {
        self.progress.cancel.store(true, Ordering::Relaxed);
    }
}

#[derive(Default)]
struct Report {
    groups: Vec<Group>,
    skipped: usize,
}

#[derive(Default)]
pub struct Finder {
    generation: Option<u64>,
    candidates: Option<Vec<Candidates>>,
    report: Option<Report>,
    job: Option<Job>,
    group: usize,
    verified: bool,
    message: Option<String>,
}

impl Finder {
    pub fn update(&mut self, generation: u64, tree: Option<&Tree>) {
        if self.generation != Some(generation) {
            *self = Self {
                generation: Some(generation),
                ..Self::default()
            };
        }
        if let (Some(job), Some(candidates), Some(tree)) = (&mut self.job, &self.candidates, tree) {
            job.feed(candidates, tree);
        }
        let Some(job) = &self.job else { return };
        let result = match job.receiver.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.job = None;
                self.message = Some("Verification ended unexpectedly".into());
                return;
            }
        };
        self.job = None;
        if let Some(report) = result {
            self.report = Some(report);
            self.verified = true;
            self.group = 0;
        } else {
            self.message = Some("Verification cancelled".into());
        }
    }

    pub fn ui(&mut self, ctx: &egui::Context, tree: &Tree, open: &mut bool) -> Option<usize> {
        egui::Window::new("Duplicate Finder")
            .open(open)
            .default_width(570.0)
            .default_height(420.0)
            .show(ctx, |ui| self.contents(ui, tree))
            .and_then(|window| window.inner.flatten())
    }

    fn contents(&mut self, ui: &mut egui::Ui, tree: &Tree) -> Option<usize> {
        let mut start = false;
        let mut export = false;
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(self.job.is_none(), egui::Button::new("Find Candidates"))
                .clicked()
            {
                self.candidates = Some(candidates(tree));
                self.report = None;
                self.verified = false;
                self.group = 0;
                self.message = None;
            }
            start = ui
                .add_enabled(
                    self.job.is_none()
                        && self
                            .candidates
                            .as_ref()
                            .is_some_and(|groups| !groups.is_empty()),
                    egui::Button::new("Verify Contents"),
                )
                .clicked();
            if let Some(job) = &self.job {
                if ui.button("Cancel").clicked() {
                    job.progress.cancel.store(true, Ordering::Relaxed);
                }
                // Frequent frames keep the verification thread fed.
                ui.ctx().request_repaint_after(Duration::from_millis(if job.feed.is_some() { 16 } else { 100 }));
            }
            export = ui
                .add_enabled(
                    self.report
                        .as_ref()
                        .is_some_and(|report| !report.groups.is_empty()),
                    egui::Button::new("Export CSV…"),
                )
                .clicked();
        });
        if start && let Some(candidates) = &self.candidates {
            self.message = None;
            let total = candidates.iter().map(|group| group.files.len()).sum();
            let progress = Arc::new(Progress::default());
            let work_progress = progress.clone();
            let (send, receiver) = mpsc::channel();
            let (feed, groups) = mpsc::channel();
            std::thread::spawn(move || {
                let _ = send.send(verify(groups, &work_progress));
            });
            let mut job = Job { progress, receiver, total, feed: Some(feed), next_group: 0, sent_files: 0 };
            job.feed(candidates, tree);
            self.job = Some(job);
        }
        if export
            && let Some(report) = &self.report
            && let Some(path) = rfd::FileDialog::new()
                .set_file_name("duplicates.csv")
                .add_filter("CSV", &["csv"])
                .save_file()
        {
            self.message = export_report(&path, report)
                .err()
                .map(|error| format!("Could not export {}: {error}", path.display()));
        }
        if let Some(message) = &self.message {
            ui.label(message);
        }
        if let Some(job) = &self.job {
            let done = job.progress.files.load(Ordering::Relaxed);
            let bytes = job.progress.bytes.load(Ordering::Relaxed);
            ui.label(format!(
                "Checked {done} of {} files · {} read",
                job.total,
                ByteSize(bytes)
            ));
        }

        let candidates = self.candidates.as_deref()?;
        if self.report.is_some() {
            let previous = self.verified;
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.verified, false, "Same Size");
                ui.selectable_value(&mut self.verified, true, "Verified");
            });
            if previous != self.verified {
                self.group = 0;
            }
        }
        let verified = match (&self.report, self.verified) {
            (Some(report), true) => {
                let savings = report
                    .groups
                    .iter()
                    .fold(0_u64, |sum, group| sum.saturating_add(group.savings()));
                let count = report.groups.len();
                let groups = if count == 1 { "group" } else { "groups" };
                ui.label(format!(
                    "{count} verified {groups} · {} potential savings on disk",
                    ByteSize(savings)
                ));
                if report.skipped > 0 {
                    ui.label(format!(
                        "{} files changed or could not be read",
                        report.skipped
                    ));
                }
                Some(&report.groups)
            }
            _ => {
                let count = candidates.len();
                let groups = if count == 1 { "group" } else { "groups" };
                ui.label(format!("{count} {groups} of files with the same size"));
                None
            }
        };
        let group_count = verified.map_or(candidates.len(), Vec::len);
        if group_count == 0 {
            return None;
        }
        // Rows show one group at a time, so paths are built only for what
        // is on screen.
        let group_files = |idx: usize| -> (u64, Vec<usize>) {
            match verified {
                Some(groups) => (groups[idx].logical, groups[idx].files.iter().map(|file| file.idx).collect()),
                None => (candidates[idx].logical, candidates[idx].files.iter().map(|&idx| idx as usize).collect()),
            }
        };
        let row_height = ui.spacing().interact_size.y;
        egui::ScrollArea::vertical()
            .id_salt("duplicate_groups")
            .max_height(142.0)
            .show_rows(ui, row_height, group_count, |ui, range| {
                for idx in range {
                    let (logical, files) = group_files(idx);
                    let first = tree.name(files[0]).to_string_lossy();
                    let label = format!("{} files · {} each · {first}", files.len(), ByteSize(logical));
                    ui.selectable_value(&mut self.group, idx, label);
                }
            });
        ui.separator();
        let mut selected = None;
        let (_, files) = group_files(self.group.min(group_count - 1));
        egui::ScrollArea::vertical()
            .id_salt("duplicate_files")
            .max_height(185.0)
            .show_rows(ui, row_height, files.len(), |ui, range| {
                for &idx in &files[range] {
                    if ui.selectable_label(false, tree.path(idx).to_string_lossy()).clicked() {
                        selected = Some(idx);
                    }
                }
            });
        selected
    }
}

impl Job {
    /// Sends groups with their paths, staying `VERIFY_AHEAD` files ahead of
    /// the verification thread.
    fn feed(&mut self, candidates: &[Candidates], tree: &Tree) {
        let Some(feed) = &self.feed else { return };
        while self.next_group < candidates.len()
            && self.sent_files < self.progress.files.load(Ordering::Relaxed) + VERIFY_AHEAD
        {
            let group = &candidates[self.next_group];
            self.sent_files += group.files.len() as u64;
            self.next_group += 1;
            if feed.send(group.with_paths(tree)).is_err() {
                break;
            }
        }
        if self.next_group == candidates.len() {
            self.feed = None;
        }
    }
}

fn candidates(tree: &Tree) -> Vec<Candidates> {
    let mut by_length = HashMap::<u64, Vec<u32>>::new();
    let mut seen = HashSet::new();
    for idx in tree.descendants(0) {
        let length = tree.entry_sizes(idx).logical;
        if tree.nodes[idx].is_regular()
            && length > 0
            && tree.hard_link_id(idx).is_none_or(|id| seen.insert(id))
        {
            by_length.entry(length).or_default().push(idx as u32);
        }
    }
    let mut groups: Vec<_> = by_length
        .into_iter()
        .filter(|(_, files)| files.len() > 1)
        .map(|(logical, files)| Candidates { logical, files })
        .collect();
    groups.sort_unstable_by_key(|group| std::cmp::Reverse(group.logical));
    groups
}

fn verify(candidates: impl IntoIterator<Item = Group>, progress: &Progress) -> Option<Report> {
    let mut report = Report::default();
    let mut buffer = vec![0; 256 * 1024];
    for group in candidates {
        let mut by_hash = HashMap::<[u8; 32], Vec<FileEntry>>::new();
        for file in &group.files {
            if progress.cancel.load(Ordering::Relaxed) {
                return None;
            }
            match hash_file(&file.path, group.logical, progress, &mut buffer) {
                Ok(hash) => by_hash.entry(hash).or_default().push(file.clone()),
                Err(_) if progress.cancel.load(Ordering::Relaxed) => return None,
                Err(_) => report.skipped += 1,
            }
            progress.files.fetch_add(1, Ordering::Relaxed);
        }
        report.groups.extend(
            by_hash
                .into_iter()
                .filter(|(_, files)| files.len() > 1)
                .map(|(hash, mut files)| {
                    files.sort_unstable_by(|left, right| left.path.cmp(&right.path));
                    Group {
                        logical: group.logical,
                        files,
                        hash: Some(hash),
                    }
                }),
        );
    }
    report.groups.sort_unstable_by(|a, b| {
        b.savings()
            .cmp(&a.savings())
            .then_with(|| b.logical.cmp(&a.logical))
            .then_with(|| a.files[0].path.cmp(&b.files[0].path))
    });
    (!progress.cancel.load(Ordering::Relaxed)).then_some(report)
}

fn hash_file(
    path: &Path,
    length: u64,
    progress: &Progress,
    buffer: &mut [u8],
) -> io::Result<[u8; 32]> {
    let named = fs::symlink_metadata(path)?;
    if !named.is_file() || named.len() != length {
        return Err(io::Error::other("File changed since the scan"));
    }

    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let mut file = options.open(path)?;
    let before = file.metadata()?;
    if !same_file(&named, &before) {
        return Err(io::Error::other("File changed before verification"));
    }
    let mut hasher = Sha256::new();
    let mut remaining = length;
    while remaining > 0 {
        if progress.cancel.load(Ordering::Relaxed) {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "Verification cancelled",
            ));
        }
        let chunk = remaining.min(buffer.len() as u64) as usize;
        let bytes = file.read(&mut buffer[..chunk])?;
        if bytes == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "File shortened during verification",
            ));
        }
        remaining -= bytes as u64;
        progress.bytes.fetch_add(bytes as u64, Ordering::Relaxed);
        hasher.update(&buffer[..bytes]);
    }
    if !same_file(&before, &file.metadata()?) || !same_file(&before, &fs::symlink_metadata(path)?) {
        return Err(io::Error::other("File changed during verification"));
    }
    Ok(hasher.finalize().into())
}

fn same_file(a: &Metadata, b: &Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if a.dev() != b.dev()
            || a.ino() != b.ino()
            || a.ctime() != b.ctime()
            || a.ctime_nsec() != b.ctime_nsec()
        {
            return false;
        }
    }
    b.is_file() && a.len() == b.len() && a.modified().ok() == b.modified().ok()
}

fn export_report(path: &Path, report: &Report) -> io::Result<()> {
    crate::export::write_atomic(path, |writer| {
        writer.write_all(b"Group,Path,Logical Bytes,Allocated Bytes,SHA-256\r\n")?;
        for (idx, group) in report.groups.iter().enumerate() {
            let hash = group
                .hash
                .unwrap_or_default()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>();
            for file in &group.files {
                writeln!(
                    writer,
                    "{},\"{}\",{},{},{hash}\r",
                    idx + 1,
                    file.path.to_string_lossy().replace('"', "\"\""),
                    group.logical,
                    file.allocated
                )?;
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan;

    #[test]
    fn separates_equal_length_files_by_contents_and_skips_changed_paths() {
        let root = std::env::temp_dir().join(format!("dinv-dupes-test-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        for (name, data) in [
            ("original", b"copy"),
            ("other name", b"copy"),
            ("different", b"fake"),
            ("gone", b"gone"),
        ] {
            fs::write(root.join(name), data).unwrap();
        }
        #[cfg(unix)]
        fs::hard_link(root.join("original"), root.join("hard link")).unwrap();
        let tree = scan::scan(&root, &scan::Progress::default()).unwrap();
        let possible = candidates(&tree);
        assert_eq!(possible[0].files.len(), 4);
        let possible: Vec<Group> = possible.iter().map(|group| group.with_paths(&tree)).collect();
        fs::remove_file(root.join("gone")).unwrap();
        let report = verify(possible.clone(), &Progress::default()).unwrap();
        assert_eq!(report.skipped, 1);
        assert_eq!(report.groups.len(), 1);
        assert_eq!(report.groups[0].files.len(), 2);
        assert_eq!(report.groups[0].hash, Some(Sha256::digest(b"copy").into()));
        let csv = root.join("duplicates.csv");
        export_report(&csv, &report).unwrap();
        let output = fs::read_to_string(csv).unwrap();
        assert_eq!(output.lines().count(), 3);
        assert!(output.contains("other name"));
        assert!(!output.contains("different"));
        // The same groups, fed to a verification thread as the UI does.
        let tree = scan::scan(&root, &scan::Progress::default()).unwrap();
        let groups = candidates(&tree);
        let progress = Arc::new(Progress::default());
        let (feed, receiver) = mpsc::channel();
        let (_, results) = mpsc::channel();
        let mut job = Job { progress: progress.clone(), receiver: results, total: 0, feed: Some(feed), next_group: 0, sent_files: 0 };
        job.feed(&groups, &tree);
        assert!(job.feed.is_none(), "small scans are sent in one go");
        let fed = verify(receiver, &progress).unwrap();
        assert_eq!(fed.groups.len(), 1);
        assert_eq!(fed.groups[0].files.len(), 2);
        drop(job);

        let stopped = Progress::default();
        stopped.cancel.store(true, Ordering::Relaxed);
        assert!(verify(possible, &stopped).is_none());
        fs::remove_dir_all(root).unwrap();
    }
}
