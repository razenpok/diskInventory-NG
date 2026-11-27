//! Find same-size candidates and verify copies by hashing their contents.

use std::collections::{HashMap, HashSet};
use std::fs::{self, Metadata, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver};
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
    candidates: Option<Arc<Vec<Group>>>,
    report: Option<Report>,
    job: Option<Job>,
    group: usize,
    verified: bool,
    message: Option<String>,
}

impl Finder {
    pub fn update(&mut self, generation: u64) {
        if self.generation != Some(generation) {
            *self = Self {
                generation: Some(generation),
                ..Self::default()
            };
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
                self.candidates = Some(Arc::new(candidates(tree)));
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
                ui.ctx().request_repaint_after(Duration::from_millis(100));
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
        if start && let Some(candidates) = self.candidates.clone() {
            self.message = None;
            let total = candidates.iter().map(|group| group.files.len()).sum();
            let progress = Arc::new(Progress::default());
            let work_progress = progress.clone();
            let (send, receiver) = mpsc::channel();
            std::thread::spawn(move || {
                let _ = send.send(verify(&candidates, &work_progress));
            });
            self.job = Some(Job {
                progress,
                receiver,
                total,
            });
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
        let groups = match (&self.report, self.verified) {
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
                &report.groups
            }
            _ => {
                let count = candidates.len();
                let groups = if count == 1 { "group" } else { "groups" };
                ui.label(format!("{count} {groups} of files with the same size"));
                candidates
            }
        };
        if groups.is_empty() {
            return None;
        }
        let row_height = ui.spacing().interact_size.y;
        egui::ScrollArea::vertical()
            .id_salt("duplicate_groups")
            .max_height(142.0)
            .show_rows(ui, row_height, groups.len(), |ui, range| {
                for idx in range {
                    let group = &groups[idx];
                    let first = group.files[0]
                        .path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy();
                    let label = format!(
                        "{} files · {} each · {first}",
                        group.files.len(),
                        ByteSize(group.logical)
                    );
                    ui.selectable_value(&mut self.group, idx, label);
                }
            });
        ui.separator();
        let mut selected = None;
        let files = &groups[self.group].files;
        egui::ScrollArea::vertical()
            .id_salt("duplicate_files")
            .max_height(185.0)
            .show_rows(ui, row_height, files.len(), |ui, range| {
                for file in &files[range] {
                    if ui
                        .selectable_label(false, file.path.to_string_lossy())
                        .clicked()
                    {
                        selected = Some(file.idx);
                    }
                }
            });
        selected
    }
}

fn candidates(tree: &Tree) -> Vec<Group> {
    let mut by_length = HashMap::<u64, Vec<usize>>::new();
    let mut seen = HashSet::new();
    for idx in tree.descendants(0) {
        let length = tree.entry_sizes(idx).logical;
        if tree.nodes[idx].is_regular()
            && length > 0
            && tree.hard_link_id(idx).is_none_or(|id| seen.insert(id))
        {
            by_length.entry(length).or_default().push(idx);
        }
    }
    let mut groups: Vec<_> = by_length
        .into_iter()
        .filter(|(_, files)| files.len() > 1)
        .map(|(logical, files)| Group {
            logical,
            hash: None,
            files: files
                .into_iter()
                .map(|idx| {
                    let path = tree.path(idx);
                    let path = std::path::absolute(&path).unwrap_or(path);
                    FileEntry {
                        idx,
                        path,
                        allocated: tree.entry_sizes(idx).allocated,
                        has_hard_links: tree.hard_link_id(idx).is_some(),
                    }
                })
                .collect(),
        })
        .collect();
    groups.sort_unstable_by_key(|group| std::cmp::Reverse(group.logical));
    groups
}

fn verify(candidates: &[Group], progress: &Progress) -> Option<Report> {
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
        fs::remove_file(root.join("gone")).unwrap();
        let report = verify(&possible, &Progress::default()).unwrap();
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
        let stopped = Progress::default();
        stopped.cancel.store(true, Ordering::Relaxed);
        assert!(verify(&possible, &stopped).is_none());
        fs::remove_dir_all(root).unwrap();
    }
}
