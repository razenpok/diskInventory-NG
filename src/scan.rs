//! Filesystem scanning: builds an arena-allocated tree of files and folders
//! together with per-extension ("file kind") statistics.

use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::fs;
use std::io::ErrorKind;
use std::ops::{AddAssign, SubAssign};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

use rayon::prelude::*;

use crate::platform;

/// Kind index used for directories.
pub const NO_KIND: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SizeMetric {
    #[default]
    Allocated,
    Logical,
}

impl SizeMetric {
    pub fn label(self) -> &'static str {
        match self {
            Self::Allocated => "Size on Disk",
            Self::Logical => "Logical Size",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Sizes {
    pub allocated: u64,
    pub logical: u64,
}

impl Sizes {
    pub fn get(self, metric: SizeMetric) -> u64 {
        match metric {
            SizeMetric::Allocated => self.allocated,
            SizeMetric::Logical => self.logical,
        }
    }
}

impl AddAssign for Sizes {
    fn add_assign(&mut self, rhs: Self) {
        self.allocated += rhs.allocated;
        self.logical += rhs.logical;
    }
}

impl SubAssign for Sizes {
    fn sub_assign(&mut self, rhs: Self) {
        self.allocated -= rhs.allocated;
        self.logical -= rhs.logical;
    }
}

pub struct Node {
    pub name: OsString,
    pub parent: Option<usize>,
    /// Children, sorted by size (largest first) once the scan is finished.
    pub children: Vec<usize>,
    /// Sizes in bytes (recursive for directories).
    pub sizes: Sizes,
    pub is_dir: bool,
    pub read_error: bool,
    pub kind: u32,
    /// Number of files contained (1 for a file).
    pub files: u64,
    /// Modification time, seconds since the Unix epoch.
    pub mtime: i64,
}

pub struct KindStat {
    pub name: String,
    pub sizes: Sizes,
    pub count: u64,
    pub color: [u8; 3],
}

pub struct Tree {
    /// `nodes[0]` is the root; its `name` holds the full scanned path.
    pub nodes: Vec<Node>,
    /// Sorted by total size, largest first.
    pub kinds: Vec<KindStat>,
    pub unreadable_dirs: u64,
}

impl Tree {
    pub fn path(&self, mut idx: usize) -> PathBuf {
        let mut parts = Vec::new();
        loop {
            let n = &self.nodes[idx];
            parts.push(n.name.as_os_str());
            match n.parent {
                Some(p) => idx = p,
                None => break,
            }
        }
        parts.iter().rev().collect()
    }

    pub fn find_path(&self, path: &Path) -> Option<usize> {
        let relative = path.strip_prefix(Path::new(&self.nodes[0].name)).ok()?;
        relative.iter().try_fold(0, |parent, component| {
            self.nodes[parent].children.iter().copied().find(|&child| self.nodes[child].name == component)
        })
    }

    pub fn is_ancestor(&self, ancestor: usize, mut idx: usize) -> bool {
        loop {
            if idx == ancestor {
                return true;
            }
            match self.nodes[idx].parent {
                Some(p) => idx = p,
                None => return false,
            }
        }
    }

    pub fn kind_name(&self, idx: usize) -> &str {
        match self.nodes[idx].kind {
            NO_KIND => "Folder",
            k => &self.kinds[k as usize].name,
        }
    }

    /// Detaches a node (after it was deleted on disk) and fixes up all sizes
    /// and kind statistics.
    pub fn remove(&mut self, idx: usize, metric: SizeMetric) {
        let Some(parent) = self.nodes[idx].parent else { return };
        let (sizes, files) = (self.nodes[idx].sizes, self.nodes[idx].files);
        self.subtract_stats(vec![idx]);

        self.nodes[parent].children.retain(|&c| c != idx);
        let mut p = Some(parent);
        while let Some(i) = p {
            self.nodes[i].sizes -= sizes;
            self.nodes[i].files -= files;
            sort_children(&mut self.nodes, i, metric);
            p = self.nodes[i].parent;
        }
    }

    fn subtract_stats(&mut self, mut stack: Vec<usize>) {
        while let Some(i) = stack.pop() {
            let n = &self.nodes[i];
            self.unreadable_dirs -= u64::from(n.read_error);
            if n.kind != NO_KIND {
                let k = &mut self.kinds[n.kind as usize];
                k.sizes -= n.sizes;
                k.count -= 1;
            }
            stack.extend_from_slice(&n.children);
        }
    }

    pub fn sort_by_size(&mut self, metric: SizeMetric) {
        for idx in 0..self.nodes.len() {
            sort_children(&mut self.nodes, idx, metric);
        }
    }

    /// Updates a directory, retaining the indices of the nodes outside it.
    pub fn replace_subtree(&mut self, idx: usize, sub: Tree, metric: SizeMetric) {
        self.subtract_stats(self.nodes[idx].children.clone());
        self.unreadable_dirs -= u64::from(self.nodes[idx].read_error);
        self.unreadable_dirs += sub.unreadable_dirs;

        // Map the new scan's kinds onto ours, adding unknown ones.
        let mut by_name: HashMap<String, u32> =
            self.kinds.iter().enumerate().map(|(i, k)| (k.name.clone(), i as u32)).collect();
        let remap: Vec<u32> = sub
            .kinds
            .iter()
            .map(|k| {
                *by_name.entry(k.name.clone()).or_insert_with(|| {
                    let color = crate::kinds::color_for_rank(self.kinds.len());
                    self.kinds.push(KindStat { name: k.name.clone(), sizes: Sizes::default(), count: 0, color });
                    self.kinds.len() as u32 - 1
                })
            })
            .collect();
        for (k, stat) in sub.kinds.iter().enumerate() {
            let ours = &mut self.kinds[remap[k] as usize];
            ours.sizes += stat.sizes;
            ours.count += stat.count;
        }

        // Append the new nodes; sub index j (j ≥ 1) becomes offset + j.
        let (old_sizes, old_files) = (self.nodes[idx].sizes, self.nodes[idx].files);
        let offset = self.nodes.len() - 1;
        let mut nodes = sub.nodes.into_iter();
        let root = nodes.next().expect("scan always has a root");
        for mut n in nodes {
            n.parent = n.parent.map(|p| if p == 0 { idx } else { p + offset });
            for c in &mut n.children {
                *c += offset;
            }
            if n.kind != NO_KIND {
                n.kind = remap[n.kind as usize];
            }
            self.nodes.push(n);
        }
        let node = &mut self.nodes[idx];
        node.children = root.children.iter().map(|&c| c + offset).collect();
        node.sizes = root.sizes;
        node.files = root.files;
        node.mtime = root.mtime;
        node.read_error = root.read_error;

        if metric != SizeMetric::Allocated {
            sort_children(&mut self.nodes, idx, metric);
            for child in offset + 1..self.nodes.len() {
                sort_children(&mut self.nodes, child, metric);
            }
        }

        // Ancestors: adjust totals and keep children sorted by size.
        let mut p = self.nodes[idx].parent;
        while let Some(i) = p {
            let n = &mut self.nodes[i];
            n.sizes -= old_sizes;
            n.sizes += root.sizes;
            n.files = n.files - old_files + root.files;
            p = n.parent;
            sort_children(&mut self.nodes, i, metric);
        }
    }
}

fn sort_children(nodes: &mut [Node], idx: usize, metric: SizeMetric) {
    if nodes[idx].children.len() < 2 {
        return;
    }
    let mut children = std::mem::take(&mut nodes[idx].children);
    children.sort_by_key(|&child| std::cmp::Reverse(nodes[child].sizes.get(metric)));
    nodes[idx].children = children;
}

#[derive(Default)]
pub struct Progress {
    pub files: AtomicU64,
    pub bytes: AtomicU64,
    pub unreadable_dirs: AtomicU64,
    pub current: Mutex<String>,
    pub cancel: AtomicBool,
}


/// Result of scanning one directory entry, before it is flattened into the
/// arena. Built in parallel, one task per directory.
enum Entry {
    File { name: OsString, sizes: Sizes, mtime: i64 },
    Dir { name: OsString, mtime: i64, contents: Directory },
}

#[derive(Default)]
struct Directory {
    entries: Vec<Entry>,
    read_error: bool,
}

struct Walker<'a> {
    seen_inodes: Mutex<HashSet<(u64, u64)>>,
    scope: platform::ScanScope,
    progress: &'a Progress,
}

impl Walker<'_> {
    fn walk(&self, path: &Path) -> Directory {
        if self.progress.cancel.load(Ordering::Relaxed) {
            return Directory::default();
        }
        // Only a progress hint; never wait for other threads.
        if let Ok(mut cur) = self.progress.current.try_lock() {
            *cur = path.to_string_lossy().into_owned();
        }
        let Ok(entries) = fs::read_dir(path) else {
            self.progress.unreadable_dirs.fetch_add(1, Ordering::Relaxed);
            return Directory { read_error: true, ..Directory::default() };
        };

        let mut files = Vec::new();
        let mut dirs = Vec::new();
        let (mut count, mut bytes) = (0, 0);
        let mut read_error = false;
        for item in entries {
            if self.progress.cancel.load(Ordering::Relaxed) {
                return Directory::default();
            }
            let (entry, md) = match item.and_then(|entry| entry.metadata().map(|md| (entry, md))) {
                Ok(pair) => pair,
                Err(e) => {
                    read_error |= e.kind() != ErrorKind::NotFound;
                    continue;
                }
            };
            if !self.scope.contains(&md) {
                continue;
            }
            let name = entry.file_name();
            if md.is_dir() {
                let child_path = entry.path();
                if !platform::SKIP_DIRS.iter().any(|d| child_path == Path::new(d)) {
                    dirs.push((name, platform::mtime(&md), child_path));
                }
            } else {
                // Count hard-linked files only once.
                let sizes = match platform::hard_link_id(&md) {
                    Some(id) if !self.seen_inodes.lock().unwrap().insert(id) => Sizes::default(),
                    _ => Sizes { allocated: platform::disk_size(&md), logical: md.len() },
                };
                count += 1;
                bytes += sizes.allocated;
                files.push(Entry::File { name, sizes, mtime: platform::mtime(&md) });
            }
        }
        self.progress.files.fetch_add(count, Ordering::Relaxed);
        self.progress.bytes.fetch_add(bytes, Ordering::Relaxed);
        self.progress.unreadable_dirs.fetch_add(u64::from(read_error), Ordering::Relaxed);

        let subdirs: Vec<Entry> = dirs
            .into_par_iter()
            .map(|(name, mtime, p)| Entry::Dir { name, mtime, contents: self.walk(&p) })
            .collect();
        files.extend(subdirs);
        Directory { entries: files, read_error }
    }
}

struct Scanner {
    nodes: Vec<Node>,
    kind_map: HashMap<String, u32>,
    kinds: Vec<KindStat>,
}

/// Scans `root` recursively, using all CPU cores. Returns `None` if cancelled.
pub fn scan(root: &Path, progress: &Progress) -> Option<Tree> {
    let walk_root = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let md = fs::metadata(&walk_root).ok();
    let walker = Walker {
        seen_inodes: Mutex::new(HashSet::new()),
        scope: platform::ScanScope::new(&walk_root, md.as_ref()),
        progress,
    };
    let contents = walker.walk(&walk_root);
    if progress.cancel.load(Ordering::Relaxed) {
        return None;
    }

    let mut s = Scanner { nodes: Vec::new(), kind_map: HashMap::new(), kinds: Vec::new() };
    s.nodes.push(Node {
        name: root.as_os_str().to_owned(),
        parent: None,
        children: Vec::new(),
        sizes: Sizes::default(),
        is_dir: true,
        read_error: contents.read_error,
        kind: NO_KIND,
        files: 0,
        mtime: md.as_ref().map_or(0, platform::mtime),
    });
    s.add_children(0, contents.entries);
    Some(s.finish())
}

impl Scanner {
    fn kind_for(&mut self, name: &str) -> u32 {
        let key = match name.rsplit_once('.') {
            Some((stem, ext)) if !stem.is_empty() && !ext.is_empty() && ext.len() <= 12 => {
                format!(".{}", ext.to_lowercase())
            }
            _ => "(no extension)".to_owned(),
        };
        if let Some(&k) = self.kind_map.get(&key) {
            return k;
        }
        let k = self.kinds.len() as u32;
        self.kinds.push(KindStat { name: key.clone(), sizes: Sizes::default(), count: 0, color: [0; 3] });
        self.kind_map.insert(key, k);
        k
    }

    /// Flattens scanned entries into the arena below `idx`.
    fn add_children(&mut self, idx: usize, entries: Vec<Entry>) {
        for entry in entries {
            let child = self.nodes.len();
            match entry {
                Entry::File { name, sizes, mtime } => {
                    let kind = self.kind_for(&name.to_string_lossy());
                    let k = &mut self.kinds[kind as usize];
                    k.sizes += sizes;
                    k.count += 1;
                    self.nodes.push(Node {
                        name,
                        parent: Some(idx),
                        children: Vec::new(),
                        sizes,
                        is_dir: false,
                        read_error: false,
                        kind,
                        files: 1,
                        mtime,
                    });
                }
                Entry::Dir { name, mtime, contents } => {
                    self.nodes.push(Node {
                        name,
                        parent: Some(idx),
                        children: Vec::new(),
                        sizes: Sizes::default(),
                        is_dir: true,
                        read_error: contents.read_error,
                        kind: NO_KIND,
                        files: 0,
                        mtime,
                    });
                    self.add_children(child, contents.entries);
                }
            }
            let (sizes, files) = (self.nodes[child].sizes, self.nodes[child].files);
            let parent = &mut self.nodes[idx];
            parent.children.push(child);
            parent.sizes += sizes;
            parent.files += files;
        }
    }

    fn finish(mut self) -> Tree {
        // Sort children largest first (required by the treemap layout).
        for i in 0..self.nodes.len() {
            sort_children(&mut self.nodes, i, SizeMetric::Allocated);
        }

        // Order kinds by size and remap the indices stored in the nodes.
        let mut order: Vec<usize> = (0..self.kinds.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(self.kinds[i].sizes.allocated));
        let mut remap = vec![0u32; order.len()];
        for (new, &old) in order.iter().enumerate() {
            remap[old] = new as u32;
        }
        let mut unreadable_dirs = 0;
        for n in &mut self.nodes {
            unreadable_dirs += u64::from(n.read_error);
            if n.kind != NO_KIND {
                n.kind = remap[n.kind as usize];
            }
        }
        let mut old: Vec<Option<KindStat>> = self.kinds.into_iter().map(Some).collect();
        let mut kinds: Vec<KindStat> = order.iter().map(|&o| old[o].take().unwrap()).collect();
        for (rank, k) in kinds.iter_mut().enumerate() {
            k.color = crate::kinds::color_for_rank(rank);
        }

        Tree { nodes: self.nodes, kinds, unreadable_dirs }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(path: &Path, bytes: usize) {
        fs::write(path, vec![7u8; bytes]).unwrap();
    }

    fn find(tree: &Tree, name: &str) -> usize {
        tree.nodes.iter().position(|n| n.name == name).unwrap()
    }

    #[test]
    fn rescanning_a_subtree_matches_a_full_scan() {
        let root = std::env::temp_dir().join(format!("dinv-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("a/deep")).unwrap();
        fs::create_dir_all(root.join("b")).unwrap();
        write(&root.join("a/one.txt"), 10_000);
        write(&root.join("a/deep/two.bin"), 50_000);
        write(&root.join("b/three.txt"), 20_000);

        let mut tree = scan(&root, &Progress::default()).unwrap();
        tree.sort_by_size(SizeMetric::Logical);

        // Clean up and add something inside "a", then rescan only "a".
        fs::remove_file(root.join("a/deep/two.bin")).unwrap();
        write(&root.join("a/new.jpg"), 300_000);
        let a = find(&tree, "a");
        let sub = scan(&root.join("a"), &Progress::default()).unwrap();
        tree.replace_subtree(a, sub, SizeMetric::Logical);

        let full = scan(&root, &Progress::default()).unwrap();
        assert_eq!(tree.nodes[0].sizes, full.nodes[0].sizes);
        assert_eq!(tree.nodes[0].files, full.nodes[0].files);
        assert_eq!(tree.nodes[a].sizes, full.nodes[find(&full, "a")].sizes);
        // The biggest child comes first again.
        assert_eq!(tree.nodes[0].children[0], a);
        for name in [".txt", ".jpg", ".bin"] {
            let stats = |t: &Tree| t.kinds.iter().find(|k| k.name == name).map_or(
                (0, Sizes::default()), |k| (k.count, k.sizes));
            assert_eq!(stats(&tree), stats(&full), "{name}");
        }
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn missing_root_reports_a_read_error() {
        let root = std::env::temp_dir().join(format!("dinv-missing-root-{}", std::process::id()));
        assert!(!root.exists());
        let progress = Progress::default();
        let tree = scan(&root, &progress).unwrap();
        assert!(tree.nodes[0].read_error);
        assert_eq!(tree.unreadable_dirs, 1);
        assert_eq!(progress.unreadable_dirs.load(Ordering::Relaxed), 1);
    }

    #[cfg(unix)]
    #[test]
    fn scan_distinguishes_sparse_sizes() {
        let root = std::env::temp_dir().join(format!("dinv-sparse-test-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let sparse_path = root.join("sparse.bin");
        let byte_length = 8 * 1024 * 1024;
        fs::File::create(&sparse_path).unwrap().set_len(byte_length).unwrap();
        write(&root.join("allocated.txt"), 4096);

        let mut tree = scan(&root, &Progress::default()).unwrap();
        let sparse = tree.find_path(&sparse_path).unwrap();
        assert_eq!(tree.path(sparse), sparse_path);
        assert_eq!(tree.nodes[sparse].sizes.logical, byte_length);
        assert!(tree.nodes[sparse].sizes.allocated < byte_length);
        tree.sort_by_size(SizeMetric::Logical);
        assert_eq!(tree.nodes[0].children[0], sparse);
        assert!(crate::treemap::render(&tree, 0, 100, 100, SizeMetric::Logical).1.rects.contains_key(&sparse));
        fs::remove_dir_all(root).unwrap();
    }
}
