//! Filesystem scanning: builds an arena-allocated tree of files and folders
//! together with per-extension ("file kind") statistics.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::fs;
use std::io::ErrorKind;
use std::num::NonZeroUsize;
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

#[derive(Default)]
pub struct Node {
    pub name: Box<OsStr>,
    parent: Option<NonZeroUsize>,
    /// Children, sorted by size (largest first) once the scan is finished.
    pub children: Box<[usize]>,
    /// Sizes in bytes (recursive for directories).
    pub sizes: Sizes,
    pub is_dir: bool,
    pub is_regular: bool,
    pub read_error: bool,
    pub kind: u32,
    /// Number of files contained (1 for a file).
    pub files: u64,
    /// Modification time, seconds since the Unix epoch.
    pub mtime: i64,
    pub details: Option<platform::EntryDetails>,
}

impl Node {
    pub fn parent(&self) -> Option<usize> {
        self.parent.map(|idx| idx.get() - 1)
    }

    pub(crate) fn set_parent(&mut self, parent: usize) {
        self.parent = Some(NonZeroUsize::new(parent + 1).unwrap());
    }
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
    hard_links: HashMap<usize, HardLink>,
    free_nodes: Vec<usize>,
}

type FileId = (u64, u64);

#[derive(Clone, Copy)]
struct HardLink {
    id: FileId,
    sizes: Sizes,
}

impl Tree {
    pub(crate) fn new(nodes: Vec<Node>, kinds: Vec<KindStat>, unreadable_dirs: u64) -> Self {
        Self { nodes, kinds, unreadable_dirs, hard_links: HashMap::new(), free_nodes: Vec::new() }
    }

    pub fn path(&self, mut idx: usize) -> PathBuf {
        let mut parts = Vec::new();
        loop {
            let n = &self.nodes[idx];
            parts.push(n.name.as_ref());
            match n.parent() {
                Some(p) => idx = p,
                None => break,
            }
        }
        parts.iter().rev().collect()
    }

    pub fn descendants(&self, idx: usize) -> impl Iterator<Item = usize> + '_ {
        let mut stack = vec![idx];
        std::iter::from_fn(move || {
            let idx = stack.pop()?;
            stack.extend(self.nodes[idx].children.iter().rev());
            Some(idx)
        })
        .skip(1)
    }

    pub fn entry_sizes(&self, idx: usize) -> Sizes {
        self.hard_links.get(&idx).map_or(self.nodes[idx].sizes, |link| link.sizes)
    }

    pub fn hard_link_id(&self, idx: usize) -> Option<(u64, u64)> {
        self.hard_links.get(&idx).map(|link| link.id)
    }

    pub fn find_path(&self, path: &Path) -> Option<usize> {
        let relative = path.strip_prefix(Path::new(&self.nodes[0].name)).ok()?;
        relative.iter().try_fold(0, |parent, component| {
            self.nodes[parent].children.iter().copied().find(|&child| self.nodes[child].name.as_ref() == component)
        })
    }

    pub fn is_ancestor(&self, ancestor: usize, mut idx: usize) -> bool {
        loop {
            if idx == ancestor {
                return true;
            }
            match self.nodes[idx].parent() {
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
        let Some(parent) = self.nodes[idx].parent() else { return };
        let (sizes, files) = (self.nodes[idx].sizes, self.nodes[idx].files);
        let removed_links = self.retire_nodes(vec![idx]);

        let mut siblings = std::mem::take(&mut self.nodes[parent].children).into_vec();
        siblings.retain(|&child| child != idx);
        self.nodes[parent].children = siblings.into_boxed_slice();
        let mut p = Some(parent);
        while let Some(i) = p {
            self.nodes[i].sizes -= sizes;
            self.nodes[i].files -= files;
            sort_children(&mut self.nodes, i, metric);
            p = self.nodes[i].parent();
        }
        if removed_links {
            self.rebalance_hard_links(metric);
        }
        self.trim_free_tail();
    }

    fn retire_nodes(&mut self, mut stack: Vec<usize>) -> bool {
        let mut removed_links = false;
        while let Some(i) = stack.pop() {
            let n = std::mem::take(&mut self.nodes[i]);
            self.unreadable_dirs -= u64::from(n.read_error);
            if n.kind != NO_KIND {
                let k = &mut self.kinds[n.kind as usize];
                k.sizes -= n.sizes;
                k.count -= 1;
                removed_links |= self.hard_links.remove(&i).is_some();
            }
            stack.extend(n.children.into_vec());
            self.free_nodes.push(i);
        }
        removed_links
    }

    fn trim_free_tail(&mut self) {
        let previous_len = self.nodes.len();
        while self.nodes.len() > 1 && self.nodes.last().is_some_and(|node| node.parent().is_none()) {
            self.nodes.pop();
        }
        if self.nodes.len() < previous_len {
            self.free_nodes.retain(|&idx| idx < self.nodes.len());
            if self.nodes.len() < self.nodes.capacity() / 2 {
                self.nodes.shrink_to_fit();
            }
        }
    }

    // Keep one accounting entry per inode. Moving the charge to another path
    // also updates the totals for that path's folders and extension.
    fn rebalance_hard_links(&mut self, metric: SizeMetric) {
        let mut owners = HashMap::<FileId, usize>::new();
        for (&idx, link) in &self.hard_links {
            let owner = owners.entry(link.id).or_insert(idx);
            *owner = (*owner).min(idx);
        }

        let mut changed_folders = HashSet::new();
        for (&idx, link) in &self.hard_links {
            let credited = if owners[&link.id] == idx { link.sizes } else { Sizes::default() };
            let node = &mut self.nodes[idx];
            let previous = node.sizes;
            if credited == previous {
                continue;
            }
            node.sizes = credited;
            let kind = &mut self.kinds[node.kind as usize];
            kind.sizes -= previous;
            kind.sizes += credited;
            let mut parent = node.parent();
            while let Some(idx) = parent {
                let folder = &mut self.nodes[idx];
                folder.sizes -= previous;
                folder.sizes += credited;
                changed_folders.insert(idx);
                parent = folder.parent();
            }
        }
        for idx in changed_folders {
            sort_children(&mut self.nodes, idx, metric);
        }
    }

    pub fn sort_by_size(&mut self, metric: SizeMetric) {
        for idx in 0..self.nodes.len() {
            sort_children(&mut self.nodes, idx, metric);
        }
    }

    /// Updates a directory, retaining the indices of the nodes outside it.
    pub fn replace_subtree(&mut self, idx: usize, sub: Tree, metric: SizeMetric) {
        debug_assert!(sub.free_nodes.is_empty(), "replacement tree must come from a fresh scan");
        let children = std::mem::take(&mut self.nodes[idx].children);
        let removed_links = self.retire_nodes(children.into_vec());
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

        // Reuse slots freed by earlier scans and removals. Index zero in the
        // incoming tree maps to the existing directory in this tree.
        let (old_sizes, old_files) = (self.nodes[idx].sizes, self.nodes[idx].files);
        let descendants = sub.nodes.len() - 1;
        let reusable = self.free_nodes.len().min(descendants);
        let mut slots = Vec::with_capacity(sub.nodes.len());
        slots.push(idx);
        slots.extend(self.free_nodes.drain(self.free_nodes.len() - reusable..));
        let append = self.nodes.len()..self.nodes.len() + descendants - reusable;
        slots.extend(append.clone());
        self.nodes.resize_with(append.end, Node::default);
        let mut nodes = sub.nodes.into_iter();
        let mut root = nodes.next().expect("scan always has a root");
        for (&slot, mut n) in slots[1..].iter().zip(nodes) {
            n.set_parent(slots[n.parent().expect("scan node has a parent")]);
            for c in &mut n.children {
                *c = slots[*c];
            }
            if n.kind != NO_KIND {
                n.kind = remap[n.kind as usize];
            }
            self.nodes[slot] = n;
        }
        for c in &mut root.children {
            *c = slots[*c];
        }
        let node = &mut self.nodes[idx];
        node.children = root.children;
        node.sizes = root.sizes;
        node.files = root.files;
        node.mtime = root.mtime;
        node.details = root.details;
        node.read_error = root.read_error;

        if metric != SizeMetric::Allocated {
            for &child in &slots {
                sort_children(&mut self.nodes, child, metric);
            }
        }

        // Ancestors: adjust totals and keep children sorted by size.
        let mut p = self.nodes[idx].parent();
        while let Some(i) = p {
            let n = &mut self.nodes[i];
            n.sizes -= old_sizes;
            n.sizes += root.sizes;
            n.files = n.files - old_files + root.files;
            p = n.parent();
            sort_children(&mut self.nodes, i, metric);
        }

        let fresh_links: HashMap<_, _> = sub.hard_links.values().map(|link| (link.id, link.sizes)).collect();
        if !fresh_links.is_empty() {
            for link in self.hard_links.values_mut() {
                if let Some(&sizes) = fresh_links.get(&link.id) {
                    link.sizes = sizes;
                }
            }
            self.hard_links.extend(sub.hard_links.into_iter().map(|(id, link)| (slots[id], link)));
        }
        if removed_links || !fresh_links.is_empty() {
            self.rebalance_hard_links(metric);
        }
        self.trim_free_tail();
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


// Bound the temporary entries a worker keeps, even for a very wide folder.
const BATCH_SIZE: usize = 256;

struct PendingNode {
    node: Node,
    path: Option<PathBuf>,
    hard_link: Option<FileId>,
}

struct Walker<'a> {
    scanner: Mutex<Scanner>,
    scope: platform::ScanScope,
    progress: &'a Progress,
}

impl Walker<'_> {
    fn walk(&self, idx: usize, path: &Path) {
        if self.progress.cancel.load(Ordering::Relaxed) {
            return;
        }
        if let Ok(mut current) = self.progress.current.try_lock() {
            *current = path.to_string_lossy().into_owned();
        }
        let Ok(entries) = fs::read_dir(path) else {
            self.progress.unreadable_dirs.fetch_add(1, Ordering::Relaxed);
            self.scanner.lock().unwrap().nodes[idx].read_error = true;
            return;
        };

        let mut children = Vec::new();
        let mut directories = Vec::new();
        let mut batch = Vec::new();
        let mut read_error = false;
        for item in entries {
            if self.progress.cancel.load(Ordering::Relaxed) {
                return;
            }
            let (entry, metadata) = match item.and_then(|entry| entry.metadata().map(|md| (entry, md))) {
                Ok(pair) => pair,
                Err(error) => {
                    read_error |= error.kind() != ErrorKind::NotFound;
                    continue;
                }
            };
            if !self.scope.contains(&metadata) {
                continue;
            }

            let is_dir = metadata.is_dir();
            let directory = is_dir.then(|| entry.path());
            if directory.as_deref().is_some_and(|path| {
                platform::SKIP_DIRS.iter().any(|skip| path == Path::new(skip))
            }) {
                continue;
            }
            let sizes = if is_dir {
                Sizes::default()
            } else {
                Sizes { allocated: platform::disk_size(&metadata), logical: metadata.len() }
            };
            let mut node = Node {
                name: entry.file_name().into_boxed_os_str(),
                sizes,
                is_dir,
                is_regular: metadata.is_file(),
                kind: NO_KIND,
                files: u64::from(!is_dir),
                mtime: platform::mtime(&metadata),
                details: platform::entry_details(&metadata),
                ..Node::default()
            };
            node.set_parent(idx);
            let hard_link = if is_dir { None } else { platform::hard_link_id(&metadata) };
            batch.push(PendingNode { node, path: directory, hard_link });
            if batch.len() == BATCH_SIZE {
                self.flush(&mut batch, &mut children, &mut directories);
            }
        }
        self.flush(&mut batch, &mut children, &mut directories);
        {
            let mut scanner = self.scanner.lock().unwrap();
            scanner.nodes[idx].children = children.into_boxed_slice();
            scanner.nodes[idx].read_error = read_error;
        }
        self.progress.unreadable_dirs.fetch_add(u64::from(read_error), Ordering::Relaxed);
        directories.into_par_iter().for_each(|(child, path)| self.walk(child, &path));
    }

    fn flush(
        &self,
        batch: &mut Vec<PendingNode>,
        children: &mut Vec<usize>,
        directories: &mut Vec<(usize, PathBuf)>,
    ) {
        if batch.is_empty() {
            return;
        }
        let (files, bytes) = {
            let mut scanner = self.scanner.lock().unwrap();
            let (mut files, mut bytes) = (0, 0);
            for pending in batch.drain(..) {
                let idx = scanner.nodes.len();
                let PendingNode { mut node, path, hard_link } = pending;
                if let Some(path) = path {
                    directories.push((idx, path));
                } else {
                    scanner.count_file(idx, &mut node, hard_link);
                    files += 1;
                    bytes += node.sizes.allocated;
                }
                children.push(idx);
                scanner.nodes.push(node);
            }
            (files, bytes)
        };
        self.progress.files.fetch_add(files, Ordering::Relaxed);
        self.progress.bytes.fetch_add(bytes, Ordering::Relaxed);
    }
}

#[derive(Default)]
struct Scanner {
    nodes: Vec<Node>,
    kind_map: HashMap<String, u32>,
    kinds: Vec<KindStat>,
    hard_links: HashMap<usize, HardLink>,
    credited_links: HashSet<FileId>,
}

/// Scans the root in parallel, building the final arena one batch at a time.
pub fn scan(root: &Path, progress: &Progress) -> Option<Tree> {
    let walk_root = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let metadata = fs::metadata(&walk_root).ok();
    let scope = platform::ScanScope::new(&walk_root, metadata.as_ref());
    let mut scanner = Scanner::default();
    scanner.nodes.push(Node {
        name: Box::from(root.as_os_str()),
        is_dir: true,
        kind: NO_KIND,
        mtime: metadata.as_ref().map_or(0, platform::mtime),
        details: metadata.as_ref().and_then(platform::entry_details),
        ..Node::default()
    });
    let walker = Walker { scanner: Mutex::new(scanner), scope, progress };
    walker.walk(0, &walk_root);
    if progress.cancel.load(Ordering::Relaxed) {
        return None;
    }
    let tree = walker.scanner.into_inner().unwrap().finish();
    (!progress.cancel.load(Ordering::Relaxed)).then_some(tree)
}

impl Scanner {
    fn count_file(&mut self, idx: usize, node: &mut Node, hard_link: Option<FileId>) {
        if let Some(id) = hard_link {
            self.hard_links.insert(idx, HardLink { id, sizes: node.sizes });
            if !self.credited_links.insert(id) {
                node.sizes = Sizes::default();
            }
        }
        node.kind = self.kind_for(&node.name.to_string_lossy());
        let kind = &mut self.kinds[node.kind as usize];
        kind.sizes += node.sizes;
        kind.count += 1;
    }

    fn kind_for(&mut self, name: &str) -> u32 {
        let key = match name.rsplit_once('.') {
            Some((stem, ext)) if !stem.is_empty() && !ext.is_empty() && ext.len() <= 12 => {
                if ext.bytes().all(|byte| byte.is_ascii() && !byte.is_ascii_uppercase()) {
                    Cow::Borrowed(ext)
                } else {
                    Cow::Owned(ext.to_lowercase())
                }
            }
            _ => Cow::Borrowed(""),
        };
        if let Some(&kind) = self.kind_map.get(key.as_ref()) {
            return kind;
        }
        let kind = self.kinds.len() as u32;
        let name = if key.is_empty() { "(no extension)".into() } else { format!(".{key}") };
        self.kinds.push(KindStat { name, sizes: Sizes::default(), count: 0, color: [0; 3] });
        self.kind_map.insert(key.into_owned(), kind);
        kind
    }

    fn finish(mut self) -> Tree {
        // Every parent was inserted before its children. Walking backwards
        // gives each folder its full totals before adding them to its parent.
        for idx in (1..self.nodes.len()).rev() {
            let node = &self.nodes[idx];
            let (sizes, files) = (node.sizes, node.files);
            let parent = node.parent().expect("scan node has a parent");
            self.nodes[parent].sizes += sizes;
            self.nodes[parent].files += files;
        }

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

        Tree { nodes: self.nodes, kinds, unreadable_dirs, hard_links: self.hard_links, free_nodes: Vec::new() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(path: &Path, bytes: usize) {
        fs::write(path, vec![7u8; bytes]).unwrap();
    }

    fn find(tree: &Tree, name: &str) -> usize {
        tree.nodes.iter().position(|n| n.name.as_ref() == name).unwrap()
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
    fn repeated_rescans_reuse_slots_and_release_removed_entries() {
        let root = std::env::temp_dir().join(format!("dinv-reuse-test-{}", std::process::id()));
        let folder = root.join("replace");
        let unchanged = root.join("keep.txt");
        fs::create_dir_all(&folder).unwrap();
        write(&unchanged, 12);
        for file in 0..BATCH_SIZE + 3 {
            write(&folder.join(format!("{file}.LOG")), file % 17);
        }

        let rescan = |path: &Path| scan(path, &Progress::default()).unwrap();
        let mut tree = rescan(&root);
        let parent = tree.find_path(&folder).unwrap();
        let kept_idx = tree.find_path(&unchanged).unwrap();
        let original_slots = tree.nodes.len();
        let original_capacity = tree.nodes.capacity();
        for _ in 0..10 {
            tree.replace_subtree(parent, rescan(&folder), SizeMetric::Allocated);
            assert_eq!(tree.nodes.len(), original_slots);
            assert_eq!(tree.nodes.capacity(), original_capacity);
            assert_eq!(tree.find_path(&unchanged), Some(kept_idx));
            assert_eq!(tree.nodes[parent].files, (BATCH_SIZE + 3) as u64);
            assert_eq!(tree.kinds.iter().find(|kind| kind.name == ".log").unwrap().count, (BATCH_SIZE + 3) as u64);
        }

        fs::remove_dir_all(&folder).unwrap();
        tree.remove(parent, SizeMetric::Allocated);
        assert_eq!(tree.nodes[0].sizes, rescan(&root).nodes[0].sizes);
        assert_eq!(tree.find_path(&folder), None);
        assert_eq!(tree.find_path(&unchanged), Some(kept_idx));
        assert!(tree.nodes.len() < original_slots);
        fs::remove_dir_all(root).unwrap();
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
    fn updates_hard_link_charges_across_folders() {
        let root = std::env::temp_dir().join(format!("dinv-links-test-{}", std::process::id()));
        let a = root.join("a");
        let b = root.join("b");
        fs::create_dir_all(&a).unwrap();
        fs::create_dir_all(&b).unwrap();
        let first = a.join("original.txt");
        let second = b.join("alias.bin");
        write(&first, 4096);
        fs::hard_link(&first, &second).unwrap();

        let fresh_scan = |path: &Path| scan(path, &Progress::default()).unwrap();
        let mut tree = fresh_scan(&root);
        assert_eq!(tree.nodes[0].sizes.logical, 4096);
        assert_eq!(tree.nodes[0].files, 2);
        let a_idx = tree.find_path(&a).unwrap();
        write(&second, 12_000);
        tree.replace_subtree(a_idx, fresh_scan(&a), SizeMetric::Logical);
        assert_eq!(tree.nodes[0].sizes, fresh_scan(&root).nodes[0].sizes);

        let credited = [first, second].into_iter().find(|path| {
            tree.nodes[tree.find_path(path).unwrap()].sizes.logical > 0
        }).unwrap();
        let credited_idx = tree.find_path(&credited).unwrap();
        fs::remove_file(credited).unwrap();
        tree.remove(credited_idx, SizeMetric::Logical);
        assert_eq!(tree.nodes[0].files, 1);
        assert_eq!(tree.nodes[0].sizes, fresh_scan(&root).nodes[0].sizes);
        assert_eq!(tree.kinds.iter().map(|kind| kind.sizes.logical).sum::<u64>(), 12_000);
        fs::remove_dir_all(root).unwrap();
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
        assert!(crate::treemap::render(&tree, 0, 100, 100, SizeMetric::Logical, None).1.rects.contains_key(&sparse));
        fs::remove_dir_all(root).unwrap();
    }
}
