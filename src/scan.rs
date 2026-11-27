//! Filesystem scanning: builds an arena-allocated tree of files and folders
//! together with per-extension ("file kind") statistics.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::ffi::{OsStr, OsString};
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

/// Marks a missing parent, child or sibling link.
const NONE: u32 = u32::MAX;
/// Marks a node without owner, permission and identity details.
const NO_OWNER: u16 = u16::MAX;
const IS_DIR: u8 = 1;
const IS_REGULAR: u8 = 2;
const READ_ERROR: u8 = 4;

/// One file or folder. A scan holds millions of these, so each is kept to
/// 64 bytes: names live in the tree's shared name buffer, children are
/// linked through `first_child` and `next_sibling`, and the few distinct
/// (device, owner, group) triples are stored once per tree.
#[derive(Clone)]
pub struct Node {
    /// Sizes in bytes (recursive for directories).
    sizes: Sizes,
    ino: u64,
    name: u32,
    parent: u32,
    /// Children are sorted by size (largest first) once the scan is finished.
    first_child: u32,
    next_sibling: u32,
    kind: u32,
    /// Number of files contained (1 for a file).
    files: u32,
    links: u32,
    /// Modification time, seconds since the Unix epoch, or 0 if unknown.
    mtime: u32,
    mode: u16,
    owner: u16,
    flags: u8,
    storage: Option<platform::Storage>,
}

const _: () = assert!(std::mem::size_of::<Node>() <= 64);

impl Default for Node {
    fn default() -> Self {
        Self {
            sizes: Sizes::default(),
            ino: 0,
            name: 0,
            parent: NONE,
            first_child: NONE,
            next_sibling: NONE,
            kind: 0,
            files: 0,
            links: 0,
            mtime: 0,
            mode: 0,
            owner: NO_OWNER,
            flags: 0,
            storage: None,
        }
    }
}

impl Node {
    pub fn parent(&self) -> Option<usize> {
        (self.parent != NONE).then_some(self.parent as usize)
    }

    pub fn is_dir(&self) -> bool {
        self.flags & IS_DIR != 0
    }

    pub fn is_regular(&self) -> bool {
        self.flags & IS_REGULAR != 0
    }

    pub fn read_error(&self) -> bool {
        self.flags & READ_ERROR != 0
    }

    /// The node's file kind, or [`NO_KIND`] for a folder.
    pub fn kind(&self) -> u32 {
        self.kind
    }

    pub fn mtime(&self) -> i64 {
        i64::from(self.mtime)
    }

    fn set_read_error(&mut self, read_error: bool) {
        self.flags = self.flags & !READ_ERROR | if read_error { READ_ERROR } else { 0 };
    }

    fn has_children(&self) -> bool {
        self.first_child != NONE
    }
}

/// Converts an arena position to a link. The tree holds at most `NONE - 1`
/// nodes, far more than any file system.
fn link_id(idx: usize) -> u32 {
    u32::try_from(idx).ok().filter(|&id| id != NONE).expect("more than four billion files and folders")
}

/// Makes `children` the child list of `parent`, in that order.
fn link_children(nodes: &mut [Node], parent: usize, children: &[u32]) {
    nodes[parent].first_child = children.first().copied().unwrap_or(NONE);
    for pair in children.windows(2) {
        nodes[pair[0] as usize].next_sibling = pair[1];
    }
    if let Some(&last) = children.last() {
        nodes[last as usize].next_sibling = NONE;
    }
}

fn child_links(nodes: &[Node], parent: usize) -> Vec<u32> {
    let mut children = Vec::new();
    let mut next = nodes[parent].first_child;
    while next != NONE {
        children.push(next);
        next = nodes[next as usize].next_sibling;
    }
    children
}

/// What a scan learns about one entry, before it is packed into a [`Node`].
struct Entry {
    name: OsString,
    /// Hashed by the worker that read the entry, outside the scan lock.
    name_hash: u64,
    sizes: Sizes,
    is_dir: bool,
    is_regular: bool,
    mtime: i64,
    details: Option<platform::EntryDetails>,
}

/// File names, stored back to back so millions of short names don't each
/// need their own allocation. Each name is a LEB128 length followed by its
/// bytes, so a node needs only the starting offset.
#[derive(Default)]
struct Names {
    bytes: Vec<u8>,
    /// Bytes no longer referenced by any node, reclaimed by `compact`. Names
    /// can be shared, so this may overcount; compacting resets it.
    garbage: usize,
    /// Lets repeats like `index.js` share one copy. Kept only while a buffer
    /// is being built.
    index: Option<NameIndex>,
}

/// Open-addressing set of name offsets: 4 bytes a slot, at most half full.
#[derive(Default)]
struct NameIndex {
    slots: Slots,
    len: usize,
}

/// The index's slot array. On Unix it is mapped straight from the system,
/// so it is returned the moment the index is dropped: macOS keeps freed
/// large heap blocks dirty in its allocator cache, which would leave the
/// index's memory charged to the app after every scan.
#[cfg(unix)]
struct Slots {
    ptr: std::ptr::NonNull<u32>,
    len: usize,
}

#[cfg(unix)]
impl Slots {
    fn new(len: usize) -> Self {
        let bytes = len * std::mem::size_of::<u32>();
        // SAFETY: an anonymous private mapping with no address hint.
        let ptr = unsafe {
            libc::mmap(std::ptr::null_mut(), bytes, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0)
        };
        assert!(ptr != libc::MAP_FAILED, "out of memory for the name index");
        let mut slots = Self { ptr: std::ptr::NonNull::new(ptr.cast()).expect("mmap returned null"), len };
        slots.fill(EMPTY_SLOT);
        slots
    }
}

#[cfg(unix)]
impl Default for Slots {
    fn default() -> Self {
        Self { ptr: std::ptr::NonNull::dangling(), len: 0 }
    }
}

#[cfg(unix)]
impl Drop for Slots {
    fn drop(&mut self) {
        if self.len > 0 {
            // SAFETY: the mapping was created by `new` with this length.
            unsafe { libc::munmap(self.ptr.as_ptr().cast(), self.len * std::mem::size_of::<u32>()) };
        }
    }
}

#[cfg(unix)]
impl std::ops::Deref for Slots {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        // SAFETY: `ptr` points to `len` initialised u32s owned by `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

#[cfg(unix)]
impl std::ops::DerefMut for Slots {
    fn deref_mut(&mut self) -> &mut [u32] {
        // SAFETY: as in `deref`, and `&mut self` makes the access unique.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

// SAFETY: `Slots` owns its mapping exclusively, like a `Vec<u32>`.
#[cfg(unix)]
unsafe impl Send for Slots {}

#[cfg(not(unix))]
#[derive(Default)]
struct Slots(Vec<u32>);

#[cfg(not(unix))]
impl Slots {
    fn new(len: usize) -> Self {
        Self(vec![EMPTY_SLOT; len])
    }
}

#[cfg(not(unix))]
impl std::ops::Deref for Slots {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        &self.0
    }
}

#[cfg(not(unix))]
impl std::ops::DerefMut for Slots {
    fn deref_mut(&mut self) -> &mut [u32] {
        &mut self.0
    }
}

const EMPTY_SLOT: u32 = u32::MAX;

fn name_hash(bytes: &[u8]) -> u64 {
    use std::hash::Hasher;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    hasher.write(bytes);
    hasher.finish()
}

/// The name stored at `start`, and the bytes it takes including its length.
fn stored_name(buffer: &[u8], start: u32) -> (&[u8], usize) {
    let (mut len, mut at, mut shift) = (0usize, start as usize, 0);
    loop {
        let byte = buffer[at];
        len |= usize::from(byte & 0x7f) << shift;
        at += 1;
        shift += 7;
        if byte < 0x80 {
            break;
        }
    }
    (&buffer[at..at + len], at + len - start as usize)
}

fn store_name(buffer: &mut Vec<u8>, name: &[u8]) -> u32 {
    let start = u32::try_from(buffer.len()).ok().filter(|&start| start != EMPTY_SLOT).expect("file names exceed 4 GiB");
    let mut len = name.len();
    while len >= 0x80 {
        buffer.push(len as u8 | 0x80);
        len >>= 7;
    }
    buffer.push(len as u8);
    buffer.extend_from_slice(name);
    start
}

impl Names {
    fn indexed() -> Self {
        Self { index: Some(NameIndex::default()), ..Self::default() }
    }

    fn push(&mut self, name: &OsStr) -> u32 {
        let bytes = name.as_encoded_bytes();
        self.intern(bytes, name_hash(bytes))
    }

    /// Returns where `name` is stored, reusing an earlier copy while the
    /// buffer is indexed.
    fn intern(&mut self, name: &[u8], hash: u64) -> u32 {
        let Some(index) = &mut self.index else { return store_name(&mut self.bytes, name) };
        if index.len * 2 >= index.slots.len() {
            index.grow(&self.bytes);
        }
        let mask = index.slots.len() - 1;
        let mut slot = hash as usize & mask;
        while index.slots[slot] != EMPTY_SLOT {
            if stored_name(&self.bytes, index.slots[slot]).0 == name {
                return index.slots[slot];
            }
            slot = (slot + 1) & mask;
        }
        let start = store_name(&mut self.bytes, name);
        index.slots[slot] = start;
        index.len += 1;
        start
    }

    fn get(&self, node: &Node) -> &OsStr {
        let bytes = stored_name(&self.bytes, node.name).0;
        // SAFETY: every name is a complete `as_encoded_bytes` copy of an
        // `OsStr` made on this platform, and is only ever moved whole.
        unsafe { OsStr::from_encoded_bytes_unchecked(bytes) }
    }

    /// Bytes a node's name takes, for garbage accounting.
    fn stored_len(&self, node: &Node) -> usize {
        stored_name(&self.bytes, node.name).1
    }

    /// Drops unreferenced bytes once they make up half of the buffer, and
    /// shares repeated names again.
    fn compact(&mut self, nodes: &mut [Node]) {
        if self.garbage <= self.bytes.len() / 2 {
            return;
        }
        let mut fresh = Names::indexed();
        for node in nodes {
            let name = stored_name(&self.bytes, node.name).0;
            node.name = fresh.intern(name, name_hash(name));
        }
        self.bytes = fresh.bytes;
        self.garbage = 0;
    }
}

impl NameIndex {
    fn grow(&mut self, buffer: &[u8]) {
        let capacity = (self.slots.len() * 2).max(1024);
        let mut slots = Slots::new(capacity);
        for &start in self.slots.iter().filter(|&&start| start != EMPTY_SLOT) {
            let mut slot = name_hash(stored_name(buffer, start).0) as usize & (capacity - 1);
            while slots[slot] != EMPTY_SLOT {
                slot = (slot + 1) & (capacity - 1);
            }
            slots[slot] = start;
        }
        self.slots = slots;
    }
}

/// The distinct (device, owner, group) triples of a tree.
#[derive(Default)]
struct Owners {
    list: Vec<(u64, u32, u32)>,
    index: HashMap<(u64, u32, u32), u16>,
}

impl Owners {
    /// More than 65,535 distinct triples is not a real file system; past
    /// that, entries are shown without owner details.
    fn intern(&mut self, owner: (u64, u32, u32)) -> u16 {
        if let Some(&id) = self.index.get(&owner) {
            return id;
        }
        let Ok(id) = u16::try_from(self.list.len()) else { return NO_OWNER };
        if id == NO_OWNER {
            return NO_OWNER;
        }
        self.list.push(owner);
        self.index.insert(owner, id);
        id
    }
}

pub struct KindStat {
    pub name: String,
    pub sizes: Sizes,
    pub count: u64,
    pub color: [u8; 3],
}

pub struct Tree {
    /// `nodes[0]` is the root; its name holds the full scanned path.
    pub nodes: Vec<Node>,
    names: Names,
    owners: Owners,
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
    fn empty(kinds: Vec<KindStat>) -> Self {
        Self {
            nodes: Vec::new(),
            names: Names::default(),
            owners: Owners::default(),
            kinds,
            unreadable_dirs: 0,
            hard_links: HashMap::new(),
            free_nodes: Vec::new(),
        }
    }

    /// Starts a hand-built tree (the app icon and tests) with an empty root
    /// folder.
    pub(crate) fn synthetic(kinds: Vec<KindStat>) -> Self {
        let mut tree = Self::empty(kinds);
        let name = tree.names.push(OsStr::new(""));
        tree.nodes.push(Node { name, flags: IS_DIR, kind: NO_KIND, ..Node::default() });
        tree
    }

    /// Adds a file, or a folder when `kind` is [`NO_KIND`], after the
    /// existing children of `parent`, and adds its size and file count to
    /// every folder above it.
    pub(crate) fn push_child(&mut self, parent: usize, name: &str, sizes: Sizes, kind: u32) -> usize {
        let idx = self.nodes.len();
        let name = self.names.push(OsStr::new(name));
        let is_dir = kind == NO_KIND;
        self.nodes.push(Node {
            sizes,
            name,
            parent: link_id(parent),
            kind,
            files: u32::from(!is_dir),
            flags: if is_dir { IS_DIR } else { IS_REGULAR },
            ..Node::default()
        });
        let mut children = child_links(&self.nodes, parent);
        children.push(link_id(idx));
        link_children(&mut self.nodes, parent, &children);
        let files = u32::from(!is_dir);
        let mut folder = Some(parent);
        while let Some(f) = folder {
            self.nodes[f].sizes += sizes;
            self.nodes[f].files += files;
            folder = self.nodes[f].parent();
        }
        idx
    }

    pub fn name(&self, idx: usize) -> &OsStr {
        self.names.get(&self.nodes[idx])
    }

    pub fn children(&self, idx: usize) -> impl Iterator<Item = usize> + '_ {
        let mut next = self.nodes[idx].first_child;
        std::iter::from_fn(move || {
            let child = (next != NONE).then_some(next as usize)?;
            next = self.nodes[child].next_sibling;
            Some(child)
        })
    }

    /// Credited sizes: recursive for folders, and zero for all but one path
    /// of a hard-linked file.
    pub fn sizes(&self, idx: usize) -> Sizes {
        self.nodes[idx].sizes
    }

    pub fn size(&self, idx: usize, metric: SizeMetric) -> u64 {
        self.sizes(idx).get(metric)
    }

    /// Number of files contained, 1 for a file.
    pub fn files(&self, idx: usize) -> u64 {
        u64::from(self.nodes[idx].files)
    }

    pub fn kind(&self, idx: usize) -> u32 {
        self.nodes[idx].kind
    }

    pub fn has_children(&self, idx: usize) -> bool {
        self.nodes[idx].has_children()
    }

    pub fn details(&self, idx: usize) -> Option<platform::EntryDetails> {
        let n = &self.nodes[idx];
        let &(dev, owner, group) = self.owners.list.get(usize::from(n.owner))?;
        Some(platform::EntryDetails {
            identity: (dev, n.ino),
            owner,
            group,
            links: n.links,
            mode: n.mode,
            storage: n.storage?,
        })
    }

    pub fn path(&self, mut idx: usize) -> PathBuf {
        let mut parts = Vec::new();
        loop {
            parts.push(self.name(idx));
            match self.nodes[idx].parent() {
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
            let first = stack.len();
            stack.extend(self.children(idx));
            stack[first..].reverse();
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
        let relative = path.strip_prefix(Path::new(self.name(0))).ok()?;
        relative.iter().try_fold(0, |parent, component| {
            self.children(parent).find(|&child| self.name(child) == component)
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
        let mut siblings = child_links(&self.nodes, parent);
        siblings.retain(|&child| child as usize != idx);
        link_children(&mut self.nodes, parent, &siblings);
        let removed_links = self.retire_nodes(vec![idx]);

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
        self.names.compact(&mut self.nodes);
    }

    fn retire_nodes(&mut self, mut stack: Vec<usize>) -> bool {
        let mut removed_links = false;
        while let Some(i) = stack.pop() {
            stack.extend(self.children(i));
            self.names.garbage += self.names.stored_len(&self.nodes[i]);
            let n = std::mem::take(&mut self.nodes[i]);
            self.unreadable_dirs -= u64::from(n.read_error());
            if n.kind != NO_KIND {
                let k = &mut self.kinds[n.kind as usize];
                k.sizes -= n.sizes;
                k.count -= 1;
                removed_links |= self.hard_links.remove(&i).is_some();
            }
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
        let children: Vec<usize> = self.children(idx).collect();
        self.nodes[idx].first_child = NONE;
        let removed_links = self.retire_nodes(children);
        self.unreadable_dirs -= u64::from(self.nodes[idx].read_error());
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
        let owner_remap: Vec<u16> = sub.owners.list.iter().map(|&owner| self.owners.intern(owner)).collect();
        let owner = |id: u16| owner_remap.get(usize::from(id)).copied().unwrap_or(NO_OWNER);

        // The incoming names go after ours. The incoming root's name (its
        // full path) is not used: the folder keeps its own.
        let name_offset = u32::try_from(self.names.bytes.len()).expect("file names exceed 4 GiB");
        self.names.bytes.extend_from_slice(&sub.names.bytes);
        self.names.garbage += sub.names.garbage + sub.names.stored_len(&sub.nodes[0]);

        // Reuse slots freed by earlier scans and removals. Index zero in the
        // incoming tree maps to the existing directory in this tree.
        let (old_sizes, old_files) = (self.nodes[idx].sizes, self.nodes[idx].files);
        let descendants = sub.nodes.len() - 1;
        let reusable = self.free_nodes.len().min(descendants);
        let mut slots = Vec::with_capacity(sub.nodes.len());
        slots.push(link_id(idx));
        slots.extend(self.free_nodes.drain(self.free_nodes.len() - reusable..).map(link_id));
        let append = self.nodes.len()..self.nodes.len() + descendants - reusable;
        slots.extend(append.clone().map(link_id));
        self.nodes.resize_with(append.end, Node::default);
        let slot = |link: u32| if link == NONE { NONE } else { slots[link as usize] };
        let mut nodes = sub.nodes.into_iter();
        let root = nodes.next().expect("scan always has a root");
        for (&target, mut n) in slots[1..].iter().zip(nodes) {
            n.parent = slot(n.parent);
            n.first_child = slot(n.first_child);
            n.next_sibling = slot(n.next_sibling);
            n.name += name_offset;
            n.owner = owner(n.owner);
            if n.kind != NO_KIND {
                n.kind = remap[n.kind as usize];
            }
            self.nodes[target as usize] = n;
        }
        let node = &mut self.nodes[idx];
        node.first_child = slot(root.first_child);
        node.sizes = root.sizes;
        node.files = root.files;
        node.mtime = root.mtime;
        node.ino = root.ino;
        node.links = root.links;
        node.mode = root.mode;
        node.owner = owner(root.owner);
        node.storage = root.storage;
        node.set_read_error(root.read_error());

        if metric != SizeMetric::Allocated {
            for &child in &slots {
                sort_children(&mut self.nodes, child as usize, metric);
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
            self.hard_links.extend(sub.hard_links.into_iter().map(|(id, link)| (slots[id] as usize, link)));
        }
        if removed_links || !fresh_links.is_empty() {
            self.rebalance_hard_links(metric);
        }
        self.trim_free_tail();
        self.names.compact(&mut self.nodes);
    }
}

fn sort_children(nodes: &mut [Node], idx: usize, metric: SizeMetric) {
    let first = nodes[idx].first_child;
    if first == NONE || nodes[first as usize].next_sibling == NONE {
        return;
    }
    let mut children = child_links(nodes, idx);
    children.sort_by_key(|&child| std::cmp::Reverse(nodes[child as usize].sizes.get(metric)));
    link_children(nodes, idx, &children);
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
    entry: Entry,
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
            self.scanner.lock().unwrap().nodes[idx].set_read_error(true);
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
            let name = entry.file_name();
            let entry = Entry {
                name_hash: name_hash(name.as_encoded_bytes()),
                name,
                sizes,
                is_dir,
                is_regular: metadata.is_file(),
                mtime: platform::mtime(&metadata),
                details: platform::entry_details(&metadata),
            };
            let hard_link = if is_dir { None } else { platform::hard_link_id(&metadata) };
            batch.push(PendingNode { entry, path: directory, hard_link });
            if batch.len() == BATCH_SIZE {
                self.flush(idx, &mut batch, &mut children, &mut directories);
            }
        }
        self.flush(idx, &mut batch, &mut children, &mut directories);
        {
            let mut scanner = self.scanner.lock().unwrap();
            link_children(&mut scanner.nodes, idx, &children);
            scanner.nodes[idx].set_read_error(read_error);
        }
        self.progress.unreadable_dirs.fetch_add(u64::from(read_error), Ordering::Relaxed);
        directories.into_par_iter().for_each(|(child, path)| self.walk(child, &path));
    }

    fn flush(
        &self,
        parent: usize,
        batch: &mut Vec<PendingNode>,
        children: &mut Vec<u32>,
        directories: &mut Vec<(usize, PathBuf)>,
    ) {
        if batch.is_empty() {
            return;
        }
        let (files, bytes) = {
            let mut scanner = self.scanner.lock().unwrap();
            let (mut files, mut bytes) = (0, 0);
            for PendingNode { entry, path, hard_link } in batch.drain(..) {
                let idx = scanner.add(Some(parent), &entry);
                if let Some(path) = path {
                    directories.push((idx, path));
                } else {
                    scanner.count_file(idx, &entry.name, hard_link);
                    files += 1;
                    bytes += scanner.nodes[idx].sizes.allocated;
                }
                children.push(link_id(idx));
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
    names: Names,
    owners: Owners,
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
    let mut scanner = Scanner { names: Names::indexed(), ..Scanner::default() };
    scanner.add(None, &Entry {
        name: root.as_os_str().to_owned(),
        name_hash: name_hash(root.as_os_str().as_encoded_bytes()),
        sizes: Sizes::default(),
        is_dir: true,
        is_regular: false,
        mtime: metadata.as_ref().map_or(0, platform::mtime),
        details: metadata.as_ref().and_then(platform::entry_details),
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
    /// Packs `entry` into a new node. Its children are linked once the
    /// whole folder has been read.
    fn add(&mut self, parent: Option<usize>, entry: &Entry) -> usize {
        let idx = self.nodes.len();
        link_id(idx);
        let name = self.names.intern(entry.name.as_encoded_bytes(), entry.name_hash);
        let mut node = Node {
            sizes: entry.sizes,
            name,
            parent: parent.map_or(NONE, link_id),
            kind: NO_KIND,
            files: u32::from(!entry.is_dir),
            mtime: u32::try_from(entry.mtime.max(0)).unwrap_or(u32::MAX),
            flags: if entry.is_dir { IS_DIR } else { 0 } | if entry.is_regular { IS_REGULAR } else { 0 },
            ..Node::default()
        };
        if let Some(details) = entry.details {
            let (dev, ino) = details.identity;
            node.owner = self.owners.intern((dev, details.owner, details.group));
            node.ino = ino;
            node.links = details.links;
            node.mode = details.mode;
            node.storage = Some(details.storage);
        }
        self.nodes.push(node);
        idx
    }

    fn count_file(&mut self, idx: usize, name: &OsStr, hard_link: Option<FileId>) {
        let node = &mut self.nodes[idx];
        if let Some(id) = hard_link {
            self.hard_links.insert(idx, HardLink { id, sizes: node.sizes });
            if !self.credited_links.insert(id) {
                node.sizes = Sizes::default();
            }
        }
        let kind = self.kind_for(&name.to_string_lossy());
        let node = &mut self.nodes[idx];
        node.kind = kind;
        let kind = &mut self.kinds[kind as usize];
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
        // The name index is only needed while names arrive. The buffer keeps
        // its spare capacity: those pages were never touched, while
        // shrinking could copy the whole buffer.
        self.names.index = None;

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
            unreadable_dirs += u64::from(n.read_error());
            if n.kind != NO_KIND {
                n.kind = remap[n.kind as usize];
            }
        }
        let mut old: Vec<Option<KindStat>> = self.kinds.into_iter().map(Some).collect();
        let mut kinds: Vec<KindStat> = order.iter().map(|&o| old[o].take().unwrap()).collect();
        for (rank, k) in kinds.iter_mut().enumerate() {
            k.color = crate::kinds::color_for_rank(rank);
        }

        self.owners.index = HashMap::new();
        Tree {
            nodes: self.nodes,
            names: self.names,
            owners: self.owners,
            kinds,
            unreadable_dirs,
            hard_links: self.hard_links,
            free_nodes: Vec::new(),
        }
    }
}

#[cfg(test)]
impl Tree {
    /// Panics unless totals, kind statistics, hard-link charges, links and
    /// child order all agree.
    pub(crate) fn check_invariants(&self, metric: SizeMetric) {
        let live = |idx: usize| idx == 0 || self.nodes[idx].parent().is_some();
        let mut kinds = vec![(Sizes::default(), 0u64); self.kinds.len()];
        for idx in (0..self.nodes.len()).filter(|&idx| live(idx)) {
            let _ = self.name(idx);
            let children: Vec<usize> = self.children(idx).collect();
            for &child in &children {
                assert_eq!(self.nodes[child].parent(), Some(idx), "child {child} of {idx} points elsewhere");
            }
            for pair in children.windows(2) {
                assert!(self.size(pair[0], metric) >= self.size(pair[1], metric), "children of {idx} out of order");
            }
            if self.nodes[idx].is_dir() {
                let mut sizes = Sizes::default();
                let mut files = 0;
                for &child in &children {
                    sizes += self.sizes(child);
                    files += self.files(child);
                }
                assert_eq!(self.sizes(idx), sizes, "folder {idx} total");
                assert_eq!(self.files(idx), files, "folder {idx} file count");
            } else {
                assert_eq!(self.files(idx), 1);
                let kind = &mut kinds[self.kind(idx) as usize];
                kind.0 += self.sizes(idx);
                kind.1 += 1;
            }
        }
        for (stat, (sizes, count)) in self.kinds.iter().zip(kinds) {
            assert_eq!((stat.sizes, stat.count), (sizes, count), "kind {}", stat.name);
        }
        let mut charged = HashMap::<FileId, (Sizes, Sizes)>::new();
        for (&idx, link) in &self.hard_links {
            assert!(live(idx));
            let entry = charged.entry(link.id).or_insert((link.sizes, Sizes::default()));
            assert_eq!(entry.0, link.sizes, "hard-link sizes disagree");
            entry.1 += self.sizes(idx);
        }
        for (expected, credited) in charged.values() {
            assert_eq!(expected, credited, "a linked inode is charged once");
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn write(path: &Path, bytes: usize) {
        fs::write(path, vec![7u8; bytes]).unwrap();
    }

    fn find(tree: &Tree, name: &str) -> usize {
        (0..tree.nodes.len()).find(|&idx| tree.name(idx) == name).unwrap()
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
        tree.check_invariants(SizeMetric::Logical);

        let full = scan(&root, &Progress::default()).unwrap();
        assert_eq!(tree.sizes(0), full.sizes(0));
        assert_eq!(tree.files(0), full.files(0));
        assert_eq!(tree.sizes(a), full.sizes(find(&full, "a")));
        // The biggest child comes first again.
        assert_eq!(tree.children(0).next().unwrap(), a);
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
        let original_names = tree.names.bytes.len();
        for _ in 0..10 {
            tree.replace_subtree(parent, rescan(&folder), SizeMetric::Allocated);
            tree.check_invariants(SizeMetric::Allocated);
            // Replaced names are reclaimed, and every name still resolves.
            assert!(tree.names.bytes.len() <= original_names * 3, "{}", tree.names.bytes.len());
            for file in [0, BATCH_SIZE + 2] {
                let path = folder.join(format!("{file}.LOG"));
                assert_eq!(tree.path(tree.find_path(&path).unwrap()), path);
            }
            assert_eq!(tree.nodes.len(), original_slots);
            assert_eq!(tree.nodes.capacity(), original_capacity);
            assert_eq!(tree.find_path(&unchanged), Some(kept_idx));
            assert_eq!(tree.files(parent), (BATCH_SIZE + 3) as u64);
            assert_eq!(tree.kinds.iter().find(|kind| kind.name == ".log").unwrap().count, (BATCH_SIZE + 3) as u64);
        }

        fs::remove_dir_all(&folder).unwrap();
        tree.remove(parent, SizeMetric::Allocated);
        tree.check_invariants(SizeMetric::Allocated);
        assert_eq!(tree.sizes(0), rescan(&root).nodes[0].sizes);
        assert_eq!(tree.find_path(&folder), None);
        assert_eq!(tree.find_path(&unchanged), Some(kept_idx));
        assert!(tree.nodes.len() < original_slots);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn repeated_names_are_stored_once() {
        let root = std::env::temp_dir().join(format!("dinv-names-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        for package in 0..50 {
            let folder = root.join(format!("pkg{package}"));
            fs::create_dir_all(&folder).unwrap();
            write(&folder.join("index.js"), package);
            write(&folder.join("package.json"), 2 * package);
        }
        let mut tree = scan(&root, &Progress::default()).unwrap();
        let spelled_out: usize = (1..tree.nodes.len()).map(|idx| tree.name(idx).len()).sum();
        assert!(tree.names.bytes.len() < spelled_out / 2, "{} of {spelled_out}", tree.names.bytes.len());

        let folder = root.join("pkg7");
        let pkg7 = tree.find_path(&folder).unwrap();
        for _ in 0..10 {
            tree.replace_subtree(pkg7, scan(&folder, &Progress::default()).unwrap(), SizeMetric::Allocated);
        }
        let pkg3 = tree.find_path(&root.join("pkg3")).unwrap();
        fs::remove_dir_all(root.join("pkg3")).unwrap();
        tree.remove(pkg3, SizeMetric::Allocated);
        tree.check_invariants(SizeMetric::Allocated);
        for package in (0..50).filter(|&p| p != 3) {
            for file in ["index.js", "package.json"] {
                let path = root.join(format!("pkg{package}")).join(file);
                assert_eq!(tree.path(tree.find_path(&path).unwrap()), path);
            }
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn switching_size_metric_keeps_invariants() {
        let root = std::env::temp_dir().join(format!("dinv-metric-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("a")).unwrap();
        write(&root.join("a/one.txt"), 5000);
        write(&root.join("two.bin"), 100);
        write(&root.join("three.bin"), 4097);
        let mut tree = scan(&root, &Progress::default()).unwrap();
        tree.check_invariants(SizeMetric::Allocated);
        for metric in [SizeMetric::Logical, SizeMetric::Allocated, SizeMetric::Logical] {
            tree.sort_by_size(metric);
            tree.check_invariants(metric);
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn missing_root_reports_a_read_error() {
        let root = std::env::temp_dir().join(format!("dinv-missing-root-{}", std::process::id()));
        assert!(!root.exists());
        let progress = Progress::default();
        let tree = scan(&root, &progress).unwrap();
        assert!(tree.nodes[0].read_error());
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
        assert_eq!(tree.sizes(0).logical, 4096);
        assert_eq!(tree.files(0), 2);
        let a_idx = tree.find_path(&a).unwrap();
        write(&second, 12_000);
        tree.replace_subtree(a_idx, fresh_scan(&a), SizeMetric::Logical);
        tree.check_invariants(SizeMetric::Logical);
        assert_eq!(tree.sizes(0), fresh_scan(&root).nodes[0].sizes);

        let credited = [first, second].into_iter().find(|path| {
            tree.sizes(tree.find_path(path).unwrap()).logical > 0
        }).unwrap();
        let credited_idx = tree.find_path(&credited).unwrap();
        fs::remove_file(credited).unwrap();
        tree.remove(credited_idx, SizeMetric::Logical);
        tree.check_invariants(SizeMetric::Logical);
        assert_eq!(tree.files(0), 1);
        assert_eq!(tree.sizes(0), fresh_scan(&root).nodes[0].sizes);
        assert_eq!(tree.kinds.iter().map(|kind| kind.sizes.logical).sum::<u64>(), 12_000);
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn packed_nodes_keep_names_order_and_details() {
        use std::os::unix::fs::MetadataExt;
        let root = std::env::temp_dir().join(format!("dinv-packed-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("sub")).unwrap();
        write(&root.join("small.txt"), 10);
        write(&root.join("big.txt"), 9000);
        write(&root.join("sub/médium.dat"), 5000);

        let tree = scan(&root, &Progress::default()).unwrap();
        assert_eq!(std::mem::size_of::<Node>(), 64);
        let names: Vec<_> = tree.children(0).map(|idx| tree.name(idx).to_owned()).collect();
        assert_eq!(names, ["big.txt", "sub", "small.txt"]);
        let medium = tree.find_path(&root.join("sub/médium.dat")).unwrap();
        assert_eq!(tree.descendants(0).collect::<Vec<_>>().len(), 4);

        let metadata = fs::symlink_metadata(root.join("sub/médium.dat")).unwrap();
        let details = tree.details(medium).unwrap();
        assert_eq!(details.identity, (metadata.dev(), metadata.ino()));
        assert_eq!((details.owner, details.group), (metadata.uid(), metadata.gid()));
        assert_eq!(u32::from(details.mode), metadata.mode() & 0o7777);
        assert_eq!(tree.nodes[medium].mtime(), crate::platform::mtime(&metadata));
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
        assert_eq!(tree.sizes(sparse).logical, byte_length);
        assert!(tree.sizes(sparse).allocated < byte_length);
        tree.sort_by_size(SizeMetric::Logical);
        assert_eq!(tree.children(0).next().unwrap(), sparse);
        assert!(crate::treemap::render(&tree, 0, 100, 100, SizeMetric::Logical, None).1.contains(sparse));
        fs::remove_dir_all(root).unwrap();
    }
}
