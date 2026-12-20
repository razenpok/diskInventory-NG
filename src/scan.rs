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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SizeMetric {
    Allocated,
    Logical,
    Unique,
}

impl Default for SizeMetric {
    fn default() -> Self {
        Self::ALL[0]
    }
}

impl SizeMetric {
    /// The metrics this platform can measure, the default first.
    pub const ALL: &[Self] = if cfg!(target_os = "macos") { &[Self::Unique, Self::Allocated, Self::Logical] } else { &[Self::Allocated, Self::Logical] };

    pub fn label(self) -> &'static str {
        match self {
            Self::Allocated if cfg!(target_os = "macos") => "Allocated Size",
            Self::Allocated | Self::Unique => "Size on Disk",
            Self::Logical => "Logical Size",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Sizes {
    pub allocated: u64,
    pub logical: u64,
    /// Allocated bytes not shared with an APFS clone.
    pub unique: u64,
}

impl Sizes {
    pub fn get(self, metric: SizeMetric) -> u64 {
        match metric {
            SizeMetric::Allocated => self.allocated,
            SizeMetric::Logical => self.logical,
            SizeMetric::Unique => self.unique,
        }
    }
}

impl AddAssign for Sizes {
    fn add_assign(&mut self, rhs: Self) {
        self.allocated += rhs.allocated;
        self.logical += rhs.logical;
        self.unique += rhs.unique;
    }
}

impl SubAssign for Sizes {
    fn sub_assign(&mut self, rhs: Self) {
        self.allocated -= rhs.allocated;
        self.logical -= rhs.logical;
        self.unique -= rhs.unique;
    }
}

/// Marks a missing parent, child or sibling link.
const NONE: u32 = u32::MAX;

// `Node::meta` packs, from the lowest bit: permission bits (12), owner
// index (9), a flag, storage code (3), allocated-size code (2) and five flags.
const MODE_MASK: u32 = 0o7777;
const OWNER_SHIFT: u32 = 12;
const OWNER_MASK: u32 = 0x1ff;
/// Some of the file's blocks are shared; its unique size is in
/// `Exceptions::unique`, or zero when absent.
const SHARED: u32 = 1 << 21;
const STORAGE_SHIFT: u32 = 22;
const STORAGE_MASK: u32 = 0x7;
const ALLOC_SHIFT: u32 = 25;
const ALLOC_MASK: u32 = 0x3;
const IS_DIR: u32 = 1 << 27;
const IS_REGULAR: u32 = 1 << 28;
const READ_ERROR: u32 = 1 << 29;
const HAS_DETAILS: u32 = 1 << 30;
const HARD_LINK: u32 = 1 << 31;

// How a file's allocated size follows from its logical size.
/// Rounded up to whole 4 KiB blocks, as for most files on APFS and ext4.
const ALLOC_BLOCKS: u32 = 0;
/// Nothing allocated: symlinks, tiny compressed files, cloud-only files.
const ALLOC_ZERO: u32 = 1;
/// Same as the logical size, where the platform reports no block count.
const ALLOC_LOGICAL: u32 = 2;
/// Anything else, kept in `Exceptions::allocated`.
const ALLOC_OTHER: u32 = 3;
const BLOCK: u64 = 4096;

/// A logical size too large for `Node::size`, kept in `Exceptions::logical`.
const BIG: u32 = u32::MAX;
/// An inode too far from its folder's, kept in `Exceptions::ino`.
const FAR_INO: u32 = i32::MIN as u32;

/// One file or folder. A scan holds millions of these, so each is packed
/// into 32 bytes and every value stays exact:
/// - names live in the tree's shared name buffer;
/// - folder-only data (totals, inode, first child) lives in a [`Folder`];
/// - a file's allocated size is usually derived from its logical size;
/// - a file's inode is stored relative to its folder's;
/// - hard-linked files share one [`LinkGroup`] per inode;
/// - the rare values that don't fit go to small side tables.
#[derive(Clone)]
pub struct Node {
    parent: u32,
    next_sibling: u32,
    name: u32,
    /// Folder: index of its [`Folder`]. File: logical size, or `BIG`.
    size: u32,
    /// Modification time, seconds since the Unix epoch, or 0 if unknown.
    mtime: u32,
    /// Folder: hard-link count. Hard-linked file: index of its
    /// [`LinkGroup`]. Other file: inode minus its folder's, or `FAR_INO`.
    link: u32,
    kind: u32,
    meta: u32,
}

const _: () = assert!(std::mem::size_of::<Node>() == 32);

impl Default for Node {
    fn default() -> Self {
        Self { parent: NONE, next_sibling: NONE, name: 0, size: 0, mtime: 0, link: 0, kind: 0, meta: 0 }
    }
}

impl Node {
    pub fn parent(&self) -> Option<usize> {
        (self.parent != NONE).then_some(self.parent as usize)
    }

    pub fn is_dir(&self) -> bool {
        self.meta & IS_DIR != 0
    }

    pub fn is_regular(&self) -> bool {
        self.meta & IS_REGULAR != 0
    }

    pub fn read_error(&self) -> bool {
        self.meta & READ_ERROR != 0
    }

    /// The node's file kind, or [`NO_KIND`] for a folder.
    pub fn kind(&self) -> u32 {
        self.kind
    }

    pub fn mtime(&self) -> i64 {
        i64::from(self.mtime)
    }

    fn set_read_error(&mut self, read_error: bool) {
        self.meta = self.meta & !READ_ERROR | if read_error { READ_ERROR } else { 0 };
    }

    fn is_linked(&self) -> bool {
        self.meta & HARD_LINK != 0
    }

    fn owner(&self) -> usize {
        ((self.meta >> OWNER_SHIFT) & OWNER_MASK) as usize
    }

    fn alloc_code(&self) -> u32 {
        (self.meta >> ALLOC_SHIFT) & ALLOC_MASK
    }
}

/// What only folders need. About one entry in six is a folder.
#[derive(Clone, Copy)]
struct Folder {
    /// Credited totals of everything inside.
    sizes: Sizes,
    ino: u64,
    files: u32,
    /// Children are sorted by size (largest first) once the scan is finished.
    first_child: u32,
}

impl Default for Folder {
    fn default() -> Self {
        Self { sizes: Sizes::default(), ino: 0, files: 0, first_child: NONE }
    }
}

/// One inode with several paths in the scan. Only one path, `credited`,
/// counts its bytes, so totals don't count the same data twice.
#[derive(Clone, Copy, Default)]
struct LinkGroup {
    id: FileId,
    /// The file's own sizes.
    sizes: Sizes,
    /// What the folders above `credited` currently count for it.
    charged: Sizes,
    /// The path counting the bytes, or `NONE`.
    credited: u32,
    links: u32,
    /// Paths to this inode in the scan.
    paths: u32,
}

/// Values that don't fit a node, keyed by node index.
#[derive(Default)]
struct Exceptions {
    logical: HashMap<u32, u64>,
    allocated: HashMap<u32, u64>,
    unique: HashMap<u32, u64>,
    ino: HashMap<u32, u64>,
}

impl Exceptions {
    fn remove(&mut self, idx: u32) {
        self.logical.remove(&idx);
        self.allocated.remove(&idx);
        self.unique.remove(&idx);
        self.ino.remove(&idx);
    }

    fn absorb(&mut self, other: Exceptions, slot: impl Fn(u32) -> u32) {
        self.logical.extend(other.logical.into_iter().map(|(idx, v)| (slot(idx), v)));
        self.allocated.extend(other.allocated.into_iter().map(|(idx, v)| (slot(idx), v)));
        self.unique.extend(other.unique.into_iter().map(|(idx, v)| (slot(idx), v)));
        self.ino.extend(other.ino.into_iter().map(|(idx, v)| (slot(idx), v)));
    }
}

/// Converts an arena position to a link. The tree holds at most `NONE - 1`
/// nodes, far more than any file system.
fn link_id(idx: usize) -> u32 {
    u32::try_from(idx).ok().filter(|&id| id != NONE).expect("more than four billion files and folders")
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
    /// Clone family id and size, for a file sharing all its blocks.
    family: Option<(u64, u32)>,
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
    index: HashMap<(u64, u32, u32), u32>,
}

impl Owners {
    /// A node has room for 512 distinct triples, far more than a real
    /// disk has; past that, entries are shown without owner details.
    fn intern(&mut self, owner: (u64, u32, u32)) -> Option<u32> {
        if let Some(&id) = self.index.get(&owner) {
            return Some(id);
        }
        let id = u32::try_from(self.list.len()).ok().filter(|&id| id <= OWNER_MASK)?;
        self.list.push(owner);
        self.index.insert(owner, id);
        Some(id)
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
    folders: Vec<Folder>,
    free_folders: Vec<u32>,
    names: Names,
    owners: Owners,
    /// Sorted by total size, largest first.
    pub kinds: Vec<KindStat>,
    pub unreadable_dirs: u64,
    links: Vec<LinkGroup>,
    free_links: Vec<u32>,
    families: Vec<CloneFamily>,
    family_index: HashMap<FileId, u32>,
    /// The clone family of each path to a file sharing all its blocks.
    family_of: HashMap<u32, u32>,
    exceptions: Exceptions,
    free_nodes: Vec<usize>,
}

/// Files that share all their blocks. Once every member is in the scan, one
/// path counts the shared blocks as unique.
#[derive(Clone, Copy)]
struct CloneFamily {
    /// (device, clone id).
    id: FileId,
    /// Files in the family on the volume.
    size: u32,
    /// The path counting the blocks, or `NONE`.
    holder: u32,
}

type FileId = (u64, u64);

impl Tree {
    fn empty(kinds: Vec<KindStat>) -> Self {
        Self {
            nodes: Vec::new(),
            folders: Vec::new(),
            free_folders: Vec::new(),
            names: Names::default(),
            owners: Owners::default(),
            kinds,
            unreadable_dirs: 0,
            links: Vec::new(),
            free_links: Vec::new(),
            families: Vec::new(),
            family_index: HashMap::new(),
            family_of: HashMap::new(),
            exceptions: Exceptions::default(),
            free_nodes: Vec::new(),
        }
    }

    /// Starts a hand-built tree (the app icon and tests) with an empty root
    /// folder.
    pub(crate) fn synthetic(kinds: Vec<KindStat>) -> Self {
        let mut tree = Self::empty(kinds);
        let name = tree.names.push(OsStr::new(""));
        let folder = tree.new_folder(Folder::default());
        tree.nodes.push(Node { name, size: folder, kind: NO_KIND, meta: IS_DIR, ..Node::default() });
        tree
    }

    /// Adds a file, or a folder when `kind` is [`NO_KIND`], after the
    /// existing children of `parent`, and adds its size and file count to
    /// every folder above it.
    pub(crate) fn push_child(&mut self, parent: usize, name: &str, sizes: Sizes, kind: u32) -> usize {
        let idx = self.nodes.len();
        let name = self.names.push(OsStr::new(name));
        let is_dir = kind == NO_KIND;
        let mut node = Node { name, parent: link_id(parent), kind, meta: if is_dir { IS_DIR } else { IS_REGULAR }, ..Node::default() };
        if is_dir {
            node.size = self.new_folder(Folder::default());
            self.nodes.push(node);
        } else {
            self.nodes.push(node);
            self.set_file_sizes(idx, sizes);
        }
        let mut children = self.child_links(parent);
        children.push(link_id(idx));
        self.link_children(parent, &children);
        let (sizes, files) = (self.sizes(idx), self.files(idx));
        self.add_to_folders(Some(parent), sizes, files, true);
        idx
    }

    fn new_folder(&mut self, folder: Folder) -> u32 {
        if let Some(slot) = self.free_folders.pop() {
            self.folders[slot as usize] = folder;
            return slot;
        }
        self.folders.push(folder);
        u32::try_from(self.folders.len() - 1).expect("more than four billion folders")
    }

    fn folder(&self, idx: usize) -> &Folder {
        &self.folders[self.nodes[idx].size as usize]
    }

    fn folder_mut(&mut self, idx: usize) -> &mut Folder {
        &mut self.folders[self.nodes[idx].size as usize]
    }

    fn is_live(&self, idx: usize) -> bool {
        idx == 0 || self.nodes[idx].parent != NONE
    }

    /// Stores a file's sizes, deriving the allocated size where possible.
    fn set_file_sizes(&mut self, idx: usize, sizes: Sizes) {
        let key = link_id(idx);
        let logical = sizes.logical;
        let size = match u32::try_from(logical) {
            Ok(size) if size != BIG => size,
            _ => {
                self.exceptions.logical.insert(key, logical);
                BIG
            }
        };
        let code = if sizes.allocated == logical.next_multiple_of(BLOCK) {
            ALLOC_BLOCKS
        } else if sizes.allocated == 0 {
            ALLOC_ZERO
        } else if sizes.allocated == logical {
            ALLOC_LOGICAL
        } else {
            self.exceptions.allocated.insert(key, sizes.allocated);
            ALLOC_OTHER
        };
        let shared = sizes.unique != sizes.allocated;
        if shared && sizes.unique != 0 {
            self.exceptions.unique.insert(key, sizes.unique);
        } else {
            self.exceptions.unique.remove(&key);
        }
        let node = &mut self.nodes[idx];
        node.size = size;
        node.meta = node.meta & !(ALLOC_MASK << ALLOC_SHIFT) & !SHARED | code << ALLOC_SHIFT | if shared { SHARED } else { 0 };
    }

    /// A file's own sizes, whether or not this path counts them.
    fn file_sizes(&self, idx: usize) -> Sizes {
        let node = &self.nodes[idx];
        if node.is_linked() {
            return self.links[node.link as usize].sizes;
        }
        let key = idx as u32;
        let logical = if node.size == BIG { self.exceptions.logical[&key] } else { u64::from(node.size) };
        let allocated = match node.alloc_code() {
            ALLOC_BLOCKS => logical.next_multiple_of(BLOCK),
            ALLOC_ZERO => 0,
            ALLOC_LOGICAL => logical,
            _ => self.exceptions.allocated[&key],
        };
        let unique = if node.meta & SHARED != 0 { self.exceptions.unique.get(&key).copied().unwrap_or(0) } else { allocated };
        Sizes { allocated, logical, unique }
    }

    /// Adds `sizes` and `files` to `folder` and every folder above it, and
    /// subtracts them when `add` is false.
    fn add_to_folders(&mut self, mut folder: Option<usize>, sizes: Sizes, files: u64, add: bool) {
        let files = u32::try_from(files).expect("more than four billion files");
        while let Some(f) = folder {
            let record = self.folder_mut(f);
            if add {
                record.sizes += sizes;
                record.files += files;
            } else {
                record.sizes -= sizes;
                record.files -= files;
            }
            folder = self.nodes[f].parent();
        }
    }

    pub fn name(&self, idx: usize) -> &OsStr {
        self.names.get(&self.nodes[idx])
    }

    pub fn children(&self, idx: usize) -> impl Iterator<Item = usize> + '_ {
        let mut next = if self.nodes[idx].is_dir() { self.folder(idx).first_child } else { NONE };
        std::iter::from_fn(move || {
            let child = (next != NONE).then_some(next as usize)?;
            next = self.nodes[child].next_sibling;
            Some(child)
        })
    }

    fn child_links(&self, parent: usize) -> Vec<u32> {
        self.children(parent).map(|child| child as u32).collect()
    }

    /// Makes `children` the child list of `parent`, in that order.
    fn link_children(&mut self, parent: usize, children: &[u32]) {
        self.folder_mut(parent).first_child = children.first().copied().unwrap_or(NONE);
        for pair in children.windows(2) {
            self.nodes[pair[0] as usize].next_sibling = pair[1];
        }
        if let Some(&last) = children.last() {
            self.nodes[last as usize].next_sibling = NONE;
        }
    }

    /// Credited sizes: recursive for folders, and zero for all but one path
    /// of a hard-linked file.
    pub fn sizes(&self, idx: usize) -> Sizes {
        let node = &self.nodes[idx];
        if node.is_dir() {
            self.folder(idx).sizes
        } else if node.is_linked() {
            let group = &self.links[node.link as usize];
            if group.credited == idx as u32 { group.charged } else { Sizes::default() }
        } else {
            self.file_sizes(idx)
        }
    }

    pub fn size(&self, idx: usize, metric: SizeMetric) -> u64 {
        self.sizes(idx).get(metric)
    }

    /// Number of files contained, 1 for a file.
    pub fn files(&self, idx: usize) -> u64 {
        if self.nodes[idx].is_dir() { u64::from(self.folder(idx).files) } else { 1 }
    }

    pub fn kind(&self, idx: usize) -> u32 {
        self.nodes[idx].kind
    }

    pub fn has_children(&self, idx: usize) -> bool {
        self.nodes[idx].is_dir() && self.folder(idx).first_child != NONE
    }

    fn ino(&self, idx: usize) -> u64 {
        let node = &self.nodes[idx];
        if node.is_dir() {
            self.folder(idx).ino
        } else if node.is_linked() {
            self.links[node.link as usize].id.1
        } else if node.link == FAR_INO {
            self.exceptions.ino[&(idx as u32)]
        } else {
            let folder = node.parent().map_or(0, |parent| self.folder(parent).ino);
            folder.wrapping_add_signed(i64::from(node.link as i32))
        }
    }

    pub fn details(&self, idx: usize) -> Option<platform::EntryDetails> {
        let node = &self.nodes[idx];
        if node.meta & HAS_DETAILS == 0 {
            return None;
        }
        let (dev, owner, group) = self.owners.list[node.owner()];
        let links = if node.is_dir() {
            node.link
        } else if node.is_linked() {
            self.links[node.link as usize].links
        } else {
            1
        };
        Some(platform::EntryDetails {
            identity: (dev, self.ino(idx)),
            owner,
            group,
            links,
            mode: (node.meta & MODE_MASK) as u16,
            storage: platform::Storage::from_code((node.meta >> STORAGE_SHIFT) & STORAGE_MASK)?,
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

    /// Sizes of the entry itself: a hard-linked file's full sizes even on
    /// the paths that don't count them.
    pub fn entry_sizes(&self, idx: usize) -> Sizes {
        if self.nodes[idx].is_dir() { self.folder(idx).sizes } else { self.file_sizes(idx) }
    }

    pub fn hard_link_id(&self, idx: usize) -> Option<(u64, u64)> {
        let node = &self.nodes[idx];
        node.is_linked().then(|| self.links[node.link as usize].id)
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
        let (sizes, files) = (self.sizes(idx), self.files(idx));
        let mut siblings = self.child_links(parent);
        siblings.retain(|&child| child as usize != idx);
        self.link_children(parent, &siblings);
        let removed_links = self.retire_nodes(vec![idx]);

        self.add_to_folders(Some(parent), sizes, files, false);
        let mut p = Some(parent);
        while let Some(i) = p {
            self.sort_children(i, metric);
            p = self.nodes[i].parent();
        }
        if removed_links {
            self.rebalance_hard_links(metric);
        }
        self.rebalance_families(metric);
        self.trim_free_tail();
        self.names.compact(&mut self.nodes);
    }

    /// Frees a subtree's slots. Kind statistics lose its files; folder
    /// totals are left to the caller.
    fn retire_nodes(&mut self, mut stack: Vec<usize>) -> bool {
        let mut removed_links = false;
        while let Some(i) = stack.pop() {
            stack.extend(self.children(i));
            self.names.garbage += self.names.stored_len(&self.nodes[i]);
            let sizes = self.sizes(i);
            let node = std::mem::take(&mut self.nodes[i]);
            self.unreadable_dirs -= u64::from(node.read_error());
            if node.is_dir() {
                self.folders[node.size as usize] = Folder::default();
                self.free_folders.push(node.size);
            } else {
                let kind = &mut self.kinds[node.kind as usize];
                kind.sizes -= sizes;
                kind.count -= 1;
                if node.is_linked() {
                    removed_links = true;
                    let group = &mut self.links[node.link as usize];
                    group.paths -= 1;
                    if group.credited == i as u32 {
                        group.credited = NONE;
                    }
                    if group.paths == 0 {
                        *group = LinkGroup { credited: NONE, ..LinkGroup::default() };
                        self.free_links.push(node.link);
                    }
                }
                self.exceptions.remove(i as u32);
                if let Some(f) = self.family_of.remove(&(i as u32)) {
                    let family = &mut self.families[f as usize];
                    if family.holder == i as u32 {
                        family.holder = NONE;
                    }
                }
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

    // Keep one accounting entry per inode: the lowest-indexed path counts
    // the file's current sizes. Moving the charge also updates the totals
    // for both paths' folders and the file's kind.
    fn rebalance_hard_links(&mut self, metric: SizeMetric) {
        let mut lowest = vec![NONE; self.links.len()];
        for (idx, node) in self.nodes.iter().enumerate() {
            if node.is_linked() && (idx == 0 || node.parent != NONE) {
                let slot = &mut lowest[node.link as usize];
                *slot = (*slot).min(idx as u32);
            }
        }
        let mut changed_folders = HashSet::new();
        for (g, &target) in lowest.iter().enumerate() {
            let group = self.links[g];
            if group.paths == 0 || (group.credited == target && group.charged == group.sizes) {
                continue;
            }
            if group.credited != NONE {
                let old = group.credited as usize;
                self.kinds[self.nodes[old].kind as usize].sizes -= group.charged;
                self.add_to_folders(self.nodes[old].parent(), group.charged, 0, false);
                changed_folders.extend(self.ancestors(old));
            }
            self.links[g].credited = target;
            self.links[g].charged = group.sizes;
            if target != NONE {
                let new = target as usize;
                self.kinds[self.nodes[new].kind as usize].sizes += group.sizes;
                self.add_to_folders(self.nodes[new].parent(), group.sizes, 0, true);
                changed_folders.extend(self.ancestors(new));
            }
        }
        for idx in changed_folders {
            self.sort_children(idx, metric);
        }
    }

    fn join_family(&mut self, idx: usize, id: FileId, size: u32) {
        let next = self.families.len() as u32;
        let f = *self.family_index.entry(id).or_insert(next);
        if f == next {
            self.families.push(CloneFamily { id, size, holder: NONE });
        }
        self.families[f as usize].size = size;
        self.family_of.insert(link_id(idx), f);
    }

    /// Gives each clone family with all its files in the scan one path that
    /// counts the shared blocks: the original (its inode is the clone id,
    /// such as a package manager's store copy), or else the oldest file.
    /// Returns the paths whose unique size changed.
    fn credit_families(&mut self) -> Vec<usize> {
        if self.families.is_empty() {
            return Vec::new();
        }
        let mut members = vec![0u32; self.families.len()];
        let mut best: Vec<Option<(bool, std::cmp::Reverse<u64>, u32)>> = vec![None; self.families.len()];
        let mut linked = HashSet::new();
        for (&path, &f) in &self.family_of {
            let node = &self.nodes[path as usize];
            // A hard-linked file is one member however many paths it has,
            // and never the holder: its sizes belong to its link group.
            if node.is_linked() {
                members[f as usize] += u32::from(linked.insert((f, node.link)));
                continue;
            }
            members[f as usize] += 1;
            let ino = self.ino(path as usize);
            let candidate = (ino == self.families[f as usize].id.1, std::cmp::Reverse(ino), path);
            best[f as usize] = best[f as usize].max(Some(candidate));
        }
        let mut changed = Vec::new();
        for f in 0..self.families.len() {
            let family = self.families[f];
            let holder = best[f].filter(|_| members[f] >= family.size).map_or(NONE, |(_, _, path)| path);
            if holder == family.holder {
                continue;
            }
            if family.holder != NONE {
                self.set_unique(family.holder as usize, 0);
                changed.push(family.holder as usize);
            }
            if holder != NONE {
                let allocated = self.file_sizes(holder as usize).allocated;
                self.set_unique(holder as usize, allocated);
                changed.push(holder as usize);
            }
            self.families[f].holder = holder;
        }
        changed
    }

    fn rebalance_families(&mut self, metric: SizeMetric) {
        let changed: HashSet<usize> = self.credit_families().into_iter().flat_map(|idx| self.ancestors(idx).collect::<Vec<_>>()).collect();
        for idx in changed {
            self.sort_children(idx, metric);
        }
    }

    /// Changes a file's unique size and the totals counting it.
    fn set_unique(&mut self, idx: usize, unique: u64) {
        let old = self.file_sizes(idx);
        self.set_file_sizes(idx, Sizes { unique, ..old });
        let (removed, added) = (Sizes { unique: old.unique, ..Sizes::default() }, Sizes { unique, ..Sizes::default() });
        let kind = &mut self.kinds[self.nodes[idx].kind as usize];
        kind.sizes -= removed;
        kind.sizes += added;
        let parent = self.nodes[idx].parent();
        self.add_to_folders(parent, removed, 0, false);
        self.add_to_folders(parent, added, 0, true);
    }

    fn ancestors(&self, idx: usize) -> impl Iterator<Item = usize> + '_ {
        std::iter::successors(self.nodes[idx].parent(), |&i| self.nodes[i].parent())
    }

    pub fn sort_by_size(&mut self, metric: SizeMetric) {
        for idx in 0..self.nodes.len() {
            self.sort_children(idx, metric);
        }
    }

    fn sort_children(&mut self, idx: usize, metric: SizeMetric) {
        if !self.nodes[idx].is_dir() || !self.is_live(idx) {
            return;
        }
        let first = self.folder(idx).first_child;
        if first == NONE || self.nodes[first as usize].next_sibling == NONE {
            return;
        }
        // Read each size once; the sort is stable, so ties keep their order.
        let mut keyed: Vec<(u64, u32)> = self.children(idx).map(|child| (self.size(child, metric), child as u32)).collect();
        keyed.sort_by_key(|&(size, _)| std::cmp::Reverse(size));
        let children: Vec<u32> = keyed.into_iter().map(|(_, child)| child).collect();
        self.link_children(idx, &children);
    }

    /// Updates a directory, retaining the indices of the nodes outside it.
    pub fn replace_subtree(&mut self, idx: usize, sub: Tree, metric: SizeMetric) {
        debug_assert!(sub.free_nodes.is_empty(), "replacement tree must come from a fresh scan");
        let children: Vec<usize> = self.children(idx).collect();
        self.folder_mut(idx).first_child = NONE;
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
        let owner_remap: Vec<Option<u32>> = sub.owners.list.iter().map(|&owner| self.owners.intern(owner)).collect();

        // The incoming names go after ours. The incoming root's name (its
        // full path) is not used: the folder keeps its own.
        let name_offset = u32::try_from(self.names.bytes.len()).expect("file names exceed 4 GiB");
        self.names.bytes.extend_from_slice(&sub.names.bytes);
        self.names.garbage += sub.names.garbage + sub.names.stored_len(&sub.nodes[0]);

        // Reuse slots freed by earlier scans and removals. Index zero in the
        // incoming tree maps to the existing directory in this tree.
        let old_sizes = self.sizes(idx);
        let old_files = self.files(idx);
        let descendants = sub.nodes.len() - 1;
        let reusable = self.free_nodes.len().min(descendants);
        let mut slots = Vec::with_capacity(sub.nodes.len());
        slots.push(link_id(idx));
        slots.extend(self.free_nodes.drain(self.free_nodes.len() - reusable..).map(link_id));
        let append = self.nodes.len()..self.nodes.len() + descendants - reusable;
        slots.extend(append.clone().map(link_id));
        self.nodes.resize_with(append.end, Node::default);
        let slot = |link: u32| if link == NONE { NONE } else { slots[link as usize] };

        // Folders: the incoming root's record becomes this folder's.
        let mut folder_slots = vec![NONE; sub.folders.len()];
        folder_slots[sub.nodes[0].size as usize] = self.nodes[idx].size;
        for (f, folder) in sub.folders.iter().enumerate() {
            if f as u32 == sub.nodes[0].size {
                continue;
            }
            folder_slots[f] = self.new_folder(Folder { first_child: slot(folder.first_child), ..*folder });
        }
        let root_folder = sub.folders[sub.nodes[0].size as usize];
        *self.folder_mut(idx) = Folder { first_child: slot(root_folder.first_child), ..root_folder };

        // Hard links: an inode already linked from outside the folder keeps
        // its group, which gains these paths.
        let mut by_id: HashMap<FileId, u32> = HashMap::new();
        if !sub.links.is_empty() {
            by_id = self
                .links
                .iter()
                .enumerate()
                .filter(|(_, group)| group.paths > 0)
                .map(|(g, group)| (group.id, g as u32))
                .collect();
        }
        let mut link_slots = vec![NONE; sub.links.len()];
        let mut doubled = Vec::new();
        for (g, group) in sub.links.iter().enumerate() {
            let credited = slot(group.credited);
            link_slots[g] = match by_id.get(&group.id) {
                Some(&ours) => {
                    let existing = &mut self.links[ours as usize];
                    existing.sizes = group.sizes;
                    existing.links = group.links;
                    existing.paths += group.paths;
                    if existing.credited == NONE {
                        existing.credited = credited;
                        existing.charged = group.charged;
                    } else if credited != NONE {
                        // Both trees counted this inode; undo the new count below.
                        doubled.push((credited as usize, group.charged, remap[sub.nodes[group.credited as usize].kind as usize]));
                    }
                    ours
                }
                None => {
                    let fresh = LinkGroup { credited, ..*group };
                    if let Some(free) = self.free_links.pop() {
                        self.links[free as usize] = fresh;
                        free
                    } else {
                        self.links.push(fresh);
                        (self.links.len() - 1) as u32
                    }
                }
            };
        }

        let mut nodes = sub.nodes.into_iter();
        let root = nodes.next().expect("scan always has a root");
        for (&target, mut n) in slots[1..].iter().zip(nodes) {
            n.parent = slot(n.parent);
            n.next_sibling = slot(n.next_sibling);
            n.name += name_offset;
            if n.meta & HAS_DETAILS != 0 {
                n.meta = match owner_remap[n.owner()] {
                    Some(owner) => n.meta & !(OWNER_MASK << OWNER_SHIFT) | owner << OWNER_SHIFT,
                    None => n.meta & !HAS_DETAILS,
                };
            }
            if n.is_dir() {
                n.size = folder_slots[n.size as usize];
            } else {
                n.kind = remap[n.kind as usize];
                if n.is_linked() {
                    n.link = link_slots[n.link as usize];
                }
            }
            self.nodes[target as usize] = n;
        }
        self.exceptions.absorb(sub.exceptions, slot);

        // Clone families: a family the sub-scan credited keeps that credit
        // unless one of our paths already counts it.
        let mut doubled_families = Vec::new();
        for family in &sub.families {
            let next = self.families.len() as u32;
            let f = *self.family_index.entry(family.id).or_insert(next);
            if f == next {
                self.families.push(CloneFamily { holder: NONE, ..*family });
            }
            let ours = &mut self.families[f as usize];
            ours.size = family.size;
            if family.holder != NONE {
                if ours.holder == NONE {
                    ours.holder = slot(family.holder);
                } else {
                    doubled_families.push(slot(family.holder) as usize);
                }
            }
        }
        for (&path, &f) in &sub.family_of {
            let f = self.family_index[&sub.families[f as usize].id];
            self.family_of.insert(slot(path), f);
        }
        let node = &mut self.nodes[idx];
        node.mtime = root.mtime;
        node.link = root.link;
        let kept = IS_DIR | IS_REGULAR;
        node.meta = node.meta & kept | root.meta & !kept & !(OWNER_MASK << OWNER_SHIFT);
        if root.meta & HAS_DETAILS != 0 {
            match owner_remap[root.owner()] {
                Some(owner) => node.meta |= owner << OWNER_SHIFT,
                None => node.meta &= !HAS_DETAILS,
            }
        }

        if metric != SizeMetric::Allocated {
            for &child in &slots {
                self.sort_children(child as usize, metric);
            }
        }

        // Ancestors: adjust totals and keep children sorted by size.
        let new_sizes = self.sizes(idx);
        let new_files = self.files(idx);
        let parent = self.nodes[idx].parent();
        self.add_to_folders(parent, old_sizes, old_files, false);
        self.add_to_folders(parent, new_sizes, new_files, true);
        for (path, charged, kind) in doubled {
            self.kinds[kind as usize].sizes -= charged;
            self.add_to_folders(self.nodes[path].parent(), charged, 0, false);
        }
        for path in doubled_families {
            self.set_unique(path, 0);
        }
        let mut p = parent;
        while let Some(i) = p {
            p = self.nodes[i].parent();
            self.sort_children(i, metric);
        }

        if removed_links || !sub.links.is_empty() {
            self.rebalance_hard_links(metric);
        }
        self.rebalance_families(metric);
        self.trim_free_tail();
        self.names.compact(&mut self.nodes);
    }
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
            self.scanner.lock().unwrap().tree.nodes[idx].set_read_error(true);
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
            let mut cloned = None;
            let sizes = if is_dir {
                Sizes::default()
            } else {
                let allocated = platform::disk_size(&metadata);
                cloned = if metadata.is_file() && allocated > 0 { platform::cloned(&entry.path()) } else { None };
                Sizes { allocated, logical: metadata.len(), unique: cloned.map_or(allocated, |cloned| cloned.unique.min(allocated)) }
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
                family: None,
            };
            let hard_link = if is_dir { None } else { platform::hard_link_id(&metadata) };
            let entry = Entry { family: cloned.and_then(|cloned| cloned.family), ..entry };
            batch.push(PendingNode { entry, path: directory, hard_link });
            if batch.len() == BATCH_SIZE {
                self.flush(idx, &mut batch, &mut children, &mut directories);
            }
        }
        self.flush(idx, &mut batch, &mut children, &mut directories);
        {
            let mut scanner = self.scanner.lock().unwrap();
            scanner.tree.link_children(idx, &children);
            scanner.tree.nodes[idx].set_read_error(read_error);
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
                let idx = scanner.add(Some(parent), &entry, hard_link);
                if let Some(path) = path {
                    directories.push((idx, path));
                } else {
                    files += 1;
                    bytes += scanner.tree.sizes(idx).allocated;
                }
                children.push(link_id(idx));
            }
            (files, bytes)
        };
        self.progress.files.fetch_add(files, Ordering::Relaxed);
        self.progress.bytes.fetch_add(bytes, Ordering::Relaxed);
    }
}

struct Scanner {
    tree: Tree,
    kind_map: HashMap<String, u32>,
    link_groups: HashMap<FileId, u32>,
}

/// Scans the root in parallel, building the final arena one batch at a time.
pub fn scan(root: &Path, progress: &Progress) -> Option<Tree> {
    let walk_root = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let metadata = fs::metadata(&walk_root).ok();
    let scope = platform::ScanScope::new(&walk_root, metadata.as_ref());
    let mut tree = Tree::empty(Vec::new());
    tree.names = Names::indexed();
    let mut scanner = Scanner { tree, kind_map: HashMap::new(), link_groups: HashMap::new() };
    scanner.add(None, &Entry {
        name: root.as_os_str().to_owned(),
        name_hash: name_hash(root.as_os_str().as_encoded_bytes()),
        sizes: Sizes::default(),
        is_dir: true,
        is_regular: false,
        mtime: metadata.as_ref().map_or(0, platform::mtime),
        details: metadata.as_ref().and_then(platform::entry_details),
        family: None,
    }, None);
    let walker = Walker { scanner: Mutex::new(scanner), scope, progress };
    walker.walk(0, &walk_root);
    if progress.cancel.load(Ordering::Relaxed) {
        return None;
    }
    let tree = walker.scanner.into_inner().unwrap().finish();
    (!progress.cancel.load(Ordering::Relaxed)).then_some(tree)
}

impl Scanner {
    /// Packs `entry` into a new node and counts a file towards its kind.
    /// Folder totals and children are filled in later.
    fn add(&mut self, parent: Option<usize>, entry: &Entry, hard_link: Option<FileId>) -> usize {
        let tree = &mut self.tree;
        let idx = tree.nodes.len();
        let key = link_id(idx);
        let name = tree.names.intern(entry.name.as_encoded_bytes(), entry.name_hash);
        let mut meta = if entry.is_dir { IS_DIR } else { 0 } | if entry.is_regular { IS_REGULAR } else { 0 };
        let ino = entry.details.map(|details| {
            let (dev, ino) = details.identity;
            if let Some(owner) = tree.owners.intern((dev, details.owner, details.group)) {
                meta |= HAS_DETAILS
                    | u32::from(details.mode) & MODE_MASK
                    | owner << OWNER_SHIFT
                    | details.storage.code() << STORAGE_SHIFT;
            }
            ino
        });
        let mut node = Node {
            name,
            parent: parent.map_or(NONE, link_id),
            mtime: u32::try_from(entry.mtime.max(0)).unwrap_or(u32::MAX),
            kind: NO_KIND,
            meta,
            ..Node::default()
        };
        if entry.is_dir {
            node.size = tree.new_folder(Folder { ino: ino.unwrap_or(0), ..Folder::default() });
            node.link = entry.details.map_or(0, |details| details.links);
            tree.nodes.push(node);
            return idx;
        }

        node.kind = self.kind_for(&entry.name.to_string_lossy());
        let tree = &mut self.tree;
        if let Some(id) = hard_link {
            let next = tree.links.len() as u32;
            let group = *self.link_groups.entry(id).or_insert(next);
            if group == next {
                let links = entry.details.map_or(2, |details| details.links);
                // The first path seen counts the bytes.
                tree.links.push(LinkGroup { id, sizes: entry.sizes, charged: entry.sizes, credited: key, links, paths: 0 });
            }
            tree.links[group as usize].paths += 1;
            node.link = group;
            node.meta |= HARD_LINK;
            tree.nodes.push(node);
        } else {
            let folder_ino = parent.map_or(0, |parent| tree.folder(parent).ino);
            let delta = ino.map_or(0, |ino| ino.wrapping_sub(folder_ino) as i64);
            node.link = match i32::try_from(delta) {
                Ok(delta) if delta as u32 != FAR_INO => delta as u32,
                _ => {
                    tree.exceptions.ino.insert(key, ino.unwrap_or(0));
                    FAR_INO
                }
            };
            tree.nodes.push(node);
            tree.set_file_sizes(idx, entry.sizes);
        }
        if let (Some((id, size)), Some(details)) = (entry.family, entry.details) {
            tree.join_family(idx, (details.identity.0, id), size);
        }
        let sizes = tree.sizes(idx);
        let kind = &mut tree.kinds[tree.nodes[idx].kind as usize];
        kind.sizes += sizes;
        kind.count += 1;
        idx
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
        let kinds = &mut self.tree.kinds;
        let kind = kinds.len() as u32;
        let name = if key.is_empty() { "(no extension)".into() } else { format!(".{key}") };
        kinds.push(KindStat { name, sizes: Sizes::default(), count: 0, color: [0; 3] });
        self.kind_map.insert(key.into_owned(), kind);
        kind
    }

    fn finish(self) -> Tree {
        let mut tree = self.tree;
        // The name index is only needed while names arrive. The buffer keeps
        // its spare capacity: those pages were never touched, while
        // shrinking could copy the whole buffer.
        tree.names.index = None;
        tree.owners.index = HashMap::new();

        // Every parent was inserted before its children. Walking backwards
        // gives each folder its full totals before adding them to its parent.
        for idx in (1..tree.nodes.len()).rev() {
            let (sizes, files) = (tree.sizes(idx), tree.files(idx) as u32);
            let parent = tree.nodes[idx].parent().expect("scan node has a parent");
            let folder = tree.folder_mut(parent);
            folder.sizes += sizes;
            folder.files += files;
        }
        tree.credit_families();

        // Sort children largest first (required by the treemap layout).
        tree.sort_by_size(SizeMetric::Allocated);

        // Order kinds by size and remap the indices stored in the nodes.
        let mut order: Vec<usize> = (0..tree.kinds.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(tree.kinds[i].sizes.get(SizeMetric::default())));
        let mut remap = vec![0u32; order.len()];
        for (new, &old) in order.iter().enumerate() {
            remap[old] = new as u32;
        }
        let mut unreadable_dirs = 0;
        for n in &mut tree.nodes {
            unreadable_dirs += u64::from(n.read_error());
            if n.kind != NO_KIND {
                n.kind = remap[n.kind as usize];
            }
        }
        let mut old: Vec<Option<KindStat>> = std::mem::take(&mut tree.kinds).into_iter().map(Some).collect();
        tree.kinds = order.iter().map(|&o| old[o].take().unwrap()).collect();
        for (rank, k) in tree.kinds.iter_mut().enumerate() {
            k.color = crate::kinds::color_for_rank(rank);
        }
        tree.unreadable_dirs = unreadable_dirs;
        tree
    }
}

#[cfg(test)]
impl Tree {
    /// Panics unless totals, kind statistics, hard-link charges, links and
    /// child order all agree.
    pub(crate) fn check_invariants(&self, metric: SizeMetric) {
        let mut kinds = vec![(Sizes::default(), 0u64); self.kinds.len()];
        let mut paths = vec![(0u32, Sizes::default()); self.links.len()];
        for idx in (0..self.nodes.len()).filter(|&idx| self.is_live(idx)) {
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
                let kind = &mut kinds[self.kind(idx) as usize];
                kind.0 += self.sizes(idx);
                kind.1 += 1;
                if self.nodes[idx].is_linked() {
                    let group = &mut paths[self.nodes[idx].link as usize];
                    group.0 += 1;
                    group.1 += self.sizes(idx);
                }
            }
        }
        for (stat, (sizes, count)) in self.kinds.iter().zip(kinds) {
            assert_eq!((stat.sizes, stat.count), (sizes, count), "kind {}", stat.name);
        }
        for (f, family) in self.families.iter().enumerate() {
            if family.holder != NONE {
                let holder = family.holder as usize;
                assert!(self.is_live(holder), "a clone family's holder was removed");
                assert_eq!(self.family_of.get(&family.holder), Some(&(f as u32)), "holder outside its family");
                let sizes = self.file_sizes(holder);
                assert_eq!(sizes.unique, sizes.allocated, "holder counts the shared blocks");
            }
        }
        for (group, (count, charged)) in self.links.iter().zip(paths) {
            assert_eq!(group.paths, count, "paths of a linked inode");
            if count > 0 {
                assert_eq!(charged, group.sizes, "a linked inode is charged once, in full");
            }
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
        assert_eq!(tree.sizes(0), rescan(&root).sizes(0));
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
    fn packed_sizes_round_trip() {
        const GIB: u64 = 1 << 30;
        let cases = [
            (0, 0, 0),
            (4096, 1, 4096),
            (4096, 4095, 4096),
            (4096, 4096, 4096),
            (8192, 4097, 8192),
            (0, 10, 0),
            (10, 10, 10),
            (12_288, 100, 12_288),
            ((u64::from(u32::MAX) - 1).next_multiple_of(4096), u64::from(u32::MAX) - 1, (u64::from(u32::MAX) - 1).next_multiple_of(4096)),
            (u64::from(u32::MAX).next_multiple_of(4096), u64::from(u32::MAX), u64::from(u32::MAX).next_multiple_of(4096)),
            (4096, 5 * GIB, 4096),
            (6 * GIB, 5 * GIB, 6 * GIB),
            (5 * GIB, 5 * GIB, 5 * GIB),
            (8192, 8000, 0),
            (8192, 8000, 4096),
            (6 * GIB, 5 * GIB, 0),
        ];
        let kind = KindStat { name: ".bin".into(), sizes: Sizes::default(), count: 0, color: [0; 3] };
        let mut tree = Tree::synthetic(vec![kind]);
        let folder = tree.push_child(0, "folder", Sizes::default(), NO_KIND);
        let files: Vec<usize> = cases
            .iter()
            .enumerate()
            .map(|(i, &(allocated, logical, unique))| tree.push_child(folder, &format!("{i}.bin"), Sizes { allocated, logical, unique }, 0))
            .collect();
        for (&idx, &(allocated, logical, unique)) in files.iter().zip(&cases) {
            assert_eq!(tree.entry_sizes(idx), Sizes { allocated, logical, unique }, "case {idx}");
        }
        let total = cases.iter().fold(Sizes::default(), |mut sum, &(allocated, logical, unique)| {
            sum += Sizes { allocated, logical, unique };
            sum
        });
        assert_eq!(tree.sizes(0), total);
        assert_eq!(tree.files(0), cases.len() as u64);
    }

    #[cfg(unix)]
    #[test]
    fn scanned_sizes_and_identities_match_the_file_system() {
        use std::os::unix::fs::MetadataExt;
        let root = std::env::temp_dir().join(format!("dinv-exact-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let inner = root.join("inner");
        fs::create_dir_all(&inner).unwrap();
        write(&inner.join("small.txt"), 10);
        write(&inner.join("block.txt"), 8192);
        fs::File::create(inner.join("huge.bin")).unwrap().set_len(5 << 30).unwrap();
        std::os::unix::fs::symlink("small.txt", inner.join("link")).unwrap();
        fs::hard_link(inner.join("small.txt"), root.join("alias.txt")).unwrap();

        let check = |tree: &Tree| {
            tree.check_invariants(SizeMetric::Allocated);
            for path in [&root, &inner, &inner.join("small.txt"), &inner.join("block.txt"), &inner.join("huge.bin"),
                         &inner.join("link"), &root.join("alias.txt")] {
                let idx = tree.find_path(path).unwrap();
                let metadata = fs::symlink_metadata(path).unwrap();
                let details = tree.details(idx).unwrap();
                assert_eq!(details.identity, (metadata.dev(), metadata.ino()), "{}", path.display());
                assert_eq!(u64::from(details.links), metadata.nlink(), "{}", path.display());
                if !metadata.is_dir() {
                    let allocated = crate::platform::disk_size(&metadata);
                    let expected = Sizes { allocated, logical: metadata.len(), unique: allocated };
                    assert_eq!(tree.entry_sizes(idx), expected, "{}", path.display());
                }
            }
        };
        let mut tree = scan(&root, &Progress::default()).unwrap();
        check(&tree);
        let inner_idx = tree.find_path(&inner).unwrap();
        tree.replace_subtree(inner_idx, scan(&inner, &Progress::default()).unwrap(), SizeMetric::Allocated);
        check(&tree);

        let huge = tree.find_path(&inner.join("huge.bin")).unwrap();
        fs::remove_file(inner.join("huge.bin")).unwrap();
        tree.remove(huge, SizeMetric::Allocated);
        tree.check_invariants(SizeMetric::Allocated);
        assert_eq!(tree.sizes(0), scan(&root, &Progress::default()).unwrap().sizes(0));
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn clones_count_only_their_unshared_blocks() {
        use std::os::unix::ffi::OsStrExt;
        const MIB: u64 = 1 << 20;
        let root = std::env::temp_dir().join(format!("dinv-clone-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        for dir in ["a", "sub", "h"] {
            fs::create_dir_all(root.join(dir)).unwrap();
        }
        let c = |path: &Path| std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        let clone = |from: &str, to: &str| {
            // SAFETY: both arguments are valid NUL-terminated paths.
            assert_eq!(unsafe { libc::clonefile(c(&root.join(from)).as_ptr(), c(&root.join(to)).as_ptr(), 0) }, 0);
        };
        fs::write(root.join("a/original.bin"), vec![7u8; MIB as usize]).unwrap();
        clone("a/original.bin", "sub/clone.bin");
        clone("a/original.bin", "edited.bin");
        let mut edited = fs::OpenOptions::new().write(true).open(root.join("edited.bin")).unwrap();
        std::io::Write::write_all(&mut edited, &[1u8; 4096]).unwrap();
        edited.sync_all().unwrap();
        // A hard-linked original: its clone counts the shared blocks.
        fs::write(root.join("h/x.bin"), vec![8u8; MIB as usize]).unwrap();
        fs::hard_link(root.join("h/x.bin"), root.join("h/y.bin")).unwrap();
        clone("h/x.bin", "h/z.bin");

        let metric = SizeMetric::Unique;
        let mut tree = scan(&root, &Progress::default()).unwrap();
        tree.sort_by_size(metric);
        tree.check_invariants(metric);
        let unique = |tree: &Tree, name| tree.entry_sizes(find(tree, name)).unique;
        assert_eq!(tree.entry_sizes(find(&tree, "original.bin")).allocated, MIB);
        assert_eq!((unique(&tree, "original.bin"), unique(&tree, "clone.bin")), (MIB, 0));
        assert_eq!((unique(&tree, "x.bin"), unique(&tree, "z.bin")), (0, MIB));
        let edited = tree.entry_sizes(find(&tree, "edited.bin"));
        assert!(edited.unique > 0 && edited.unique < edited.allocated, "{edited:?}");
        let total = 2 * MIB + edited.unique;
        assert_eq!(tree.sizes(0).unique, total);

        // Rescanning either side of the family keeps one credit.
        for dir in ["a", "sub", "h"] {
            let idx = tree.find_path(&root.join(dir)).unwrap();
            tree.replace_subtree(idx, scan(&root.join(dir), &Progress::default()).unwrap(), metric);
            tree.check_invariants(metric);
            assert_eq!(tree.sizes(0).unique, total, "after rescanning {dir}");
            assert_eq!(unique(&tree, "original.bin"), MIB);
        }
        // Without its clone, the original no longer frees the shared blocks.
        tree.remove(find(&tree, "clone.bin"), metric);
        tree.check_invariants(metric);
        assert_eq!(unique(&tree, "original.bin"), 0);
        assert_eq!(tree.sizes(0).unique, MIB + edited.unique);
        // Without the original in the scan, no one counts the shared blocks.
        assert_eq!(scan(&root.join("sub"), &Progress::default()).unwrap().sizes(0).unique, 0);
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
        for metric in [SizeMetric::Logical, SizeMetric::Unique, SizeMetric::Allocated, SizeMetric::Logical] {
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
        assert_eq!(tree.sizes(0), fresh_scan(&root).sizes(0));

        let credited = [first, second].into_iter().find(|path| {
            tree.sizes(tree.find_path(path).unwrap()).logical > 0
        }).unwrap();
        let credited_idx = tree.find_path(&credited).unwrap();
        fs::remove_file(credited).unwrap();
        tree.remove(credited_idx, SizeMetric::Logical);
        tree.check_invariants(SizeMetric::Logical);
        assert_eq!(tree.files(0), 1);
        assert_eq!(tree.sizes(0), fresh_scan(&root).sizes(0));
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
        assert_eq!(std::mem::size_of::<Node>(), 32);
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
