//! The main window: folder hierarchy, treemap and file kind statistics, with
//! a synchronized selection — modelled after Disk Inventory X.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bytesize::ByteSize;
use eframe::egui::{
    self, Align, Color32, ColorImage, Key, Layout as ELayout, RichText, ScrollArea, Sense, Stroke,
    TextureHandle, TextureOptions, Vec2,
};

use crate::file_actions::{Action as FileAction, Job as FileJob, Request as FileRequest, Selection};
use crate::platform::{self, CMD, REVEAL_LABEL};
use crate::scan::{self, Progress, SizeMetric, Tree, NO_KIND};

const UNIQUE_HINT: &str = "Space that deleting would free: blocks shared with APFS clones (such as pnpm copies) count only while another copy keeps them, so copies that are all inside one folder count as 0";
use crate::search::{self, BrowseMode, SortBy};
use crate::treemap::{self, Layout};
use crate::volumes::{self, Volume};

fn fmt_size(bytes: u64) -> String {
    ByteSize(bytes).to_string()
}

fn rgb(c: [u8; 3]) -> Color32 {
    Color32::from_rgb(c[0], c[1], c[2])
}

enum Screen {
    Start,
    Scanning { path: PathBuf, progress: Arc<Progress>, rx: Receiver<Option<Tree>>, started: Instant },
    Main,
}

struct TreemapCache {
    texture: TextureHandle,
    layout: Layout,
    size: [usize; 2],
    root: usize,
    generation: u64,
    focused_kind: Option<u32>,
    /// The size the view last asked for, and when it changed. While the view
    /// keeps resizing (say, a window being maximized) the old image is
    /// stretched, and the treemap is drawn again once the size settles.
    wanted: ([usize; 2], Instant),
}

/// How long the view's size must stay put before the treemap is redrawn.
const RESIZE_SETTLE: Duration = Duration::from_millis(150);

struct ListCache {
    key: BrowseKey,
    rows: Result<search::Rows, String>,
}

#[derive(PartialEq, Eq)]
struct BrowseKey {
    mode: BrowseMode,
    kind: Option<u32>,
    query: String,
    generation: u64,
    sort: SortBy,
    reverse: bool,
}

/// A background rescan of one folder.
struct Rescan {
    idx: usize,
    path: PathBuf,
    progress: Arc<Progress>,
    rx: Receiver<Option<Tree>>,
}

struct ViewState {
    zoom: PathBuf,
    selected: Option<PathBuf>,
    members: Vec<PathBuf>,
    anchor: Option<PathBuf>,
    expanded: Vec<PathBuf>,
    kind_filter: Option<String>,
}

fn surviving_path(tree: &Tree, path: &Path) -> Option<usize> {
    path.ancestors().find_map(|ancestor| tree.find_path(ancestor))
}

pub struct App {
    screen: Screen,
    tree: Option<Tree>,
    /// Bumped whenever the tree changes, to invalidate caches.
    generation: u64,
    size_metric: SizeMetric,
    zoom: usize,
    selection: Selection,
    hovered: Option<usize>,
    /// The folder-tree row under the pointer, highlighted in the treemap.
    tree_hovered: Option<usize>,
    expanded: HashSet<usize>,
    scroll_to_selection: bool,
    treemap: Option<TreemapCache>,
    kind_filter: Option<u32>,
    browse_mode: BrowseMode,
    browse_sort: SortBy,
    browse_reverse: bool,
    browse_details: bool,
    search: String,
    list: Option<ListCache>,
    show_list: bool,
    show_inspector: bool,
    show_duplicates: bool,
    duplicates: crate::duplicates::Finder,
    file_request: Option<FileRequest>,
    file_job: Option<FileJob>,
    close_after_file_job: bool,
    file_notice: Option<String>,
    error: Option<String>,
    volumes: Vec<Volume>,
    home: Option<PathBuf>,
    volumes_refreshed: Instant,
    rescan: Option<Rescan>,
}

impl App {
    pub fn new(initial: Option<PathBuf>) -> Self {
        let mut app = Self {
            screen: Screen::Start,
            tree: None,
            generation: 0,
            size_metric: SizeMetric::default(),
            zoom: 0,
            selection: Selection::default(),
            hovered: None,
            tree_hovered: None,
            expanded: HashSet::new(),
            scroll_to_selection: false,
            treemap: None,
            kind_filter: None,
            browse_mode: BrowseMode::default(),
            browse_sort: SortBy::default(),
            browse_reverse: false,
            browse_details: false,
            search: String::new(),
            list: None,
            show_list: false,
            show_inspector: true,
            show_duplicates: false,
            duplicates: crate::duplicates::Finder::default(),
            file_request: None,
            file_job: None,
            close_after_file_job: false,
            file_notice: None,
            error: None,
            volumes: volumes::list(),
            home: volumes::home(),
            volumes_refreshed: Instant::now(),
            rescan: None,
        };
        if let Some(p) = initial {
            app.start_scan(p);
        }
        app
    }

    fn start_scan(&mut self, path: PathBuf) {
        if self.file_job.is_some() {
            return;
        }
        self.duplicates = crate::duplicates::Finder::default();
        self.file_request = None;
        if let Some(rescan) = self.rescan.take() {
            rescan.progress.cancel.store(true, Ordering::Relaxed);
        }
        let progress = Arc::new(Progress::default());
        let (tx, rx) = mpsc::channel();
        let (p, prog) = (path.clone(), progress.clone());
        std::thread::spawn(move || {
            let _ = tx.send(scan::scan(&p, &prog));
        });
        self.screen = Screen::Scanning { path, progress, rx, started: Instant::now() };
    }

    /// Rescans only the folder `idx` (or the folder containing it) in the
    /// background — handy after cleaning up, without rescanning everything.
    fn rescan_folder(&mut self, idx: usize) {
        let Some(tree) = &self.tree else { return };
        if self.rescan.is_some() || self.file_job.is_some() {
            return;
        }
        let idx = if tree.nodes[idx].is_dir() { idx } else { tree.nodes[idx].parent().unwrap_or(0) };
        if idx == 0 {
            // The scan root itself: that is a full rescan.
            return self.start_scan(tree.path(0));
        }
        self.file_request = None;
        let path = tree.path(idx);
        let progress = Arc::new(Progress::default());
        let (tx, rx) = mpsc::channel();
        let (p, prog) = (path.clone(), progress.clone());
        std::thread::spawn(move || {
            let _ = tx.send(scan::scan(&p, &prog));
        });
        self.rescan = Some(Rescan { idx, path, progress, rx });
    }

    fn poll_rescan(&mut self, ctx: &egui::Context) {
        let Some(r) = &self.rescan else { return };
        let result = match r.rx.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(Duration::from_millis(100));
                return;
            }
            Err(mpsc::TryRecvError::Disconnected) => None,
        };
        let idx = r.idx;
        self.rescan = None;
        let view = self.view_state();
        let (Some(sub), Some(tree)) = (result, &mut self.tree) else { return };
        tree.replace_subtree(idx, sub, self.size_metric);
        self.restore_view(view);
        self.hovered = None;
        self.tree_hovered = None;
        self.generation += 1;
    }

    fn set_tree(&mut self, mut tree: Tree) {
        let view = self.tree.as_ref()
            .filter(|previous| previous.path(0) == tree.path(0))
            .and_then(|_| self.view_state());
        if self.size_metric != SizeMetric::Allocated {
            tree.sort_by_size(self.size_metric);
        }
        self.tree = Some(tree);
        self.restore_view(view);
        self.hovered = None;
        self.tree_hovered = None;
        self.generation += 1;
        self.treemap = None;
        self.list = None;
        self.screen = Screen::Main;
    }

    fn view_state(&self) -> Option<ViewState> {
        let tree = self.tree.as_ref()?;
        Some(ViewState {
            zoom: tree.path(self.zoom),
            selected: self.selection.primary.map(|idx| tree.path(idx)),
            members: self.selection.members.iter().map(|&idx| tree.path(idx)).collect(),
            anchor: self.selection.anchor.map(|idx| tree.path(idx)),
            expanded: self.expanded.iter().map(|&idx| tree.path(idx)).collect(),
            kind_filter: self.kind_filter.map(|idx| tree.kinds[idx as usize].name.clone()),
        })
    }

    fn restore_view(&mut self, view: Option<ViewState>) {
        self.zoom = 0;
        self.selection.replace(None);
        self.expanded = HashSet::from([0]);
        self.kind_filter = None;
        self.scroll_to_selection = false;

        let (Some(view), Some(tree)) = (view, &self.tree) else { return };
        self.zoom = surviving_path(tree, &view.zoom).unwrap_or(0);
        self.selection.members = view.members.iter().filter_map(|path| tree.find_path(path)).collect();
        self.selection.primary = view.selected.as_deref().and_then(|path| tree.find_path(path))
            .or_else(|| self.selection.members.iter().min().copied())
            .or_else(|| view.selected.as_deref().and_then(|path| surviving_path(tree, path)));
        self.selection.members.extend(self.selection.primary);
        self.selection.anchor = view.anchor.as_deref().and_then(|path| tree.find_path(path)).or(self.selection.primary);
        self.expanded = view.expanded.iter().filter_map(|path| tree.find_path(path)).collect();
        self.kind_filter = view.kind_filter.and_then(|name| {
            tree.kinds.iter().position(|kind| kind.name == name && kind.count > 0).map(|idx| idx as u32)
        });
    }

    fn select(&mut self, idx: usize) {
        self.selection.replace(Some(idx));
        self.focus_selection();
    }

    fn select_row(&mut self, idx: usize, order: impl IntoIterator<Item = usize>, modifiers: egui::Modifiers) {
        self.selection.click(idx, order, modifiers.command, modifiers.shift);
        self.focus_selection();
    }

    fn context_selection(&mut self, idx: usize) {
        if self.selection.members.contains(&idx) {
            self.selection.primary = Some(idx);
        } else {
            self.selection.replace(Some(idx));
        }
        self.focus_selection();
    }

    fn focus_selection(&mut self) {
        let (Some(tree), Some(idx)) = (&self.tree, self.selection.primary) else { return };
        let mut parent = tree.nodes[idx].parent();
        while let Some(idx) = parent {
            self.expanded.insert(idx);
            parent = tree.nodes[idx].parent();
        }
        if !tree.is_ancestor(self.zoom, idx) {
            self.zoom = 0;
        }
        self.scroll_to_selection = true;
    }

    fn zoom_in(&mut self) {
        let (Some(tree), Some(sel)) = (&self.tree, self.selection.primary) else { return };
        // Zoom to the child of the current zoom root on the way to the selection.
        let mut target = sel;
        while let Some(p) = tree.nodes[target].parent() {
            if p == self.zoom {
                break;
            }
            target = p;
        }
        if !tree.nodes[target].is_dir() {
            target = tree.nodes[target].parent().unwrap_or(0);
        }
        self.zoom = target;
    }

    fn zoom_out(&mut self) {
        if let Some(tree) = &self.tree
            && let Some(p) = tree.nodes[self.zoom].parent() {
                self.zoom = p;
            }
    }

    fn reveal(&self, idx: usize) {
        if let Some(tree) = &self.tree {
            platform::reveal(&tree.path(idx));
        }
    }

    fn open(&self, idx: usize) {
        if let Some(tree) = &self.tree {
            platform::open(&tree.path(idx));
        }
    }

    fn reveal_selection(&self) {
        let Some(tree) = &self.tree else { return };
        let mut selected = self.selection.top_level(tree);
        if selected.is_empty() {
            selected.extend(self.selection.primary);
        }
        let paths: Vec<_> = selected.into_iter().map(|idx| {
            let path = tree.path(idx);
            std::path::absolute(&path).unwrap_or(path)
        }).collect();
        platform::reveal_many(&paths);
    }

    fn can_manage_files(&self) -> bool {
        self.file_request.is_none() && self.file_job.is_none() && self.rescan.is_none()
            && self.selection.members.iter().any(|&idx| idx != 0)
    }

    fn request_file_action(&mut self, action: FileAction) {
        if !self.can_manage_files() {
            return;
        }
        let Some(tree) = &self.tree else { return };
        let items = self.selection.top_level(tree).into_iter()
            .map(|idx| crate::file_actions::Item::from_tree(tree, idx)).collect();
        self.file_request = Some(FileRequest { action, items });
    }

    fn pick_move_destination(&mut self) {
        if self.can_manage_files() && let Some(folder) = rfd::FileDialog::new().pick_folder() {
            self.request_file_action(FileAction::Move(folder));
        }
    }

    fn poll_file_job(&mut self, ctx: &egui::Context) {
        let Some(job) = &self.file_job else { return };
        let outcome = match job.poll() {
            Ok(outcome) => outcome,
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(Duration::from_millis(100));
                return;
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                self.file_job = None;
                self.error = Some("The file operation ended unexpectedly. Rescan to refresh the results.".into());
                return;
            }
        };
        self.file_job = None;
        let count = outcome.completed.len();
        let staged = if outcome.stopped { "Stopped · " } else { "" };
        let result = match outcome.action {
            FileAction::Trash => "moved to Trash",
            FileAction::Move(_) => "moved",
        };
        let notice = format!("{staged}{count} of {} items {result}", outcome.total);
        if !outcome.failures.is_empty() {
            let failures = outcome.failures.iter().take(8).cloned().collect::<Vec<_>>().join("\n");
            self.error = Some(format!("{notice}\n{} failed\n{failures}", outcome.failures.len()));
        }
        self.file_notice = Some(notice);
        if count == 0 {
            return;
        }

        match outcome.action {
            FileAction::Trash => {
                let view = self.view_state();
                if let Some(tree) = &mut self.tree {
                    for idx in outcome.completed {
                        tree.remove(idx, self.size_metric);
                    }
                }
                self.restore_view(view);
                self.hovered = None;
                self.tree_hovered = None;
                self.generation += 1;
            }
            FileAction::Move(_) => {
                if let Some(tree) = &self.tree {
                    self.start_scan(tree.path(0));
                }
            }
        }
    }

    fn apply(&mut self, action: MenuAction, idx: usize) {
        match action {
            MenuAction::Reveal => self.reveal_selection(),
            MenuAction::Open => self.open(idx),
            MenuAction::ZoomIn => self.zoom_in(),
            MenuAction::Trash => self.request_file_action(FileAction::Trash),
            MenuAction::Move => self.pick_move_destination(),
            MenuAction::Rescan => self.rescan_folder(idx),
        }
    }

    // ---------------------------------------------------------------- screens

    fn start_screen(&mut self, ctx: &egui::Context) {
        if self.volumes_refreshed.elapsed() > Duration::from_secs(2) {
            self.volumes = volumes::list();
            self.volumes_refreshed = Instant::now();
        }
        ctx.request_repaint_after(Duration::from_secs(2));

        let mut chosen = None;
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                ui.add_space(30.0);
                ui.heading(RichText::new("Disk Inventory NG").size(28.0));
                ui.label("Choose a volume or folder to see where your disk space has gone.");
                ui.add_space(20.0);
            });
            ui.horizontal(|ui| {
                ui.add_space((ui.available_width() - 560.0).max(0.0) / 2.0);
                ui.vertical(|ui| {
                    ui.set_width(560.0);
                    for v in &self.volumes {
                        let used = v.total.saturating_sub(v.free);
                        ui.group(|ui| {
                            ui.set_width(540.0);
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("🖴").size(28.0));
                                ui.vertical(|ui| {
                                    ui.strong(&v.name);
                                    ui.label(format!(
                                        "{} total, {} free — {}",
                                        fmt_size(v.total),
                                        fmt_size(v.free),
                                        v.path.display()
                                    ));
                                    let frac = if v.total > 0 { used as f32 / v.total as f32 } else { 0.0 };
                                    ui.add(egui::ProgressBar::new(frac).desired_width(380.0));
                                });
                                ui.with_layout(ELayout::right_to_left(Align::Center), |ui| {
                                    if ui.button("Scan").clicked() {
                                        chosen = Some(v.path.clone());
                                    }
                                });
                            });
                        });
                    }
                    if let Some(home) = &self.home {
                        ui.group(|ui| {
                            ui.set_width(540.0);
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("🏠").size(28.0));
                                ui.vertical(|ui| {
                                    ui.strong("Home Folder");
                                    ui.label(home.display().to_string());
                                });
                                ui.with_layout(ELayout::right_to_left(Align::Center), |ui| {
                                    if ui.button("Scan").clicked() {
                                        chosen = Some(home.clone());
                                    }
                                });
                            });
                        });
                    }
                    ui.add_space(12.0);
                    if ui.button("📂 Scan Folder…").clicked() {
                        chosen = rfd::FileDialog::new().pick_folder();
                    }
                });
            });
        });
        if let Some(p) = chosen {
            self.start_scan(p);
        }
    }

    fn scanning_screen(&mut self, ctx: &egui::Context) {
        let Screen::Scanning { path, progress, rx, started } = &self.screen else { return };
        match rx.try_recv() {
            Ok(Some(tree)) => return self.set_tree(tree),
            Ok(None) | Err(mpsc::TryRecvError::Disconnected) => {
                self.screen = if self.tree.is_some() { Screen::Main } else { Screen::Start };
                return;
            }
            Err(mpsc::TryRecvError::Empty) => {}
        }
        ctx.request_repaint_after(Duration::from_millis(100));
        let mut cancel = false;
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                ui.add_space(80.0);
                ui.heading(format!("Scanning {}", path.display()));
                ui.add_space(10.0);
                ui.spinner();
                ui.label(format!(
                    "{} files, {} — {:.0} s",
                    progress.files.load(Ordering::Relaxed),
                    fmt_size(progress.bytes.load(Ordering::Relaxed)),
                    started.elapsed().as_secs_f32()
                ));
                if let Err(error) = show_read_errors(ui, progress.unreadable_dirs.load(Ordering::Relaxed)) {
                    self.error = Some(error.to_string());
                }
                let current = progress.current.lock().map(|s| s.clone()).unwrap_or_default();
                ui.add(egui::Label::new(RichText::new(current).weak().small()).truncate());
                ui.add_space(10.0);
                cancel = ui.button("Cancel").clicked();
            });
        });
        if cancel {
            progress.cancel.store(true, Ordering::Relaxed);
        }
        self.error_dialog(ctx);
    }

    fn main_screen(&mut self, ctx: &egui::Context) {
        self.poll_file_job(ctx);
        if !matches!(self.screen, Screen::Main) {
            return;
        }
        self.poll_rescan(ctx);
        self.shortcuts(ctx);
        self.toolbar(ctx);
        self.status_bar(ctx);
        if self.show_list {
            self.selection_list(ctx);
        }
        egui::SidePanel::left("hierarchy")
            .resizable(true)
            .default_width(340.0)
            .show(ctx, |ui| self.hierarchy(ui));
        egui::SidePanel::right("kinds")
            .resizable(true)
            .default_width(280.0)
            .show(ctx, |ui| self.kinds_panel(ui));
        egui::CentralPanel::default()
            .frame(egui::Frame::none())
            .show(ctx, |ui| self.treemap_view(ui));
        self.duplicates.update(self.generation, self.tree.as_ref());
        if self.show_duplicates
            && let Some(tree) = &self.tree
            && let Some(idx) = self.duplicates.ui(ctx, tree, &mut self.show_duplicates)
        {
            self.select(idx);
        }
        self.dialogs(ctx);
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input() {
            return;
        }
        let (zin, zout, up, reveal, trash) = ctx.input(|i| {
            (
                i.modifiers.command && i.key_pressed(Key::ArrowDown),
                i.modifiers.command && i.key_pressed(Key::ArrowUp),
                !i.modifiers.command && i.key_pressed(Key::ArrowUp) && i.modifiers.alt,
                i.modifiers.command && i.key_pressed(Key::R),
                i.key_pressed(Key::Delete),
            )
        });
        if zin {
            self.zoom_in();
        }
        if zout {
            self.zoom_out();
        }
        if up
            && let (Some(t), Some(s)) = (&self.tree, self.selection.primary)
                && let Some(p) = t.nodes[s].parent() {
                    self.select(p);
                }
        if reveal && self.selection.primary.is_some() {
            self.reveal_selection();
        }
        if trash && self.file_request.is_none() {
            self.request_file_action(FileAction::Trash);
        }
    }

    fn toolbar(&mut self, ctx: &egui::Context) {
        let previous_metric = self.size_metric;
        egui::TopBottomPanel::top("toolbar").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                let has_sel = self.selection.primary.is_some();
                if ui.add_enabled(self.file_job.is_none(), egui::Button::new("🖴 Locations")).clicked() {
                    self.screen = Screen::Start;
                }
                if ui.add_enabled(self.file_job.is_none(), egui::Button::new("⟳ Rescan")).clicked()
                    && let Some(t) = &self.tree {
                        self.start_scan(t.path(0));
                    }
                ui.separator();
                if ui.add_enabled(has_sel, egui::Button::new("🔍 Zoom In")).on_hover_text(format!("{CMD}↓")).clicked() {
                    self.zoom_in();
                }
                if ui.add_enabled(self.zoom != 0, egui::Button::new("Zoom Out")).on_hover_text(format!("{CMD}↑")).clicked() {
                    self.zoom_out();
                }
                ui.separator();
                if ui.add_enabled(has_sel, egui::Button::new(REVEAL_LABEL)).on_hover_text(format!("{CMD}R")).clicked() {
                    self.reveal_selection();
                }
                if ui.add_enabled(self.can_manage_files(), egui::Button::new("Move to Folder…")).clicked() {
                    self.pick_move_destination();
                }
                if ui.add_enabled(self.can_manage_files(), egui::Button::new("Move to Trash…")).clicked() {
                    self.request_file_action(FileAction::Trash);
                }
                ui.separator();
                egui::ComboBox::from_id_salt("size_metric")
                    .selected_text(self.size_metric.label())
                    .show_ui(ui, |ui| {
                        for &metric in SizeMetric::ALL {
                            let option = ui.selectable_value(&mut self.size_metric, metric, metric.label());
                            if metric == SizeMetric::Unique {
                                option.on_hover_text(UNIQUE_HINT);
                            }
                        }
                    })
                    .response.on_hover_text("Size used to sort files and draw the treemap");
                ui.toggle_value(&mut self.show_list, "Browse");
                ui.toggle_value(&mut self.show_duplicates, "Duplicates");
                ui.toggle_value(&mut self.show_inspector, "Inspector");
            });
        });
        if self.size_metric != previous_metric && let Some(tree) = &mut self.tree {
            tree.sort_by_size(self.size_metric);
            self.generation += 1;
        }
    }

    fn status_bar(&mut self, ctx: &egui::Context) {
        let Some(tree) = &self.tree else { return };
        egui::TopBottomPanel::bottom("status").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.scope(|ui| {
                    ui.set_max_width(ui.available_width() / 4.0);
                    ui.add(egui::Label::new(tree.path(0).display().to_string()).truncate());
                });
                ui.label(format!("— {} in {} files", fmt_size(tree.size(0, self.size_metric)), tree.files(0)));
                if let Err(error) = show_read_errors(ui, tree.unreadable_dirs) {
                    self.error = Some(error.to_string());
                }
                if let Some(r) = &self.rescan {
                    ui.separator();
                    ui.spinner();
                    ui.label(format!("Rescanning — {} files", r.progress.files.load(Ordering::Relaxed)))
                        .on_hover_text(r.path.to_string_lossy());
                }
                if let Some(job) = &self.file_job {
                    ui.separator();
                    ui.spinner();
                    ui.label(format!("{} · {} of {}", job.label(), job.processed(), job.total));
                    if ui.button("Stop").on_hover_text("Finish the current item, then stop").clicked() {
                        job.stop();
                    }
                } else if let Some(notice) = &self.file_notice {
                    ui.separator();
                    ui.label(notice);
                }
                if self.selection.members.len() > 1 {
                    let size: u64 = self.selection.top_level(tree).iter()
                        .map(|&idx| tree.size(idx, self.size_metric)).sum();
                    ui.separator();
                    ui.label(format!("{} selected · {}", self.selection.members.len(), fmt_size(size)));
                } else if let Some(h) = self.hovered.or(self.selection.primary) {
                    ui.separator();
                    ui.label(fmt_size(tree.entry_sizes(h).get(self.size_metric)));
                    ui.add(egui::Label::new(tree.path(h).display().to_string()).truncate());
                }
            });
        });
    }

    fn hierarchy(&mut self, ui: &mut egui::Ui) {
        let Some(tree) = &self.tree else { return };
        let rescan_busy = self.rescan.is_some() || self.file_job.is_some();
        let rescanning = self.rescan.as_ref().map(|r| r.idx);

        // Flatten the expanded part of the tree into rows.
        let mut rows: Vec<(usize, usize)> = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        while let Some((idx, depth)) = stack.pop() {
            rows.push((idx, depth));
            if self.expanded.contains(&idx) {
                let first = stack.len();
                stack.extend(tree.children(idx).map(|c| (c, depth + 1)));
                stack[first..].reverse();
            }
        }

        let row_h = ui.spacing().interact_size.y;
        let mut area = ScrollArea::both().auto_shrink(false);
        if std::mem::take(&mut self.scroll_to_selection)
            && let Some(pos) = rows.iter().position(|&(i, _)| Some(i) == self.selection.primary) {
                let step = row_h + ui.spacing().item_spacing.y;
                let target = pos as f32 * step - ui.available_height() / 2.0;
                area = area.vertical_scroll_offset(target.max(0.0));
            }

        let mut clicked = None;
        let mut toggled = None;
        let mut zoom_to = None;
        let mut secondary = None;
        let mut action = None;
        let mut row_hovered = None;
        area.show_rows(ui, row_h, rows.len(), |ui, range| {
            for &(idx, depth) in &rows[range] {
                let n = &tree.nodes[idx];
                let row = ui.horizontal(|ui| {
                    ui.add_space(depth as f32 * 14.0);
                    if n.is_dir() && tree.has_children(idx) {
                        let icon = if self.expanded.contains(&idx) { "⏷" } else { "⏵" };
                        if ui.add(egui::Button::new(icon).frame(false).min_size(Vec2::new(16.0, 0.0))).clicked() {
                            toggled = Some(idx);
                        }
                    } else {
                        ui.add_space(16.0 + ui.spacing().item_spacing.x);
                    }
                    let color = match n.kind() {
                        NO_KIND => rgb(crate::kinds::FOLDER),
                        k => rgb(tree.kinds[k as usize].color),
                    };
                    let (r, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                    ui.painter().rect_filled(r, 2.0, color);
                    let resp = ui.selectable_label(self.selection.members.contains(&idx), tree.name(idx).to_string_lossy());
                    if rescanning == Some(idx) {
                        ui.spinner();
                    }
                    if n.read_error() {
                        ui.label("Read error").on_hover_text("Some or all of this folder could not be scanned");
                    }
                    if resp.clicked() {
                        clicked = Some(idx);
                    }
                    if resp.double_clicked() && n.is_dir() {
                        zoom_to = Some(idx);
                    }
                    if resp.secondary_clicked() {
                        secondary = Some(idx);
                    }
                    resp.context_menu(|ui| {
                        if let Some(a) = menu_actions(ui, rescan_busy, idx != 0) {
                            action = Some((a, idx));
                        }
                    });
                    let size = tree.size(idx, self.size_metric);
                    let parent_size = n.parent().map(|p| tree.size(p, self.size_metric)).unwrap_or(size).max(1);
                    let pct = size as f32 / parent_size as f32;
                    let entry_size = tree.entry_sizes(idx).get(self.size_metric);
                    let size_label = ui.label(RichText::new(fmt_size(entry_size)).weak());
                    if entry_size != size {
                        size_label.on_hover_text("The scan counts these hard-linked bytes under another path");
                    }
                    ui.add(egui::ProgressBar::new(pct).desired_width(50.0).desired_height(8.0));
                });
                if row.response.contains_pointer() {
                    row_hovered = Some(idx);
                }
            }
        });
        self.tree_hovered = row_hovered;
        if let Some(t) = toggled
            && !self.expanded.remove(&t) {
                self.expanded.insert(t);
            }
        if let Some(c) = clicked {
            let modifiers = ui.input(click_modifiers);
            self.select_row(c, rows.iter().map(|&(idx, _)| idx), modifiers);
        }
        if let Some(idx) = secondary {
            self.context_selection(idx);
        }
        if let Some((a, idx)) = action {
            self.context_selection(idx);
            self.apply(a, idx);
        }
        if let Some(z) = zoom_to {
            self.zoom = z;
            self.expanded.insert(z);
        }
    }

    fn kinds_panel(&mut self, ui: &mut egui::Ui) {
        let Some(tree) = &self.tree else { return };
        let selected_kind = self.selection.primary.map(|s| tree.kind(s));
        let inspector_h = if self.show_inspector { 230.0 } else { 0.0 };

        let export = ui.horizontal_wrapped(|ui| {
            ui.heading("File Kinds");
            ui.add_enabled(tree.files(0) > 0, egui::Button::new("Export CSV…")).clicked()
        }).inner;
        if export
            && let Some(path) = rfd::FileDialog::new()
                .add_filter("CSV", &["csv"])
                .set_file_name("file-kinds.csv")
                .save_file()
            && let Err(error) = crate::kinds::export_csv(&path, &tree.kinds, self.size_metric)
        {
            self.error = Some(format!("Could not export {}: {error}", path.display()));
        }
        let mut pick = None;
        ScrollArea::vertical()
            .max_height((ui.available_height() - inspector_h).max(100.0))
            .auto_shrink(false)
            .show(ui, |ui| {
                egui::Grid::new("kinds_grid").striped(true).num_columns(4).show(ui, |ui| {
                    ui.label("");
                    ui.strong("Kind");
                    ui.strong(self.size_metric.label());
                    ui.strong("Files");
                    ui.end_row();
                    for (k, kind) in crate::kinds::sorted(&tree.kinds, self.size_metric) {
                        let focused = self.kind_filter == Some(k as u32);
                        let (r, response) = ui.allocate_exact_size(Vec2::new(14.0, 14.0), Sense::click());
                        ui.painter().rect_filled(r, 2.0, rgb(kind.color));
                        if focused {
                            ui.painter().rect_stroke(r.expand(2.0), 3.0, Stroke::new(1.0, Color32::WHITE));
                        }
                        if response.on_hover_text(if focused { "Clear treemap highlight" } else { "Highlight this file kind in the treemap" }).clicked() {
                            pick = Some((k as u32, false));
                        }
                        let highlighted = selected_kind == Some(k as u32) || focused;
                        if ui.selectable_label(highlighted, &kind.name).clicked() {
                            pick = Some((k as u32, true));
                        }
                        ui.label(fmt_size(kind.sizes.get(self.size_metric)));
                        ui.label(kind.count.to_string());
                        ui.end_row();
                    }
                });
            });
        if let Some((k, open_browse)) = pick {
            self.kind_filter = if self.kind_filter == Some(k) { None } else { Some(k) };
            if open_browse {
                if self.browse_mode == BrowseMode::Folders {
                    self.browse_mode = BrowseMode::Files;
                }
                self.show_list = true;
            }
        }

        if self.show_inspector {
            ui.separator();
            self.inspector(ui);
        }
    }

    fn inspector(&mut self, ui: &mut egui::Ui) {
        let Some(tree) = &self.tree else { return };
        ui.heading("Inspector");
        let Some(sel) = self.selection.primary else {
            ui.label(RichText::new("Nothing selected").weak());
            return;
        };
        let n = &tree.nodes[sel];
        let sizes = tree.entry_sizes(sel);
        let total = tree.size(0, self.size_metric).max(1);
        egui::Grid::new("inspector").num_columns(2).show(ui, |ui| {
            ui.label("Name");
            ui.add(egui::Label::new(RichText::new(tree.name(sel).to_string_lossy()).strong()).truncate());
            ui.end_row();
            ui.label("Where");
            let where_ = n.parent().map(|p| tree.path(p).display().to_string()).unwrap_or_default();
            ui.add(egui::Label::new(where_).truncate());
            ui.end_row();
            ui.label("Kind");
            ui.label(tree.kind_name(sel));
            ui.end_row();
            for &metric in SizeMetric::ALL {
                let size = sizes.get(metric);
                let label = ui.label(metric.label());
                if metric == SizeMetric::Unique {
                    label.on_hover_text(UNIQUE_HINT);
                }
                ui.label(format!("{} ({} bytes)", fmt_size(size), size));
                ui.end_row();
            }
            ui.label("Share of Scan");
            let share = ui.label(format!("{:.2} %", tree.size(sel, self.size_metric) as f64 * 100.0 / total as f64));
            if tree.sizes(sel) != sizes {
                share.on_hover_text("The scan counts these hard-linked bytes under another path");
            }
            ui.end_row();
            if n.is_dir() {
                ui.label("Files");
                ui.label(tree.files(sel).to_string());
                ui.end_row();
            }
            ui.label("Modified");
            ui.label(fmt_age(n.mtime()));
            ui.end_row();
        });
        ui.horizontal(|ui| {
            if ui.button(REVEAL_LABEL).clicked() {
                self.reveal(sel);
            }
            if ui.button("Open").clicked() {
                self.open(sel);
            }
        });
    }

    fn treemap_view(&mut self, ui: &mut egui::Ui) {
        let Some(tree) = &self.tree else { return };
        let rescan_busy = self.rescan.is_some() || self.file_job.is_some();
        let rect = ui.available_rect_before_wrap();
        let ppp = ui.ctx().pixels_per_point();
        let size = [(rect.width() * ppp).max(1.0) as usize, (rect.height() * ppp).max(1.0) as usize];

        let mut stale = self
            .treemap
            .as_ref()
            .is_none_or(|c| c.size != size || c.root != self.zoom || c.generation != self.generation
                || c.focused_kind != self.kind_filter);
        if let Some(c) = &mut self.treemap
            && c.root == self.zoom && c.generation == self.generation && c.focused_kind == self.kind_filter
            && c.size != size
        {
            if c.wanted.0 != size {
                c.wanted = (size, Instant::now());
            }
            let waited = c.wanted.1.elapsed();
            if waited < RESIZE_SETTLE {
                stale = false;
                ui.ctx().request_repaint_after(RESIZE_SETTLE - waited);
            }
        }
        if stale {
            let (img, layout) = treemap::render(tree, self.zoom, size[0], size[1], self.size_metric, self.kind_filter);
            let image = ColorImage::from_rgba_unmultiplied(size, &img.rgba);
            match &mut self.treemap {
                Some(c) if c.size == size => {
                    c.texture.set(image, TextureOptions::NEAREST);
                    c.layout = layout;
                }
                _ => {
                    self.treemap = Some(TreemapCache {
                        texture: ui.ctx().load_texture("treemap", image, TextureOptions::NEAREST),
                        layout,
                        size,
                        root: self.zoom,
                        generation: self.generation,
                        focused_kind: self.kind_filter,
                        wanted: (size, Instant::now()),
                    })
                }
            }
            let c = self.treemap.as_mut().unwrap();
            c.size = size;
            c.root = self.zoom;
            c.generation = self.generation;
            c.focused_kind = self.kind_filter;
        }
        let cache = self.treemap.as_ref().unwrap();
        let size = cache.size;

        let resp = ui.allocate_rect(rect, Sense::click());
        let painter = ui.painter_at(rect);
        painter.image(
            cache.texture.id(),
            rect,
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            Color32::WHITE,
        );

        let pixel_scale = Vec2::new(rect.width() / size[0] as f32, rect.height() / size[1] as f32);
        let to_screen = |r: treemap::Rect| {
            egui::Rect::from_min_max(
                rect.min + Vec2::new(r[0], r[1]) * pixel_scale,
                rect.min + Vec2::new(r[2], r[3]) * pixel_scale,
            )
        };

        // Outline the selection (or its closest visible ancestor).
        if let Some(mut s) = self.selection.primary {
            loop {
                if let Some(r) = cache.layout.rect(s) {
                    painter.rect_stroke(to_screen(r).shrink(1.0), 0.0, Stroke::new(2.0_f32, Color32::WHITE));
                    painter.rect_stroke(to_screen(r), 0.0, Stroke::new(1.0_f32, Color32::BLACK));
                    break;
                }
                match tree.nodes[s].parent() {
                    Some(p) => s = p,
                    None => break,
                }
            }
        }

        self.hovered = resp.hover_pos().and_then(|p| {
            let offset = p - rect.min;
            let v = Vec2::new(offset.x / pixel_scale.x, offset.y / pixel_scale.y);
            cache.layout.hit(v.x, v.y)
        });
        // Outline the item under the pointer, here or in the folder tree.
        // Hovering a tile also dims everything outside its folder, so the
        // tiles that belong together read as one group. Items too small to
        // draw stand in with their closest visible ancestor.
        let visible = |mut idx: usize| loop {
            if cache.layout.contains(idx) {
                break Some(idx);
            }
            idx = tree.nodes[idx].parent()?;
        };
        if let Some(item) = self.hovered.or(self.tree_hovered).and_then(visible).filter(|&i| i != self.zoom) {
            if self.hovered.is_some()
                && let Some(f) = tree.nodes[item].parent().filter(|&p| p != self.zoom)
                && let Some(r) = cache.layout.rect(f)
            {
                let r = to_screen(r);
                let shade = Color32::from_black_alpha(110);
                for outside in [
                    egui::Rect::from_min_max(rect.min, egui::pos2(rect.max.x, r.min.y)),
                    egui::Rect::from_min_max(egui::pos2(rect.min.x, r.max.y), rect.max),
                    egui::Rect::from_min_max(egui::pos2(rect.min.x, r.min.y), egui::pos2(r.min.x, r.max.y)),
                    egui::Rect::from_min_max(egui::pos2(r.max.x, r.min.y), egui::pos2(rect.max.x, r.max.y)),
                ] {
                    painter.rect_filled(outside, 0.0, shade);
                }
                painter.rect_stroke(r, 0.0, Stroke::new(1.0, Color32::WHITE));
            }
            if self.selection.primary != Some(item) {
                let r = to_screen(cache.layout.rect(item).expect("visible item has a rectangle"));
                if r.width().min(r.height()) >= 4.0 {
                    painter.rect_stroke(r, 0.0, Stroke::new(2.0, Color32::BLACK));
                    painter.rect_stroke(r, 0.0, Stroke::new(1.0, Color32::WHITE));
                }
            }
        }
        if let Some(h) = self.hovered {
            let name = tree.name(h).to_string_lossy();
            let kind = format!("{} — {}", fmt_size(tree.size(h, self.size_metric)), tree.kind_name(h));
            let folder = tree.nodes[h].parent().filter(|&p| p != self.zoom).map(|f| {
                format!("in {} — {}", tree.name(f).to_string_lossy(), fmt_size(tree.size(f, self.size_metric)))
            });
            resp.clone().on_hover_ui_at_pointer(|ui| {
                // Near the right edge the tooltip would otherwise squeeze into the
                // space left of the screen edge; ask for the text's own width so
                // it moves left instead.
                let font = egui::TextStyle::Body.resolve(ui.style());
                let width = [&*name, &kind, folder.as_deref().unwrap_or("")]
                    .iter()
                    .map(|s| ui.fonts(|f| f.layout_no_wrap(s.to_string(), font.clone(), Color32::WHITE).size().x))
                    .fold(0.0, f32::max);
                ui.set_min_width(width.min(ui.spacing().tooltip_width).min(ui.ctx().screen_rect().width() - 40.0));
                ui.strong(&*name);
                ui.label(&kind);
                if let Some(folder) = &folder {
                    ui.weak(folder);
                }
            });
        }

        let hovered = self.hovered;
        if let Some(h) = hovered {
            if resp.secondary_clicked() {
                self.context_selection(h);
            } else if resp.clicked() {
                let modifiers = ui.input(click_modifiers);
                self.select_row(h, [h], modifiers);
            }
        }
        if resp.double_clicked() && hovered.is_some() {
            self.zoom_in();
        }
        let mut action = None;
        resp.context_menu(|ui| {
            if let Some(idx) = self.selection.primary {
                action = menu_actions(ui, rescan_busy, idx != 0);
            }
        });
        if let (Some(a), Some(sel)) = (action, self.selection.primary) {
            self.apply(a, sel);
        }
    }

    fn selection_list(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::bottom("selection_list")
            .resizable(true)
            .default_height(250.0)
            .show(ctx, |ui| {
                let Some(tree) = &self.tree else { return };
                ui.horizontal_wrapped(|ui| {
                    egui::ComboBox::from_id_salt("browse_mode")
                        .selected_text(self.browse_mode.label())
                        .show_ui(ui, |ui| {
                            for mode in [BrowseMode::Files, BrowseMode::Folders, BrowseMode::KindsByFolder] {
                                ui.selectable_value(&mut self.browse_mode, mode, mode.label());
                            }
                        });
                    if self.browse_mode != BrowseMode::Folders {
                        let label = self.kind_filter.map_or("All kinds", |k| &tree.kinds[k as usize].name);
                        egui::ComboBox::from_id_salt("kind_filter").selected_text(label).show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.kind_filter, None, "All kinds");
                            for (k, kind) in tree.kinds.iter().enumerate().filter(|(_, kind)| kind.count > 0) {
                                ui.selectable_value(&mut self.kind_filter, Some(k as u32), &kind.name);
                            }
                        });
                    }
                    ui.add(egui::TextEdit::singleline(&mut self.search).hint_text("Search").desired_width(240.0));
                    ui.small_button("?").on_hover_text(
                        "Use AND, OR, NOT, parentheses, quoted text, and wildcards such as *.log.\n\
                         Fields include path:, kind:, re:, size:>100MiB, allocated:>1GiB, and modified:>=2026-01-01.",
                    );
                    if cfg!(unix) {
                        ui.toggle_value(&mut self.browse_details, "Metadata");
                    }
                });

                ui.horizontal(|ui| {
                    self.browse_sort_column(ui, SortBy::Name, "Name", 190.0);
                    self.browse_sort_column(ui, SortBy::Size, self.size_metric.label(), 112.0);
                    self.browse_sort_column(ui, SortBy::Files, "Files", 60.0);
                    self.browse_sort_column(ui, SortBy::Modified, "Modified", 112.0);
                    if self.browse_details {
                        self.browse_sort_column(ui, SortBy::Owner, "Owner ID", 75.0);
                        self.browse_sort_column(ui, SortBy::Permissions, "Mode", 65.0);
                        self.browse_sort_column(ui, SortBy::HardLinks, "Links", 55.0);
                        self.browse_sort_column(ui, SortBy::Storage, "Storage", 90.0);
                    }
                    ui.label("Location");
                });

                let Some(tree) = &self.tree else { return };
                let key = BrowseKey {
                    mode: self.browse_mode,
                    kind: self.kind_filter,
                    query: self.search.clone(),
                    generation: self.generation,
                    sort: self.browse_sort,
                    reverse: self.browse_reverse,
                };
                if self.list.as_ref().is_none_or(|cached| cached.key != key) {
                    let rows = search::browse(tree, key.mode, key.kind, &key.query, self.size_metric, key.sort, key.reverse);
                    self.list = Some(ListCache { key, rows });
                }
                let Some(list) = &self.list else { return };
                let rows = match &list.rows {
                    Ok(rows) => rows,
                    Err(error) => {
                        ui.colored_label(ui.visuals().error_fg_color, error);
                        return;
                    }
                };
                if rows.is_empty() {
                    ui.label("No matches");
                    return;
                }
                let result_label = if self.browse_mode == BrowseMode::Files { "file" } else { "folder" };
                let plural = if rows.len() == 1 { "" } else { "s" };
                ui.label(format!("{} {result_label}{plural}", rows.len()));

                let mut clicked = None;
                let mut secondary = None;
                let mut action = None;
                let busy = self.rescan.is_some() || self.file_job.is_some();
                let row_h = ui.spacing().interact_size.y;
                ScrollArea::vertical().auto_shrink(false).show_rows(ui, row_h, rows.len(), |ui, range| {
                    for row in range.map(|i| rows.get(tree, i)) {
                        let idx = row.idx;
                        let node = &tree.nodes[idx];
                        ui.horizontal(|ui| {
                            let name = tree.name(idx).to_string_lossy();
                            let response = ui.add_sized([190.0, row_h], egui::SelectableLabel::new(self.selection.members.contains(&idx), &*name))
                                .on_hover_text(&*name);
                            if response.clicked() {
                                clicked = Some(idx);
                            }
                            if response.secondary_clicked() {
                                secondary = Some(idx);
                            }
                            response.context_menu(|ui| {
                                if let Some(choice) = menu_actions(ui, busy, idx != 0) {
                                    action = Some((choice, idx));
                                }
                            });
                            ui.add_sized([112.0, row_h], egui::Label::new(fmt_size(row.sizes.get(self.size_metric))));
                            ui.add_sized([60.0, row_h], egui::Label::new(row.files.to_string()));
                            ui.add_sized([112.0, row_h], egui::Label::new(fmt_age(node.mtime())));
                            if self.browse_details {
                                metadata_cells(ui, row_h, tree.details(idx));
                            }
                            let parent = tree.path(node.parent().unwrap_or(0));
                            ui.add(egui::Label::new(parent.to_string_lossy()).truncate())
                                .on_hover_text(parent.to_string_lossy());
                        });
                    }
                });
                if let Some(idx) = clicked {
                    let modifiers = ui.input(click_modifiers);
                    let order = if modifiers.shift { rows.indices().collect() } else { Vec::new() };
                    self.select_row(idx, order, modifiers);
                }
                if let Some(idx) = secondary {
                    self.context_selection(idx);
                }
                if let Some((choice, idx)) = action {
                    self.context_selection(idx);
                    self.apply(choice, idx);
                }
            });
    }

    fn browse_sort_column(&mut self, ui: &mut egui::Ui, sort: SortBy, label: &str, width: f32) {
        let active = self.browse_sort == sort;
        let descending = matches!(sort, SortBy::Size | SortBy::Files | SortBy::Modified | SortBy::HardLinks) != self.browse_reverse;
        let response = ui.add_sized([width, ui.spacing().interact_size.y], egui::Button::new(label).selected(active));
        if active {
            response.clone().on_hover_text(if descending { "Descending" } else { "Ascending" });
            let rect = response.rect;
            let center = egui::pos2(rect.right() - 8.0, rect.center().y);
            let tip = if descending { 2.0 } else { -2.0 };
            let points = vec![center + Vec2::new(-3.0, -tip), center + Vec2::new(3.0, -tip), center + Vec2::new(0.0, tip)];
            ui.painter().add(egui::Shape::convex_polygon(points, ui.visuals().text_color(), Stroke::NONE));
        }
        if response.clicked() {
            self.browse_reverse = active && !self.browse_reverse;
            self.browse_sort = sort;
        }
    }

    fn dialogs(&mut self, ctx: &egui::Context) {
        if let Some(request) = &self.file_request {
            let label = request.action.label();
            let mut decision = None;
            egui::Window::new(label)
                .collapsible(false)
                .resizable(false)
                .max_width(550.0)
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    let total = request.items.len();
                    match &request.action {
                        FileAction::Trash => { ui.label(format!("Move {total} selected items to the Trash?")); }
                        FileAction::Move(folder) => {
                            ui.label(format!("Move {total} selected items to {}?", folder.display()));
                        }
                    }
                    for item in request.items.iter().take(5) {
                        ui.label(item.path.to_string_lossy());
                    }
                    if total > 5 {
                        ui.label(format!("… and {} more", total - 5));
                    }
                    ui.horizontal(|ui| {
                        if ui.button("Cancel").clicked() {
                            decision = Some(false);
                        }
                        if ui.button(label).clicked() {
                            decision = Some(true);
                        }
                    });
                });
            match decision {
                Some(true) => {
                    if let Some(request) = self.file_request.take() {
                        self.file_notice = None;
                        self.file_job = Some(FileJob::start(request));
                    }
                }
                Some(false) => self.file_request = None,
                None => {}
            }
        }
        self.error_dialog(ctx);
    }

    fn error_dialog(&mut self, ctx: &egui::Context) {
        if let Some(err) = self.error.clone() {
            egui::Window::new("Error").collapsible(false).show(ctx, |ui| {
                ui.label(err);
                if ui.button("OK").clicked() {
                    self.error = None;
                }
            });
        }
    }
}

#[derive(Clone, Copy)]
enum MenuAction {
    Reveal,
    Open,
    ZoomIn,
    Trash,
    Move,
    Rescan,
}

/// Context menu shared by the hierarchy and the treemap.
fn menu_actions(ui: &mut egui::Ui, rescan_busy: bool, can_move: bool) -> Option<MenuAction> {
    let mut action = None;
    for (label, a, enabled) in [
        (REVEAL_LABEL, MenuAction::Reveal, true),
        ("Open", MenuAction::Open, true),
        ("Zoom In", MenuAction::ZoomIn, true),
        ("Rescan This Folder", MenuAction::Rescan, !rescan_busy),
        ("Move to Folder…", MenuAction::Move, !rescan_busy && can_move),
        ("Move to Trash…", MenuAction::Trash, !rescan_busy && can_move),
    ] {
        if ui.add_enabled(enabled, egui::Button::new(label)).clicked() {
            action = Some(a);
            ui.close_menu();
        }
    }
    action
}

fn metadata_cells(ui: &mut egui::Ui, height: f32, details: Option<platform::EntryDetails>) {
    if let Some(details) = details {
        ui.add_sized([75.0, height], egui::Label::new(details.owner.to_string()))
            .on_hover_text(format!("Group ID {}", details.group));
        ui.add_sized([65.0, height], egui::Label::new(format!("{:04o}", details.mode)));
        ui.add_sized([55.0, height], egui::Label::new(details.links.to_string()));
        ui.add_sized([90.0, height], egui::Label::new(details.storage.label()));
    } else {
        for width in [75.0, 65.0, 55.0, 90.0] {
            ui.add_sized([width, height], egui::Label::new("—"));
        }
    }
}

fn click_modifiers(input: &egui::InputState) -> egui::Modifiers {
    input.events.iter().rev().find_map(|event| match event {
        egui::Event::PointerButton { button: egui::PointerButton::Primary, pressed: false, modifiers, .. } => Some(*modifiers),
        _ => None,
    }).unwrap_or(input.modifiers)
}

fn show_read_errors(ui: &mut egui::Ui, count: u64) -> std::io::Result<()> {
    if count > 0 {
        ui.label(format!("Folders with read errors: {count}"))
            .on_hover_text("Totals may be incomplete");
        #[cfg(target_os = "macos")]
        if ui.button("Full Disk Access…")
            .on_hover_text("Open Privacy & Security settings for protected folders")
            .clicked()
        {
            platform::open_full_disk_access()?;
        }
    }
    Ok(())
}

fn fmt_age(mtime: i64) -> String {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    let secs = (now - mtime).max(0);
    match secs {
        s if s < 3600 => format!("{} minutes ago", s / 60),
        s if s < 86400 => format!("{} hours ago", s / 3600),
        s if s < 86400 * 365 => format!("{} days ago", s / 86400),
        s => format!("{:.1} years ago", s as f64 / (86400.0 * 365.25)),
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if let Some(job) = &self.file_job && ctx.input(|input| input.viewport().close_requested()) {
            self.close_after_file_job = true;
            job.stop();
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
        }
        match self.screen {
            Screen::Start => self.start_screen(ctx),
            Screen::Scanning { .. } => self.scanning_screen(ctx),
            Screen::Main => self.main_screen(ctx),
        }
        if self.close_after_file_job && self.file_job.is_none() {
            self.close_after_file_job = false;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn long_status_paths_keep_the_same_panel_height() {
        let root = std::env::temp_dir().join(format!("dinv-status-test-{}", std::process::id()));
        let deep = (0..5).fold(root.clone(), |parent, _| parent.join("long-folder-name".repeat(9)));
        fs::create_dir_all(&deep).unwrap();
        let file = deep.join("selected-file.txt");
        fs::write(&file, b"status fixture").unwrap();
        let mut tree = scan::scan(&root, &Progress::default()).unwrap();
        let selected = tree.find_path(&file).unwrap();
        tree.unreadable_dirs = 1;
        let mut app = App::new(None);
        app.set_tree(tree);

        let ctx = egui::Context::default();
        let status_top = |app: &mut App| {
            let mut bottom = 0.0;
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, Vec2::new(800.0, 500.0))),
                ..egui::RawInput::default()
            };
            let _ = ctx.run(input, |ctx| {
                app.status_bar(ctx);
                bottom = ctx.available_rect().bottom();
            });
            bottom
        };

        let initial = status_top(&mut app);
        app.hovered = Some(selected);
        let hovering_long_path = status_top(&mut app);
        app.hovered = None;
        let (_tx, rx) = mpsc::channel();
        app.rescan = Some(Rescan { idx: 0, path: deep.clone(), progress: Arc::default(), rx });
        let rescanning_long_path = status_top(&mut app);
        app.rescan = None;
        app.set_tree(scan::scan(&deep, &Progress::default()).unwrap());
        let scanning_long_root = status_top(&mut app);

        fs::remove_dir_all(root).unwrap();
        assert_eq!(initial, hovering_long_path);
        assert_eq!(initial, rescanning_long_path);
        assert_eq!(initial, scanning_long_root);
    }

    #[test]
    fn uses_click_modifiers_even_if_released_in_the_same_frame() {
        let context = egui::Context::default();
        let input = egui::RawInput {
            modifiers: egui::Modifiers::NONE,
            events: vec![egui::Event::PointerButton {
                pos: egui::Pos2::ZERO, button: egui::PointerButton::Primary, pressed: false,
                modifiers: egui::Modifiers { command: true, ..egui::Modifiers::NONE },
            }],
            ..egui::RawInput::default()
        };
        let _ = context.run(input, |ctx| assert!(ctx.input(click_modifiers).command));
    }

    #[test]
    fn rescans_restore_paths_and_kind_after_indices_change() {
        let root = std::env::temp_dir().join(format!("dinv-view-test-{}", std::process::id()));
        let folder = root.join("folder");
        let selected = folder.join("selected.txt");
        fs::create_dir_all(&folder).unwrap();
        fs::write(&selected, b"selection").unwrap();

        let scan = |path: &Path| scan::scan(path, &Progress::default()).unwrap();
        let mut app = App::new(None);
        app.set_tree(scan(&root));
        let tree = app.tree.as_ref().unwrap();
        let original_selected = tree.find_path(&selected).unwrap();
        app.zoom = tree.find_path(&folder).unwrap();
        app.kind_filter = Some(tree.kind(original_selected));
        app.select(original_selected);

        fs::write(root.join("large.bin"), vec![1; 16_384]).unwrap();
        app.set_tree(scan(&root));
        let tree = app.tree.as_ref().unwrap();
        let updated_selected = app.selection.primary.unwrap();
        assert_ne!(original_selected, updated_selected);
        assert_eq!(tree.path(updated_selected), selected);
        assert_eq!(tree.path(app.zoom), folder);
        assert!(app.expanded.contains(&app.zoom));
        assert_eq!(tree.kinds[app.kind_filter.unwrap() as usize].name, ".txt");

        fs::remove_file(&selected).unwrap();
        let (tx, rx) = mpsc::channel();
        tx.send(Some(scan(&folder))).unwrap();
        app.rescan = Some(Rescan { idx: app.zoom, path: folder.clone(), progress: Arc::default(), rx });
        app.poll_rescan(&egui::Context::default());
        let tree = app.tree.as_ref().unwrap();
        assert_eq!(tree.path(app.selection.primary.unwrap()), folder);
        assert!(app.kind_filter.is_none());
        fs::remove_dir_all(root).unwrap();
    }
}
