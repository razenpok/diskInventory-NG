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

use crate::platform::{self, CMD, REVEAL_LABEL};
use crate::scan::{self, Progress, SizeMetric, Tree, NO_KIND};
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
}

struct ListCache {
    key: BrowseKey,
    rows: Result<Vec<search::Row>, String>,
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
    selected: Option<usize>,
    hovered: Option<usize>,
    expanded: HashSet<usize>,
    scroll_to_selection: bool,
    treemap: Option<TreemapCache>,
    kind_filter: Option<u32>,
    browse_mode: BrowseMode,
    browse_sort: SortBy,
    browse_reverse: bool,
    search: String,
    list: Option<ListCache>,
    show_list: bool,
    show_inspector: bool,
    show_duplicates: bool,
    duplicates: crate::duplicates::Finder,
    confirm_trash: Option<usize>,
    error: Option<String>,
    volumes: Vec<Volume>,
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
            selected: None,
            hovered: None,
            expanded: HashSet::new(),
            scroll_to_selection: false,
            treemap: None,
            kind_filter: None,
            browse_mode: BrowseMode::default(),
            browse_sort: SortBy::default(),
            browse_reverse: false,
            search: String::new(),
            list: None,
            show_list: false,
            show_inspector: true,
            show_duplicates: false,
            duplicates: crate::duplicates::Finder::default(),
            confirm_trash: None,
            error: None,
            volumes: volumes::list(),
            volumes_refreshed: Instant::now(),
            rescan: None,
        };
        if let Some(p) = initial {
            app.start_scan(p);
        }
        app
    }

    fn start_scan(&mut self, path: PathBuf) {
        self.duplicates = crate::duplicates::Finder::default();
        self.confirm_trash = None;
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
        if self.rescan.is_some() {
            return;
        }
        let idx = if tree.nodes[idx].is_dir { idx } else { tree.nodes[idx].parent.unwrap_or(0) };
        if idx == 0 {
            // The scan root itself: that is a full rescan.
            return self.start_scan(tree.path(0));
        }
        self.confirm_trash = None;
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
        self.generation += 1;
        self.treemap = None;
        self.list = None;
        self.screen = Screen::Main;
    }

    fn view_state(&self) -> Option<ViewState> {
        let tree = self.tree.as_ref()?;
        Some(ViewState {
            zoom: tree.path(self.zoom),
            selected: self.selected.map(|idx| tree.path(idx)),
            expanded: self.expanded.iter().map(|&idx| tree.path(idx)).collect(),
            kind_filter: self.kind_filter.map(|idx| tree.kinds[idx as usize].name.clone()),
        })
    }

    fn restore_view(&mut self, view: Option<ViewState>) {
        self.zoom = 0;
        self.selected = None;
        self.expanded = HashSet::from([0]);
        self.kind_filter = None;
        self.scroll_to_selection = false;

        let (Some(view), Some(tree)) = (view, &self.tree) else { return };
        self.zoom = surviving_path(tree, &view.zoom).unwrap_or(0);
        self.selected = view.selected.as_deref().and_then(|path| surviving_path(tree, path));
        self.expanded = view.expanded.iter().filter_map(|path| tree.find_path(path)).collect();
        self.kind_filter = view.kind_filter.and_then(|name| {
            tree.kinds.iter().position(|kind| kind.name == name && kind.count > 0).map(|idx| idx as u32)
        });
    }

    fn select(&mut self, idx: usize) {
        let Some(tree) = &self.tree else { return };
        self.selected = Some(idx);
        let mut p = tree.nodes[idx].parent;
        while let Some(i) = p {
            self.expanded.insert(i);
            p = tree.nodes[i].parent;
        }
        if !tree.is_ancestor(self.zoom, idx) {
            self.zoom = 0;
        }
        self.scroll_to_selection = true;
    }

    fn zoom_in(&mut self) {
        let (Some(tree), Some(sel)) = (&self.tree, self.selected) else { return };
        // Zoom to the child of the current zoom root on the way to the selection.
        let mut target = sel;
        while let Some(p) = tree.nodes[target].parent {
            if p == self.zoom {
                break;
            }
            target = p;
        }
        if !tree.nodes[target].is_dir {
            target = tree.nodes[target].parent.unwrap_or(0);
        }
        self.zoom = target;
    }

    fn zoom_out(&mut self) {
        if let Some(tree) = &self.tree
            && let Some(p) = tree.nodes[self.zoom].parent {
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

    fn trash(&mut self, idx: usize) {
        let Some(tree) = &mut self.tree else { return };
        if self.rescan.is_some() {
            return;
        }
        if let Err(e) = trash::delete(tree.path(idx)) {
            self.error = Some(format!("Could not move to Trash: {e}"));
            return;
        }
        let parent = tree.nodes[idx].parent.unwrap_or(0);
        if tree.is_ancestor(idx, self.zoom) {
            self.zoom = parent;
        }
        tree.remove(idx, self.size_metric);
        self.expanded.retain(|&child| !tree.is_ancestor(idx, child));
        self.hovered = None;
        self.selected = Some(parent);
        self.generation += 1;
    }

    fn apply(&mut self, action: MenuAction, idx: usize) {
        match action {
            MenuAction::Reveal => self.reveal(idx),
            MenuAction::Open => self.open(idx),
            MenuAction::ZoomIn => self.zoom_in(),
            MenuAction::Trash => self.confirm_trash = Some(idx),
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
                                    if ui.button("Open Volume").clicked() {
                                        chosen = Some(v.path.clone());
                                    }
                                });
                            });
                        });
                    }
                    ui.add_space(12.0);
                    if ui.button("📂 Open Folder…").clicked() {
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
        self.duplicates.update(self.generation);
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
        let (zin, zout, up, reveal) = ctx.input(|i| {
            (
                i.modifiers.command && i.key_pressed(Key::ArrowDown),
                i.modifiers.command && i.key_pressed(Key::ArrowUp),
                !i.modifiers.command && i.key_pressed(Key::ArrowUp) && i.modifiers.alt,
                i.modifiers.command && i.key_pressed(Key::R),
            )
        });
        if zin {
            self.zoom_in();
        }
        if zout {
            self.zoom_out();
        }
        if up
            && let (Some(t), Some(s)) = (&self.tree, self.selected)
                && let Some(p) = t.nodes[s].parent {
                    self.select(p);
                }
        if reveal
            && let Some(s) = self.selected {
                self.reveal(s);
            }
    }

    fn toolbar(&mut self, ctx: &egui::Context) {
        let previous_metric = self.size_metric;
        egui::TopBottomPanel::top("toolbar").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                let has_sel = self.selected.is_some();
                if ui.button("⏏ Volumes").clicked() {
                    self.screen = Screen::Start;
                }
                if ui.button("⟳ Rescan").clicked()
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
                    self.reveal(self.selected.unwrap());
                }
                if ui.add_enabled(has_sel && self.rescan.is_none(), egui::Button::new("🗑 Move to Trash")).clicked() {
                    self.confirm_trash = self.selected;
                }
                ui.separator();
                egui::ComboBox::from_id_salt("size_metric")
                    .selected_text(self.size_metric.label())
                    .show_ui(ui, |ui| {
                        for metric in [SizeMetric::Allocated, SizeMetric::Logical] {
                            ui.selectable_value(&mut self.size_metric, metric, metric.label());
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
                let root = &tree.nodes[0];
                ui.label(format!("{} — {} in {} files", tree.path(0).display(), fmt_size(root.sizes.get(self.size_metric)), root.files));
                if let Err(error) = show_read_errors(ui, tree.unreadable_dirs) {
                    self.error = Some(error.to_string());
                }
                if let Some(r) = &self.rescan {
                    ui.separator();
                    ui.spinner();
                    ui.label(format!(
                        "Rescanning {} — {} files",
                        r.path.display(),
                        r.progress.files.load(Ordering::Relaxed)
                    ));
                }
                if let Some(h) = self.hovered.or(self.selected) {
                    ui.separator();
                    ui.add(
                        egui::Label::new(format!("{}  ({})", tree.path(h).display(), fmt_size(tree.nodes[h].sizes.get(self.size_metric))))
                            .truncate(),
                    );
                }
            });
        });
    }

    fn hierarchy(&mut self, ui: &mut egui::Ui) {
        let Some(tree) = &self.tree else { return };
        let rescan_busy = self.rescan.is_some();
        let rescanning = self.rescan.as_ref().map(|r| r.idx);

        // Flatten the expanded part of the tree into rows.
        let mut rows: Vec<(usize, usize)> = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        while let Some((idx, depth)) = stack.pop() {
            rows.push((idx, depth));
            if self.expanded.contains(&idx) {
                for &c in tree.nodes[idx].children.iter().rev() {
                    stack.push((c, depth + 1));
                }
            }
        }

        let row_h = ui.spacing().interact_size.y;
        let mut area = ScrollArea::both().auto_shrink(false);
        if std::mem::take(&mut self.scroll_to_selection)
            && let Some(pos) = rows.iter().position(|&(i, _)| Some(i) == self.selected) {
                let step = row_h + ui.spacing().item_spacing.y;
                let target = pos as f32 * step - ui.available_height() / 2.0;
                area = area.vertical_scroll_offset(target.max(0.0));
            }

        let mut clicked = None;
        let mut toggled = None;
        let mut zoom_to = None;
        let mut action = None;
        area.show_rows(ui, row_h, rows.len(), |ui, range| {
            for &(idx, depth) in &rows[range] {
                let n = &tree.nodes[idx];
                ui.horizontal(|ui| {
                    ui.add_space(depth as f32 * 14.0);
                    if n.is_dir && !n.children.is_empty() {
                        let icon = if self.expanded.contains(&idx) { "⏷" } else { "⏵" };
                        if ui.add(egui::Button::new(icon).frame(false).min_size(Vec2::new(16.0, 0.0))).clicked() {
                            toggled = Some(idx);
                        }
                    } else {
                        ui.add_space(16.0 + ui.spacing().item_spacing.x);
                    }
                    let color = match n.kind {
                        NO_KIND => Color32::from_rgb(110, 150, 220),
                        k => rgb(tree.kinds[k as usize].color),
                    };
                    let (r, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                    ui.painter().rect_filled(r, 2.0, color);
                    let resp = ui.selectable_label(self.selected == Some(idx), n.name.to_string_lossy());
                    if rescanning == Some(idx) {
                        ui.spinner();
                    }
                    if n.read_error {
                        ui.label("Read error").on_hover_text("Some or all of this folder could not be scanned");
                    }
                    if resp.clicked() {
                        clicked = Some(idx);
                    }
                    if resp.double_clicked() && n.is_dir {
                        zoom_to = Some(idx);
                    }
                    if resp.secondary_clicked() {
                        clicked = Some(idx);
                    }
                    resp.context_menu(|ui| {
                        if let Some(a) = menu_actions(ui, rescan_busy) {
                            action = Some((a, idx));
                        }
                    });
                    let size = n.sizes.get(self.size_metric);
                    let parent_size = n.parent.map(|p| tree.nodes[p].sizes.get(self.size_metric)).unwrap_or(size).max(1);
                    let pct = size as f32 / parent_size as f32;
                    ui.label(RichText::new(fmt_size(size)).weak());
                    ui.add(egui::ProgressBar::new(pct).desired_width(50.0).desired_height(8.0));
                });
            }
        });
        if let Some((a, idx)) = action {
            self.select(idx);
            self.apply(a, idx);
        }

        if let Some(t) = toggled
            && !self.expanded.remove(&t) {
                self.expanded.insert(t);
            }
        if let Some(c) = clicked {
            self.selected = Some(c);
            if self.tree.as_ref().is_some_and(|t| !t.is_ancestor(self.zoom, c)) {
                self.zoom = 0;
            }
        }
        if let Some(z) = zoom_to {
            self.zoom = z;
            self.expanded.insert(z);
        }
    }

    fn kinds_panel(&mut self, ui: &mut egui::Ui) {
        let Some(tree) = &self.tree else { return };
        let selected_kind = self.selected.map(|s| tree.nodes[s].kind);
        let inspector_h = if self.show_inspector { 230.0 } else { 0.0 };

        let export = ui.horizontal_wrapped(|ui| {
            ui.heading("File Kinds");
            ui.add_enabled(tree.nodes[0].files > 0, egui::Button::new("Export CSV…")).clicked()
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
                        let (r, _) = ui.allocate_exact_size(Vec2::new(14.0, 14.0), Sense::hover());
                        ui.painter().rect_filled(r, 2.0, rgb(kind.color));
                        let highlighted = selected_kind == Some(k as u32) || self.kind_filter == Some(k as u32);
                        if ui.selectable_label(highlighted, &kind.name).clicked() {
                            pick = Some(k as u32);
                        }
                        ui.label(fmt_size(kind.sizes.get(self.size_metric)));
                        ui.label(kind.count.to_string());
                        ui.end_row();
                    }
                });
            });
        if let Some(k) = pick {
            self.kind_filter = if self.kind_filter == Some(k) { None } else { Some(k) };
            if self.browse_mode == BrowseMode::Folders {
                self.browse_mode = BrowseMode::Files;
            }
            self.show_list = true;
        }

        if self.show_inspector {
            ui.separator();
            self.inspector(ui);
        }
    }

    fn inspector(&mut self, ui: &mut egui::Ui) {
        let Some(tree) = &self.tree else { return };
        ui.heading("Inspector");
        let Some(sel) = self.selected else {
            ui.label(RichText::new("Nothing selected").weak());
            return;
        };
        let n = &tree.nodes[sel];
        let total = tree.nodes[0].sizes.get(self.size_metric).max(1);
        egui::Grid::new("inspector").num_columns(2).show(ui, |ui| {
            ui.label("Name");
            ui.add(egui::Label::new(RichText::new(n.name.to_string_lossy()).strong()).truncate());
            ui.end_row();
            ui.label("Where");
            let where_ = n.parent.map(|p| tree.path(p).display().to_string()).unwrap_or_default();
            ui.add(egui::Label::new(where_).truncate());
            ui.end_row();
            ui.label("Kind");
            ui.label(tree.kind_name(sel));
            ui.end_row();
            for metric in [SizeMetric::Allocated, SizeMetric::Logical] {
                let size = n.sizes.get(metric);
                ui.label(metric.label());
                ui.label(format!("{} ({} bytes)", fmt_size(size), size));
                ui.end_row();
            }
            ui.label("Share");
            ui.label(format!("{:.2} % of total", n.sizes.get(self.size_metric) as f64 * 100.0 / total as f64));
            ui.end_row();
            if n.is_dir {
                ui.label("Files");
                ui.label(n.files.to_string());
                ui.end_row();
            }
            ui.label("Modified");
            ui.label(fmt_age(n.mtime));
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
        let rescan_busy = self.rescan.is_some();
        let rect = ui.available_rect_before_wrap();
        let ppp = ui.ctx().pixels_per_point();
        let size = [(rect.width() * ppp).max(1.0) as usize, (rect.height() * ppp).max(1.0) as usize];

        let stale = self
            .treemap
            .as_ref()
            .is_none_or(|c| c.size != size || c.root != self.zoom || c.generation != self.generation);
        if stale {
            let (img, layout) = treemap::render(tree, self.zoom, size[0], size[1], self.size_metric);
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
                    })
                }
            }
            let c = self.treemap.as_mut().unwrap();
            c.size = size;
            c.root = self.zoom;
            c.generation = self.generation;
        }
        let cache = self.treemap.as_ref().unwrap();

        let resp = ui.allocate_rect(rect, Sense::click());
        let painter = ui.painter_at(rect);
        painter.image(
            cache.texture.id(),
            rect,
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            Color32::WHITE,
        );

        let to_screen = |r: treemap::Rect| {
            egui::Rect::from_min_max(
                rect.min + Vec2::new(r[0], r[1]) / ppp,
                rect.min + Vec2::new(r[2], r[3]) / ppp,
            )
        };

        // Outline the selection (or its closest visible ancestor).
        if let Some(mut s) = self.selected {
            loop {
                if let Some(&r) = cache.layout.rects.get(&s) {
                    painter.rect_stroke(to_screen(r).shrink(1.0), 0.0, Stroke::new(2.0_f32, Color32::WHITE));
                    painter.rect_stroke(to_screen(r), 0.0, Stroke::new(1.0_f32, Color32::BLACK));
                    break;
                }
                match tree.nodes[s].parent {
                    Some(p) => s = p,
                    None => break,
                }
            }
        }

        self.hovered = resp.hover_pos().and_then(|p| {
            let v = (p - rect.min) * ppp;
            cache.layout.hit(v.x, v.y)
        });
        if let Some(h) = self.hovered {
            resp.clone().on_hover_ui_at_pointer(|ui| {
                ui.strong(tree.nodes[h].name.to_string_lossy());
                ui.label(format!("{} — {}", fmt_size(tree.nodes[h].sizes.get(self.size_metric)), tree.kind_name(h)));
            });
        }

        let hovered = self.hovered;
        if (resp.clicked() || resp.secondary_clicked())
            && let Some(h) = hovered {
                self.select(h);
            }
        if resp.double_clicked() && hovered.is_some() {
            self.zoom_in();
        }
        let mut action = None;
        resp.context_menu(|ui| action = menu_actions(ui, rescan_busy));
        if let (Some(a), Some(sel)) = (action, self.selected) {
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
                });

                ui.horizontal(|ui| {
                    self.browse_sort_column(ui, SortBy::Name, "Name", 190.0);
                    self.browse_sort_column(ui, SortBy::Size, self.size_metric.label(), 112.0);
                    self.browse_sort_column(ui, SortBy::Files, "Files", 60.0);
                    self.browse_sort_column(ui, SortBy::Modified, "Modified", 112.0);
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
                let result_label = if self.browse_mode == BrowseMode::Files { "files" } else { "folders" };
                ui.label(format!("{} {result_label}", rows.len()));

                let mut clicked = None;
                let row_h = ui.spacing().interact_size.y;
                ScrollArea::vertical().auto_shrink(false).show_rows(ui, row_h, rows.len(), |ui, range| {
                    for row in &rows[range] {
                        let idx = row.idx;
                        let node = &tree.nodes[idx];
                        ui.horizontal(|ui| {
                            let name = node.name.to_string_lossy();
                            if ui.add_sized([190.0, row_h], egui::SelectableLabel::new(self.selected == Some(idx), &*name))
                                .on_hover_text(&*name).clicked()
                            {
                                clicked = Some(idx);
                            }
                            ui.add_sized([112.0, row_h], egui::Label::new(fmt_size(row.sizes.get(self.size_metric))));
                            ui.add_sized([60.0, row_h], egui::Label::new(row.files.to_string()));
                            ui.add_sized([112.0, row_h], egui::Label::new(fmt_age(node.mtime)));
                            let parent = tree.path(node.parent.unwrap_or(0));
                            ui.add(egui::Label::new(parent.to_string_lossy()).truncate())
                                .on_hover_text(parent.to_string_lossy());
                        });
                    }
                });
                if let Some(idx) = clicked {
                    self.select(idx);
                }
            });
    }

    fn browse_sort_column(&mut self, ui: &mut egui::Ui, sort: SortBy, label: &str, width: f32) {
        let active = self.browse_sort == sort;
        let descending = (sort != SortBy::Name) != self.browse_reverse;
        let title = if active { format!("{label} {}", if descending { "↓" } else { "↑" }) } else { label.into() };
        if ui.add_sized([width, ui.spacing().interact_size.y], egui::Button::new(title).selected(active)).clicked() {
            self.browse_reverse = active && !self.browse_reverse;
            self.browse_sort = sort;
        }
    }

    fn dialogs(&mut self, ctx: &egui::Context) {
        if let Some(idx) = self.confirm_trash {
            let name = self.tree.as_ref().map(|t| t.path(idx).display().to_string()).unwrap_or_default();
            let mut decision = None;
            egui::Window::new("Move to Trash?")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.label(format!("Move \"{name}\" to the Trash?"));
                    ui.horizontal(|ui| {
                        if ui.button("Cancel").clicked() {
                            decision = Some(false);
                        }
                        if ui.button("Move to Trash").clicked() {
                            decision = Some(true);
                        }
                    });
                });
            match decision {
                Some(true) => {
                    self.confirm_trash = None;
                    self.trash(idx);
                }
                Some(false) => self.confirm_trash = None,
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
    Rescan,
}

/// Context menu shared by the hierarchy and the treemap.
fn menu_actions(ui: &mut egui::Ui, rescan_busy: bool) -> Option<MenuAction> {
    let mut action = None;
    for (label, a, enabled) in [
        (REVEAL_LABEL, MenuAction::Reveal, true),
        ("Open", MenuAction::Open, true),
        ("Zoom In", MenuAction::ZoomIn, true),
        ("Rescan This Folder", MenuAction::Rescan, !rescan_busy),
        ("Move to Trash…", MenuAction::Trash, !rescan_busy),
    ] {
        if ui.add_enabled(enabled, egui::Button::new(label)).clicked() {
            action = Some(a);
            ui.close_menu();
        }
    }
    action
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
        match self.screen {
            Screen::Start => self.start_screen(ctx),
            Screen::Scanning { .. } => self.scanning_screen(ctx),
            Screen::Main => self.main_screen(ctx),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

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
        app.kind_filter = Some(tree.nodes[original_selected].kind);
        app.select(original_selected);

        fs::write(root.join("large.bin"), vec![1; 16_384]).unwrap();
        app.set_tree(scan(&root));
        let tree = app.tree.as_ref().unwrap();
        let updated_selected = app.selected.unwrap();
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
        assert_eq!(tree.path(app.selected.unwrap()), folder);
        assert!(app.kind_filter.is_none());
        fs::remove_dir_all(root).unwrap();
    }
}
