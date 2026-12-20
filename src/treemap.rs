//! Treemap layout in aligned rows, as in KDirStat and WinDirStat, with
//! cushion shading (van Wijk & van de Wetering, "Cushion Treemaps").

use std::collections::HashMap;

use crate::kinds;
use crate::scan::{SizeMetric, Tree, NO_KIND};

/// `[x0, y0, x1, y1]` in image pixels.
pub type Rect = [f32; 4];

/// Initial cushion height and per-level scale factor.
const HEIGHT: f32 = 0.38;
const SCALE: f32 = 0.91;
/// Ambient light, and the gain that brings the palette's 0.6 brightness up
/// to full strength on a flat, lit surface.
const AMBIENT: f32 = 0.13;
const GAIN: f32 = 0.88 / kinds::PALETTE_BRIGHTNESS;
const BACKGROUND: [u8; 4] = [24, 29, 37, 255];

type PixelBounds = [usize; 4];

/// Whole-pixel rectangle, `[x0, y0, x1, y1]`. Treemap images are far
/// smaller than 65,536 pixels a side.
type Packed = [u16; 4];

/// Where each drawn node landed. A large scan can draw hundreds of
/// thousands of tiles, so rectangles are kept as whole pixels and node ids
/// as `u32`.
pub struct Layout {
    rects: HashMap<u32, Packed>,
    /// Painted leaf rectangles, for hit-testing.
    leaves: Vec<(Packed, u32)>,
}

fn unpack(r: Packed) -> Rect {
    r.map(f32::from)
}

impl Layout {
    pub fn rect(&self, idx: usize) -> Option<Rect> {
        self.rects.get(&(idx as u32)).copied().map(unpack)
    }

    pub fn contains(&self, idx: usize) -> bool {
        self.rects.contains_key(&(idx as u32))
    }

    pub fn leaves(&self) -> impl Iterator<Item = (Rect, usize)> + '_ {
        self.leaves.iter().map(|&(r, idx)| (unpack(r), idx as usize))
    }

    pub fn hit(&self, x: f32, y: f32) -> Option<usize> {
        self.leaves().find(|(r, _)| x >= r[0] && x < r[2] && y >= r[1] && y < r[3]).map(|(_, i)| i)
    }
}

pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

/// Renders a tree whose children are sorted by `metric`. With `focused_kind`,
/// every other kind is drawn in dark grey so that kind's clusters stand out.
pub fn render(
    tree: &Tree, root: usize, width: usize, height: usize, metric: SizeMetric, focused_kind: Option<u32>,
) -> (Image, Layout) {
    assert!(width <= usize::from(u16::MAX) && height <= usize::from(u16::MAX), "treemap too large");
    let mut r = Renderer {
        tree,
        metric,
        focused_kind,
        img: Image { width, height, rgba: BACKGROUND.repeat(width * height) },
        layout: Layout { rects: HashMap::new(), leaves: Vec::new() },
        light: {
            let (x, y, z) = (-1.0f32, -1.0f32, 10.0f32);
            let len = (x * x + y * y + z * z).sqrt();
            [x / len, y / len, z / len]
        },
    };
    r.node(root, [0.0, 0.0, width as f32, height as f32], [0.0; 4], HEIGHT);
    (r.img, r.layout)
}

struct Renderer<'a> {
    tree: &'a Tree,
    metric: SizeMetric,
    focused_kind: Option<u32>,
    img: Image,
    layout: Layout,
    light: [f32; 3],
}

impl Renderer<'_> {
    fn node(&mut self, idx: usize, rect: Rect, surface: [f32; 4], h: f32) {
        // Snap to whole pixels. Siblings share their float edges, so they
        // still tile the parent without gaps.
        let limit = [self.img.width, self.img.height, self.img.width, self.img.height];
        let pixels: PixelBounds = std::array::from_fn(|i| (rect[i].round() as usize).min(limit[i]));
        if pixels[0] >= pixels[2] || pixels[1] >= pixels[3] {
            return;
        }
        let pixel_rect = pixels.map(|edge| edge as f32);
        let packed = pixels.map(|edge| edge as u16);
        self.layout.rects.insert(idx as u32, packed);

        // Every level, files included, adds its own ridge, so a folder reads
        // as one cushion and each file as a bump on it.
        let [mut a, mut b, mut c, mut d] = surface;
        add_ridge(pixel_rect[0], pixel_rect[2], h, &mut a, &mut c);
        add_ridge(pixel_rect[1], pixel_rect[3], h, &mut b, &mut d);
        let s = [a, b, c, d];

        let n = &self.tree.nodes[idx];
        let children: Vec<(usize, u64)> = self
            .tree
            .children(idx)
            .map(|c| (c, self.tree.size(c, self.metric)))
            .filter(|&(_, size)| size > 0)
            .collect();

        if children.is_empty() {
            let mut color = match n.kind() {
                NO_KIND => kinds::FOLDER,
                k => self.tree.kinds[k as usize].color,
            };
            if self.focused_kind.is_some_and(|kind| kind != n.kind()) {
                let luminance = (3 * u16::from(color[0]) + 6 * u16::from(color[1]) + u16::from(color[2])) / 10;
                let value = 35 + (luminance / 5) as u8;
                color = [value, value + 3, value + 8];
            }
            self.paint(pixels, &s, color);
            self.layout.leaves.push((packed, idx as u32));
            return;
        }

        for (child, r) in aligned_rows(&children, rect) {
            self.node(child, r, s, h * SCALE);
        }
    }

    fn paint(&mut self, [x0, y0, x1, y1]: PixelBounds, s: &[f32; 4], color: [u8; 3]) {
        let w = self.img.width;
        let [lx, ly, lz] = self.light;
        for y in y0..y1 {
            let ny = -(2.0 * s[1] * (y as f32 + 0.5) + s[3]);
            let row = &mut self.img.rgba[(y * w + x0) * 4..(y * w + x1) * 4];
            for (i, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let x = (x0 + i) as f32 + 0.5;
                let nx = -(2.0 * s[0] * x + s[2]);
                let cosa = (nx * lx + ny * ly + lz) / (nx * nx + ny * ny + 1.0).sqrt();
                let intensity = GAIN * (AMBIENT + (1.0 - AMBIENT) * cosa.max(0.0));
                for c in 0..3 {
                    px[c] = (f32::from(color[c]) * intensity).min(255.0) as u8;
                }
                px[3] = 255;
            }
        }
    }
}

/// The narrowest a tile may get, relative to its row's thickness, before
/// it starts the next row.
const MIN_PROPORTION: f64 = 0.4;

/// Lays out children in rows that all run the same way, so each folder's
/// files line up into bands. Rows run along the longer side of `rect` and
/// stack across the shorter one. Each row takes items, largest first, until the next would be
/// narrower than `MIN_PROPORTION` of the row's thickness. `items` must be
/// sorted by size, largest first, and contain no zero sizes.
pub fn aligned_rows(items: &[(usize, u64)], rect: Rect) -> Vec<(usize, Rect)> {
    let mut out = Vec::with_capacity(items.len());
    let [x0, y0, x1, y1] = rect.map(f64::from);
    let horizontal = x1 - x0 >= y1 - y0;
    let (length, depth) = if horizontal { (x1 - x0, y1 - y0) } else { (y1 - y0, x1 - x0) };
    let total: f64 = items.iter().map(|&(_, s)| s as f64).sum();
    if length <= 0.0 || depth <= 0.0 || total <= 0.0 {
        return out;
    }

    let mut offset = 0.0;
    let mut i = 0;
    while i < items.len() {
        // Grow the row while its newest (smallest) tile stays wide enough.
        let mut sum = items[i].1 as f64;
        let mut end = i + 1;
        while end < items.len() {
            let candidate = sum + items[end].1 as f64;
            let thickness = depth * candidate / total;
            let tile = length * items[end].1 as f64 / candidate;
            if tile < MIN_PROPORTION * thickness {
                break;
            }
            sum = candidate;
            end += 1;
        }

        let thickness = if end == items.len() { depth - offset } else { depth * sum / total };
        let mut pos = 0.0;
        for &(idx, size) in &items[i..end] {
            let len = length * size as f64 / sum;
            let (a, b) = (offset, offset + thickness);
            let r = if horizontal {
                [x0 + pos, y0 + a, x0 + pos + len, y0 + b]
            } else {
                [x0 + a, y0 + pos, x0 + b, y0 + pos + len]
            };
            out.push((idx, r.map(|v| v as f32)));
            pos += len;
        }
        offset += thickness;
        i = end;
    }
    out
}

fn add_ridge(x1: f32, x2: f32, h: f32, s1: &mut f32, s2: &mut f32) {
    let w = x2 - x1;
    if w > 0.0 {
        *s2 += 4.0 * h * (x2 + x1) / w;
        *s1 -= 4.0 * h / w;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan::{KindStat, Sizes};

    #[test]
    fn cushions_separate_same_kind_files_and_focus_preserves_hit_targets() {
        let sizes = Sizes { allocated: 1, logical: 1, unique: 1 };
        let stat = |rank| KindStat { name: String::new(), color: kinds::color_for_rank(rank), count: 1, sizes };
        let mut tree = Tree::synthetic(vec![stat(0), stat(1)]);
        for (name, kind) in [("a", 0), ("b", 0), ("c", 1)] {
            tree.push_child(0, name, sizes, kind);
        }
        let (image, layout) = render(&tree, 0, 90, 30, SizeMetric::Allocated, None);
        let (focused, focused_layout) = render(&tree, 0, 90, 30, SizeMetric::Allocated, Some(0));
        let pixel = |image: &Image, x: usize, y: usize| {
            let index = (y * image.width + x) * 4;
            <[u8; 4]>::try_from(&image.rgba[index..index + 4]).unwrap()
        };

        // Each file is its own cushion: the edge between two same-kind files
        // is darker than either file's middle.
        let brightness = |p: [u8; 4]| p[..3].iter().map(|&c| u32::from(c)).sum::<u32>();
        assert!(brightness(pixel(&image, 29, 15)) < brightness(pixel(&image, 15, 15)));
        assert!(brightness(pixel(&image, 29, 15)) < brightness(pixel(&image, 45, 15)));
        assert_eq!(pixel(&image, 45, 15), pixel(&focused, 45, 15));
        let red = pixel(&image, 75, 15);
        let dimmed = pixel(&focused, 75, 15);
        assert!(red[0] > red[2] + 80);
        assert!(dimmed[2].abs_diff(dimmed[0]) < 12);
        assert_eq!(layout.hit(29.9, 15.0), Some(1));
        assert_eq!(layout.hit(30.0, 15.0), Some(2));
        assert!(layout.leaves().eq(focused_layout.leaves()));
    }

    #[test]
    fn aligned_rows_preserve_area_and_run_along_the_long_side() {
        let items = [(0, 600), (1, 300), (2, 60), (3, 30), (4, 10)];
        let out = aligned_rows(&items, [0.0, 0.0, 100.0, 50.0]);
        assert_eq!(out.len(), items.len());
        for ((_, size), (_, r)) in items.iter().zip(&out) {
            let area = (r[2] - r[0]) * (r[3] - r[1]);
            assert!((area - *size as f32 * 5.0).abs() < 0.5, "{area}");
            assert!(r[0] >= 0.0 && r[1] >= 0.0 && r[2] <= 100.01 && r[3] <= 50.01);
        }
        // Every row spans the full width.
        let mut rows: Vec<_> = out.iter().map(|(_, r)| (r[1], r[3])).collect();
        rows.dedup();
        for (top, bottom) in rows {
            let width: f32 = out.iter().filter(|(_, r)| r[1] == top && r[3] == bottom).map(|(_, r)| r[2] - r[0]).sum();
            assert!((width - 100.0).abs() < 0.01);
        }
    }
}
