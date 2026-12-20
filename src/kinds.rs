//! Colors for file kinds. Like WinDirStat and Disk Inventory X, the largest
//! kinds get distinct colors and everything else is drawn in grey, so the
//! colored kinds stand out against a quiet background.

use std::io::{self, Write};
use std::path::Path;

use crate::scan::{KindStat, SizeMetric};

/// Hues for the largest kinds, in rank order. Only hues that stay clearly
/// apart once shaded: adding lime, violet or azure makes neighbours like
/// green and lime hard to tell apart in dense areas.
const HUES: [[u8; 3]; 7] = [
    [0, 0, 255],   // blue
    [255, 0, 0],   // red
    [0, 255, 0],   // green
    [255, 255, 0], // yellow
    [255, 0, 255], // magenta
    [0, 255, 255], // cyan
    [255, 128, 0], // orange
];

/// Every hue is brought to this average channel brightness, so pure blue
/// doesn't read as a hole and yellow doesn't glare.
pub const PALETTE_BRIGHTNESS: f32 = 0.6;
/// Kinds past the palette, and the treemap's long tail.
pub const OTHER: [u8; 3] = [153, 153, 153];
/// Empty folders.
pub const FOLDER: [u8; 3] = [110, 116, 128];

pub fn color_for_rank(rank: usize) -> [u8; 3] {
    HUES.get(rank).map_or(OTHER, |&hue| with_brightness(hue, PALETTE_BRIGHTNESS))
}

/// Scales `color` to an average channel value of `brightness`, handing any
/// channel's overflow past 255 to the other two.
fn with_brightness(color: [u8; 3], brightness: f32) -> [u8; 3] {
    let sum: f32 = color.iter().map(|&c| f32::from(c)).sum();
    let factor = 3.0 * 255.0 * brightness / sum;
    let mut channels = color.map(|c| f32::from(c) * factor);
    for _ in 0..2 {
        let overflow: f32 = channels.iter().map(|&c| (c - 255.0).max(0.0)).sum();
        let open = channels.iter().filter(|&&c| c < 255.0).count();
        if overflow <= 0.0 || open == 0 {
            break;
        }
        for c in &mut channels {
            *c = if *c >= 255.0 { 255.0 } else { *c + overflow / open as f32 };
        }
    }
    channels.map(|c| c.round().min(255.0) as u8)
}

pub fn sorted(stats: &[KindStat], metric: SizeMetric) -> Vec<(usize, &KindStat)> {
    let mut kinds: Vec<_> = stats.iter().enumerate().filter(|(_, kind)| kind.count > 0).collect();
    kinds.sort_by_key(|(_, kind)| std::cmp::Reverse(kind.sizes.get(metric)));
    kinds
}

pub fn export_csv(path: &Path, stats: &[KindStat], metric: SizeMetric) -> io::Result<()> {
    crate::export::write_atomic(path, |writer| write_csv(writer, stats, metric))
}

fn write_csv(mut writer: impl Write, stats: &[KindStat], metric: SizeMetric) -> io::Result<()> {
    let unique = SizeMetric::ALL.contains(&SizeMetric::Unique);
    writer.write_all(if unique { b"Kind,Files,Logical Bytes,Allocated Bytes,Unique Bytes\r\n" } else { b"Kind,Files,Logical Bytes,Allocated Bytes\r\n" })?;
    for (_, kind) in sorted(stats, metric) {
        write!(writer, "\"{}\",{},{},{}",
            kind.name.replace('"', "\"\""), kind.count, kind.sizes.logical, kind.sizes.allocated)?;
        if unique {
            write!(writer, ",{}", kind.sizes.unique)?;
        }
        writer.write_all(b"\r\n")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan::Sizes;

    #[test]
    fn palette_has_even_brightness_and_a_grey_tail() {
        for rank in 0..HUES.len() {
            let sum: u32 = color_for_rank(rank).iter().map(|&c| u32::from(c)).sum();
            assert!((sum as f32 - 3.0 * 255.0 * PALETTE_BRIGHTNESS).abs() <= 3.0, "rank {rank}: {sum}");
        }
        assert_eq!(color_for_rank(0), [102, 102, 255]);
        assert_eq!(color_for_rank(HUES.len()), OTHER);
    }

    #[test]
    fn csv_escapes_kind_and_omits_empty_totals() {
        let stats = [
            KindStat { name: ".a,\"b".into(), sizes: Sizes { logical: 10, allocated: 8, unique: 8 }, count: 1, color: [0; 3] },
            KindStat { name: ".gone".into(), sizes: Sizes::default(), count: 0, color: [0; 3] },
        ];
        let mut output = Vec::new();
        write_csv(&mut output, &stats, SizeMetric::Allocated).unwrap();
        let expected: &[u8] = if cfg!(target_os = "macos") {
            b"Kind,Files,Logical Bytes,Allocated Bytes,Unique Bytes\r\n\".a,\"\"b\",1,10,8,8\r\n"
        } else {
            b"Kind,Files,Logical Bytes,Allocated Bytes\r\n\".a,\"\"b\",1,10,8\r\n"
        };
        assert_eq!(output, expected);
    }
}
