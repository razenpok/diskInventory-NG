//! Colors for file kinds. Like Disk Inventory X / WinDirStat, the biggest
//! kinds get distinct colors and everything else is drawn in grey.

use std::io::{self, Write};
use std::path::Path;

use crate::scan::{KindStat, SizeMetric};

const PALETTE: &[[u8; 3]] = &[
    [0, 0, 255],
    [255, 0, 0],
    [0, 200, 0],
    [0, 220, 220],
    [255, 0, 255],
    [255, 220, 0],
    [100, 100, 255],
    [255, 120, 0],
    [130, 255, 130],
    [0, 130, 255],
    [180, 0, 255],
    [200, 140, 80],
    [255, 140, 200],
    [120, 200, 0],
    [0, 150, 130],
    [180, 180, 255],
    [150, 70, 70],
    [255, 255, 140],
];

pub const OTHER: [u8; 3] = [160, 160, 160];

pub fn color_for_rank(rank: usize) -> [u8; 3] {
    PALETTE.get(rank).copied().unwrap_or(OTHER)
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
    writer.write_all(b"Kind,Files,Logical Bytes,Allocated Bytes\r\n")?;
    for (_, kind) in sorted(stats, metric) {
        writeln!(writer, "\"{}\",{},{},{}\r",
            kind.name.replace('"', "\"\""), kind.count, kind.sizes.logical, kind.sizes.allocated)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan::Sizes;

    #[test]
    fn csv_escapes_kind_and_omits_empty_totals() {
        let stats = [
            KindStat { name: ".a,\"b".into(), sizes: Sizes { logical: 10, allocated: 8 }, count: 1, color: [0; 3] },
            KindStat { name: ".gone".into(), sizes: Sizes::default(), count: 0, color: [0; 3] },
        ];
        let mut output = Vec::new();
        write_csv(&mut output, &stats, SizeMetric::Allocated).unwrap();
        assert_eq!(output, b"Kind,Files,Logical Bytes,Allocated Bytes\r\n\".a,\"\"b\",1,10,8\r\n");
    }
}
