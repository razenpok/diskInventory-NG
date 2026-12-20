//! Disk Inventory NG — a Rust re-imagining of Disk Inventory X.

// No console window for release builds on Windows.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod duplicates;
mod export;
mod file_actions;
mod icon;
mod kinds;
mod platform;
mod scan;
mod search;
mod treemap;
mod volumes;

fn main() -> eframe::Result<()> {
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    // Headless helpers, used by the build scripts and for benchmarking.
    match args.first().and_then(|a| a.to_str()) {
        Some("--scan-only") => {
            let path = std::path::PathBuf::from(args.get(1).expect("--scan-only <path>"));
            let start = std::time::Instant::now();
            let tree = scan::scan(&path, &scan::Progress::default()).expect("scan cancelled");
            let sizes = tree.sizes(0);
            println!("{} bytes ({} unique), {} files, {} nodes in {:.2?}", sizes.allocated, sizes.unique, tree.files(0), tree.nodes.len(), start.elapsed());
            if tree.unreadable_dirs > 0 {
                eprintln!("Folders with read errors: {}. Totals may be incomplete.", tree.unreadable_dirs);
            }
            return Ok(());
        }
        Some("--render") => {
            let usage = "--render <path> <out.png> [width] [height]";
            let path = std::path::PathBuf::from(args.get(1).expect(usage));
            let out = std::path::PathBuf::from(args.get(2).expect(usage));
            let dimension = |i: usize, default| args.get(i).and_then(|s| s.to_str()?.parse().ok()).unwrap_or(default);
            let (width, height) = (dimension(3, 1600), dimension(4, 1000));
            let mut tree = scan::scan(&path, &scan::Progress::default()).expect("scan cancelled");
            tree.sort_by_size(scan::SizeMetric::Allocated);
            let (image, _) = treemap::render(&tree, 0, width, height, scan::SizeMetric::Allocated, None);
            let file = std::io::BufWriter::new(std::fs::File::create(&out).expect("could not create output"));
            let mut encoder = png::Encoder::new(file, width as u32, height as u32);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.write_header().and_then(|mut w| w.write_image_data(&image.rgba)).expect("could not write PNG");
            println!("{} files rendered to {}", tree.files(0), out.display());
            return Ok(());
        }
        Some("--write-icon") => {
            let path = std::path::PathBuf::from(args.get(1).expect("--write-icon <path.png|path.ico> [size]"));
            if path.extension().is_some_and(|e| e == "ico") {
                icon::write_ico(&path).expect("could not write icon");
                return Ok(());
            }
            let size = args.get(2).and_then(|s| s.to_str()?.parse().ok()).unwrap_or(1024);
            icon::write_png(&path, size).expect("could not write icon");
            return Ok(());
        }
        _ => {}
    }

    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Disk Inventory NG")
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([800.0, 500.0])
            .with_icon(eframe::egui::IconData { rgba: icon::render(256), width: 256, height: 256 }),
        ..Default::default()
    };
    // A path given on the command line is scanned right away.
    let initial = args.first().map(std::path::PathBuf::from);
    eframe::run_native(
        "Disk Inventory NG",
        options,
        Box::new(move |_cc| Ok(Box::new(app::App::new(initial)))),
    )
}
