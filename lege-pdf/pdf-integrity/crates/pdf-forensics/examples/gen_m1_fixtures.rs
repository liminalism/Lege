//! Writes `fixtures/pdfverse-export.pdf`, the one M1 fixture committed as a file; `tests/m1_fixtures.rs`
//! pins its bytes to the builder, so regenerating must be a no-op unless the builder changed on purpose.
//! `cargo run -p pdf-forensics --example gen_m1_fixtures`

use std::path::PathBuf;

const PDFVERSE_PAGES: u32 = 3;

fn main() -> std::io::Result<()> {
    let dir: PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", "..", "fixtures"]
        .iter()
        .collect();
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("pdfverse-export.pdf");
    let bytes = exprim::test_support::builder::raster_scan(PDFVERSE_PAGES, false);
    std::fs::write(&path, bytes)?;
    println!("wrote {}", path.display());
    Ok(())
}
