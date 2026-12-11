//! The printable marker sheets (same PDFs as the phone app): A4 and A3, to print at 100 %.

use anyhow::{Context, Result};
use std::fs;
use std::path::{Path, PathBuf};

const SHEETS: [(&str, &[u8]); 2] = [
    ("pict2obj_feuille_A4.pdf", include_bytes!("../assets/pict2obj_feuille_A4.pdf")),
    ("pict2obj_feuille_A3.pdf", include_bytes!("../assets/pict2obj_feuille_A3.pdf")),
];

/// Writes both sheets into `dir`; returns their paths.
pub fn save(dir: &Path) -> Result<Vec<PathBuf>> {
    fs::create_dir_all(dir).with_context(|| format!("Dossier impossible à créer : {}", dir.display()))?;
    SHEETS
        .iter()
        .map(|(name, bytes)| {
            let path = dir.join(name);
            fs::write(&path, bytes).with_context(|| format!("Écriture impossible : {}", path.display()))?;
            Ok(path)
        })
        .collect()
}
