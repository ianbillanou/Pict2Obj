//! Step cache: the result of each long step (splat, shape, triangles + photo alignment) is kept
//! in a folder next to the zip, with the settings that produced it. The next run starts again
//! from the first step whose settings changed; the window shows what a change will redo.

use crate::pipeline::Settings;
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};

/// Bump when a step's method changes, so that old results are not reused.
const METHOD: u32 = 3;
const STATE: &str = "etapes.json";

pub const POSES: &str = "poses";
pub const SPLAT: &str = "splat";
/// Steps in order: a step redone makes the later ones stale.
const ORDER: [&str; 4] = [POSES, SPLAT, SHAPE, TRIANGLES];
pub const SHAPE: &str = "forme";
pub const TRIANGLES: &str = "triangles";

/// What each step depends on, as text keys (equal key = same result).
#[derive(Clone, Debug, PartialEq)]
pub struct Keys {
    pub poses: String,
    pub splat: Option<String>,
    pub shape: String,
    pub triangles: String,
}

/// Steps the next run will redo with the given settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plan {
    pub poses: bool,
    pub splat: bool,
    pub shape: bool,
    pub triangles: bool,
    pub texture: bool,
    /// Seconds the redone steps took last time (when known).
    pub seconds: Option<f32>,
    /// A previous run of this zip exists.
    pub known: bool,
}

/// Folder of the cache: "<nom du zip>_calculs_PC" next to the zip.
pub fn folder(zip: &Path) -> PathBuf {
    let parent = zip.parent().unwrap_or(Path::new("."));
    let stem = zip.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "scan".into());
    parent.join(format!("{stem}_calculs_PC"))
}

/// Identity of the zip's content: a re-exported zip (new cut-out, more photos) is a new scan.
pub fn zip_id(zip: &Path) -> String {
    let meta = fs::metadata(zip).ok();
    let len = meta.as_ref().map_or(0, |m| m.len());
    let modified = meta
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    format!("{len}-{modified}")
}

pub fn keys(settings: &Settings) -> Keys {
    let splat = settings.needs_training().then(|| {
        let (steps, res) = settings.training();
        format!("m{METHOD} it{steps} px{res} g{}", settings.max_splats)
    });
    let silhouettes = settings.make_glb && settings.fast_shape;
    // The silhouette shape does not use the splat (even when one is made for itself).
    let shape = match (&splat, silhouettes) {
        (Some(s), false) => format!("{s} | précise grille{}", settings.grid),
        _ => match settings.hollow_params() {
            Some(h) => format!("m{METHOD} silhouettes creux{}x{} grille{}", h.map, h.neighbours, settings.grid),
            None => format!("m{METHOD} silhouettes grille{}", settings.grid),
        },
    };
    let triangles = format!("{shape} | tri{}", settings.triangles);
    // The refined poses depend on the scan only; every later step uses them (the method number
    // in every key changes with them).
    Keys { poses: format!("m{METHOD} poses"), splat, shape, triangles }
}

pub struct Cache {
    dir: PathBuf,
    state: Value,
}

impl Cache {
    /// The cache of this zip (emptied when the zip changed, or when `reset`).
    pub fn open(zip: &Path, reset: bool) -> Cache {
        let dir = folder(zip);
        let id = zip_id(zip);
        let state = read_state(&dir).filter(|s| !reset && s["zip"].as_str() == Some(id.as_str()));
        let state = state.unwrap_or_else(|| json!({ "zip": id, "steps": {} }));
        Cache { dir, state }
    }

    /// The step's file when it was made with `key`.
    pub fn get(&self, step: &str, key: &str) -> Option<PathBuf> {
        let s = &self.state["steps"][step];
        if s["key"].as_str() != Some(key) {
            return None;
        }
        let path = self.dir.join(s["file"].as_str()?);
        path.is_file().then_some(path)
    }

    /// Extra values saved with a step.
    pub fn extra(&self, step: &str, name: &str) -> Option<&Value> {
        self.state["steps"][step].get("extra").and_then(|e| e.get(name))
    }

    /// Saves a step's result (the data, or a copy of `source`). Later steps are forgotten.
    pub fn put(&mut self, step: &str, key: &str, file: &str, data: Data, seconds: f32, extra: Value) -> Result<()> {
        fs::create_dir_all(&self.dir).with_context(|| format!("Dossier {} impossible à créer", self.dir.display()))?;
        // Forget the old result first: a crash in the middle must not leave a wrong pairing.
        self.forget(step)?;
        let path = self.dir.join(file);
        let tmp = self.dir.join(format!("{file}.tmp"));
        match data {
            Data::Bytes(b) => fs::write(&tmp, b)?,
            Data::Copy(source) => {
                fs::copy(source, &tmp)?;
            }
        }
        fs::rename(&tmp, &path)?;
        if let Some(pos) = ORDER.iter().position(|s| *s == step)
            && let Some(steps) = self.state["steps"].as_object_mut()
        {
            for later in &ORDER[pos + 1..] {
                steps.remove(*later);
            }
        }
        self.state["steps"][step] = json!({ "key": key, "file": file, "seconds": seconds, "extra": extra });
        self.save()
    }

    /// Forgets a step and the ones after it.
    pub fn forget(&mut self, step: &str) -> Result<()> {
        let pos = ORDER.iter().position(|s| *s == step).unwrap_or(0);
        if let Some(steps) = self.state["steps"].as_object_mut() {
            for s in &ORDER[pos..] {
                steps.remove(*s);
            }
        }
        if self.dir.is_dir() { self.save() } else { Ok(()) }
    }

    /// Writes a file that goes with a step (saved before the step itself, see `side_file`).
    pub fn put_side_file(&mut self, step: &str, file: &str, data: &[u8]) -> Result<()> {
        fs::create_dir_all(&self.dir).with_context(|| format!("Dossier {} impossible à créer", self.dir.display()))?;
        self.forget(step)?;
        let tmp = self.dir.join(format!("{file}.tmp"));
        fs::write(&tmp, data)?;
        fs::rename(&tmp, self.dir.join(file))?;
        Ok(())
    }

    /// The file named in a step's extra values under `name`, if it exists.
    pub fn side_file(&self, step: &str, name: &str) -> Option<PathBuf> {
        let path = self.dir.join(self.extra(step, name)?.as_str()?);
        path.is_file().then_some(path)
    }

    /// Seconds a step took last time.
    pub fn seconds(&self, step: &str) -> Option<f32> {
        self.state["steps"][step]["seconds"].as_f64().map(|s| s as f32)
    }

    pub fn set_texture_seconds(&mut self, seconds: f32, size: usize) -> Result<()> {
        self.state["texture_seconds"] = json!(seconds);
        self.state["texture_size"] = json!(size);
        self.save()
    }

    fn save(&self) -> Result<()> {
        let tmp = self.dir.join(format!("{STATE}.tmp"));
        fs::write(&tmp, serde_json::to_vec_pretty(&self.state)?)?;
        fs::rename(&tmp, self.dir.join(STATE))?;
        Ok(())
    }

    /// What a run with these settings would redo, and how long that took last time.
    pub fn plan(&self, settings: &Settings, reset: bool) -> Plan {
        let k = keys(settings);
        let has = |step: &str, key: &str| !reset && self.get(step, key).is_some();
        let poses = !has(POSES, &k.poses);
        let splat = k.splat.as_ref().is_some_and(|key| poses || !has(SPLAT, key));
        let shape_uses_splat = settings.needs_training() && !(settings.make_glb && settings.fast_shape);
        let shape = poses || splat && shape_uses_splat || !has(SHAPE, &k.shape);
        let triangles = shape || !has(TRIANGLES, &k.triangles);
        let texture = settings.make_glb;
        let mut total = 0.0;
        let mut known_all = true;
        let mut add = |redo: bool, s: Option<f32>| {
            if redo {
                match s {
                    Some(s) => total += s,
                    None => known_all = false,
                }
            }
        };
        add(poses, self.seconds(POSES));
        add(splat, self.splat_estimate(settings));
        // Last times, scaled to the new sizes: the shape grows with the grid cubed, the
        // texture with its area.
        let scaled = |seconds: Option<f32>, old: Option<f64>, new: usize, power: i32| {
            let (s, old) = (seconds?, old? as f32);
            (old > 0.0).then(|| s * (new as f32 / old).powi(power))
        };
        add(shape, scaled(self.seconds(SHAPE), self.extra(SHAPE, "grid").and_then(Value::as_f64), settings.grid, 3));
        add(triangles, self.seconds(TRIANGLES));
        add(
            texture,
            scaled(
                self.state["texture_seconds"].as_f64().map(|s| s as f32),
                self.state["texture_size"].as_f64(),
                settings.texture,
                2,
            ),
        );
        let known = self.state["steps"].as_object().is_some_and(|m| !m.is_empty());
        Plan { poses, splat, shape, triangles, texture, seconds: (known_all && known).then_some(total), known }
    }

    /// Splat time from the last splat's pace (seconds per iteration, growing with the photo
    /// size squared).
    fn splat_estimate(&self, settings: &Settings) -> Option<f32> {
        let per_iter = self.extra(SPLAT, "seconds_per_iteration")?.as_f64()? as f32;
        let px = self.extra(SPLAT, "resolution")?.as_f64()? as f32;
        if !(per_iter > 0.0 && px > 0.0) {
            return None;
        }
        let (steps, res) = settings.training();
        Some(per_iter * steps as f32 * (res as f32 / px).powi(2))
    }
}

pub enum Data<'a> {
    Bytes(&'a [u8]),
    Copy(&'a Path),
}

fn read_state(dir: &Path) -> Option<Value> {
    let text = fs::read(dir.join(STATE)).ok()?;
    let v: Value = serde_json::from_slice(&text).ok()?;
    v["steps"].is_object().then_some(v)
}
