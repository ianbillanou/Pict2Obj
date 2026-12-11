//! The window: drop a zip, pick the quality, follow the progress, open the results.

use crate::cache;
use crate::pipeline::{self, Outputs, Preset, Progress, Settings};
use eframe::egui;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub fn run(zip: Option<PathBuf>) -> anyhow::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([900.0, 760.0])
            .with_min_inner_size([560.0, 480.0])
            .with_title("Pict2Obj PC")
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native("Pict2Obj PC", options, Box::new(|cc| {
        cc.egui_ctx.set_visuals(egui::Visuals::light());
        cc.egui_ctx.set_zoom_factor(1.2);
        Ok(Box::new(App { zip, ..App::default() }))
    }))
    .map_err(|e| anyhow::anyhow!("Impossible d'ouvrir la fenêtre (carte graphique ?) : {e}"))
}

enum State {
    Idle,
    Running { started: Instant },
    Done(Outputs),
    Failed(String),
}

struct Shared {
    progress: Progress,
    result: Option<Result<Outputs, String>>,
}

struct App {
    zip: Option<PathBuf>,
    preset: Preset,
    settings: Settings,
    state: State,
    shared: Arc<Mutex<Shared>>,
    cancel: Arc<AtomicBool>,
    /// Ignore the results kept from the previous run of this zip.
    recompute_all: bool,
    /// What the next run will redo (zip, settings and choice it was computed for).
    plan: Option<(PathBuf, Settings, bool, cache::Plan)>,
    /// Outcome of the last « Feuilles à imprimer » click.
    sheets: Option<String>,
}

impl Default for App {
    fn default() -> Self {
        Self {
            zip: None,
            preset: Preset::Normal,
            settings: Preset::Normal.settings(),
            state: State::Idle,
            shared: Arc::new(Mutex::new(Shared {
                progress: Progress { fraction: 0.0, stage: String::new(), detail: String::new() },
                result: None,
            })),
            cancel: Arc::new(AtomicBool::new(false)),
            recompute_all: false,
            plan: None,
            sheets: None,
        }
    }
}

fn lock(shared: &Mutex<Shared>) -> std::sync::MutexGuard<'_, Shared> {
    shared.lock().unwrap_or_else(|e| e.into_inner())
}

impl App {
    fn running(&self) -> bool {
        matches!(self.state, State::Running { .. })
    }

    fn start(&mut self, ctx: &egui::Context) {
        let Some(zip) = self.zip.clone() else { return };
        self.cancel.store(false, Ordering::Relaxed);
        {
            let mut s = lock(&self.shared);
            s.result = None;
            s.progress = Progress { fraction: 0.0, stage: "Démarrage".into(), detail: String::new() };
        }
        let (shared, cancel, settings, ctx) = (self.shared.clone(), self.cancel.clone(), self.settings, ctx.clone());
        let recompute_all = self.recompute_all;
        self.plan = None;
        std::thread::Builder::new()
            .name("reconstruction".into())
            .stack_size(64 << 20)
            .spawn(move || {
                let report = |p: Progress| {
                    lock(&shared).progress = p;
                    ctx.request_repaint();
                };
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    pipeline::run(&zip, settings, recompute_all, &report, &cancel)
                }));
                let result = match result {
                    Ok(Ok(out)) => Ok(out),
                    Ok(Err(e)) => Err(format!("{e:#}")),
                    Err(panic) => Err(format!(
                        "Erreur interne (souvent la carte graphique : pilote à mettre à jour ou mémoire insuffisante) : {}",
                        panic
                            .downcast_ref::<String>()
                            .cloned()
                            .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                            .unwrap_or_else(|| "inconnue".into())
                    )),
                };
                lock(&shared).result = Some(result);
                ctx.request_repaint();
            })
            .ok();
        self.state = State::Running { started: Instant::now() };
    }
}

impl App {
    /// What the next run will redo, read from the zip's step cache (kept until something changes).
    fn plan(&mut self) -> Option<cache::Plan> {
        let zip = self.zip.clone()?;
        let fresh = matches!(&self.plan, Some((z, s, r, _)) if *z == zip && *s == self.settings && *r == self.recompute_all);
        if !fresh {
            let plan = cache::Cache::open(&zip, false).plan(&self.settings, self.recompute_all);
            self.plan = Some((zip, self.settings, self.recompute_all, plan));
        }
        self.plan.as_ref().map(|(_, _, _, p)| *p)
    }
}

/// One sentence on what a run will redo, and roughly how long it took last time.
fn plan_text(p: &cache::Plan, settings: &Settings) -> String {
    if !p.known {
        return "Premier calcul de ce scan : tout sera calculé. Les étapes seront gardées pour aller plus vite la prochaine fois.".into();
    }
    let mut redo = Vec::new();
    let mut kept = Vec::new();
    let mut step = |needed: bool, redone: bool, name: &'static str| {
        if needed {
            if redone { redo.push(name) } else { kept.push(name) }
        }
    };
    step(true, p.poses, "le recalage des poses");
    step(settings.needs_training(), p.splat, "le splat");
    step(true, p.shape, "la forme");
    step(true, p.triangles, if settings.make_glb { "les triangles et le recalage des photos" } else { "les triangles" });
    step(settings.make_glb, p.texture, "la texture");
    let mut text = if kept.is_empty() {
        format!("Avec ces réglages, tout sera recalculé : {}.", redo.join(", "))
    } else if redo.is_empty() {
        format!("Rien à recalculer : repris {}.", kept.join(", "))
    } else {
        format!("Avec ces réglages, à refaire : {}. Repris du calcul précédent : {}.", redo.join(", "), kept.join(", "))
    };
    if let Some(s) = p.seconds {
        text.push_str(&format!(" Durée estimée : environ {}.", pipeline::duration(s.max(5.0))));
    }
    text
}

fn open(path: &Path) {
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("explorer").arg(path).spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = std::process::Command::new("xdg-open").arg(path).spawn();
    }
}

fn choice<T: PartialEq + Copy>(ui: &mut egui::Ui, label: &str, help: &str, value: &mut T, options: &[(T, &str)]) -> bool {
    let mut changed = false;
    ui.label(label).on_hover_text(help);
    let current = options.iter().find(|(v, _)| v == value).map(|(_, l)| *l).unwrap_or("personnalisé");
    egui::ComboBox::from_id_salt(label).selected_text(current).show_ui(ui, |ui| {
        for (v, l) in options {
            changed |= ui.selectable_value(value, *v, *l).changed();
        }
    });
    ui.end_row();
    changed
}

impl eframe::App for App {
    fn ui(&mut self, root: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = &root.ctx().clone();
        // Dropped file.
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty()).collect());
        if let Some(p) = dropped.into_iter().next()
            && !self.running()
        {
            self.zip = Some(p);
            self.state = State::Idle;
            self.cancel.store(false, Ordering::Relaxed);
        }
        // Finished job.
        if self.running() {
            let result = lock(&self.shared).result.take();
            if let Some(r) = result {
                self.state = match r {
                    Ok(out) => State::Done(out),
                    Err(e) if e.contains(pipeline::CANCELLED) => State::Idle,
                    Err(e) => State::Failed(e),
                };
            }
        }

        let plan = if self.running() { None } else { self.plan() };
        egui::CentralPanel::default().show(root, |ui| {
          egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Pict2Obj PC — reconstruction 3D");
            ui.label("Reconstruit l'objet d'un scan du téléphone avec la carte graphique de l'ordinateur.");
            ui.add_space(8.0);

            // 1. Zip.
            ui.group(|ui| {
                ui.set_width(ui.available_width());
                ui.strong("1. Le scan");
                match &self.zip {
                    Some(z) => {
                        ui.label(z.display().to_string());
                    }
                    None => {
                        ui.label("Glisse ici le zip partagé par l'appli du téléphone, ou clique sur Choisir.");
                    }
                }
                ui.add_enabled_ui(!self.running(), |ui| {
                    if ui.button("Choisir un zip…").clicked()
                        && let Some(p) = rfd::FileDialog::new().add_filter("Scan Pict2Obj", &["zip"]).pick_file()
                    {
                        self.zip = Some(p);
                        self.state = State::Idle;
                        self.cancel.store(false, Ordering::Relaxed);
                    }
                });
                if ui
                    .button("Feuilles à imprimer…")
                    .on_hover_text("Enregistre les feuilles à marqueurs A4 et A3 (PDF), à imprimer à 100 %.")
                    .clicked()
                    && let Some(dir) = rfd::FileDialog::new().set_title("Dossier où enregistrer les feuilles").pick_folder()
                {
                    self.sheets = Some(match crate::sheets::save(&dir) {
                        Ok(_) => format!(
                            "Feuilles A4 et A3 enregistrées dans {}. Imprimer à 100 % (taille réelle), sans « ajuster à la page ».",
                            dir.display()
                        ),
                        Err(e) => format!("{e:#}"),
                    });
                }
                if let Some(m) = &self.sheets {
                    ui.label(m);
                }
            });
            ui.add_space(6.0);

            // 2. Settings.
            ui.group(|ui| {
                ui.set_width(ui.available_width());
                ui.add_enabled_ui(!self.running(), |ui| {
                    ui.strong("2. La qualité");
                    ui.horizontal(|ui| {
                        for p in Preset::ALL {
                            if ui.selectable_label(self.preset == p, p.label()).clicked() {
                                let old = self.settings;
                                self.preset = p;
                                self.settings = Settings {
                                    make_glb: old.make_glb,
                                    make_splat: old.make_splat,
                                    fast_shape: old.fast_shape,
                                    hollows: old.hollows,
                                    ..p.settings()
                                };
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("Créer :");
                        ui.checkbox(&mut self.settings.make_glb, "l'objet 3D (GLB)");
                        ui.checkbox(&mut self.settings.make_splat, "le splat (PLY)");
                    });
                    if self.settings.make_glb {
                        // 0: silhouettes, 1: silhouettes + hollows from the photos, 2: splat.
                        let mut mode = match (self.settings.fast_shape, self.settings.hollows) {
                            (true, false) => 0,
                            (true, true) => 1,
                            (false, _) => 2,
                        };
                        ui.horizontal(|ui| {
                            ui.label("Forme de l'objet 3D :");
                            ui.radio_value(&mut mode, 0, "Silhouettes (actuelle)");
                            ui.radio_value(&mut mode, 1, "Avec creux (photos)");
                            ui.radio_value(&mut mode, 2, "Carte graphique (splat)");
                        });
                        self.settings.fast_shape = mode != 2;
                        self.settings.hollows = mode == 1;
                        ui.label(match mode {
                            0 => "Silhouettes : forme tirée du détourage fait sur le téléphone (1 à 2 min). Les creux sont bouchés.",
                            1 => "Avec creux : forme des silhouettes, creusée là où plusieurs photos voient une surface plus loin (intérieur d'un haut-parleur, d'un bol, dessous en retrait). Calcul par le processeur, quelques minutes de plus.",
                            _ => "Carte graphique : forme des silhouettes, creusée par un splat court là où il voit des creux (anse, intérieur de tasse). Plus long.",
                        });
                    }
                    if self.settings.needs_training() {
                        let (steps, res) = self.settings.training();
                        ui.label(format!("Calcul sur la carte graphique : {steps} itérations, photos à {res} px."));
                    } else {
                        ui.label("Pas de calcul de splat : les réglages du splat ne servent pas.");
                    }
                    ui.label("Plus c'est fin, plus c'est long. « Fin » et « Maximum » demandent une carte graphique d'au moins 8 Go et 16 Go de mémoire vive.");
                    egui::CollapsingHeader::new("Réglages détaillés").show(ui, |ui| {
                        let s = &mut self.settings;
                        egui::Grid::new("settings").num_columns(2).spacing([16.0, 6.0]).show(ui, |ui| {
                            choice(ui, "Itérations du splat", "Plus d'itérations = plus net, plus long.", &mut s.steps,
                                &[(7_000, "7 000"), (15_000, "15 000"), (30_000, "30 000"), (50_000, "50 000")]);
                            choice(ui, "Résolution des photos", "Taille (plus grand côté) des photos pour le splat.", &mut s.max_resolution,
                                &[(1280, "1280 px"), (1600, "1600 px"), (1920, "1920 px"), (2560, "2560 px"), (4000, "pleine (4000 px)")]);
                            choice(ui, "Gaussiennes maximum", "Nombre maximum de points du splat (mémoire de la carte graphique).", &mut s.max_splats,
                                &[(1_000_000, "1 million"), (2_000_000, "2 millions"), (4_000_000, "4 millions"), (8_000_000, "8 millions")]);
                            choice(ui, "Finesse du maillage", "Grille de calcul de la forme : nombre de cases sur le plus grand côté de la boîte (640 sur une boîte de 15 cm = cases de 0,25 mm).", &mut s.grid,
                                &[(256, "256 (rapide)"), (384, "384"), (512, "512"), (640, "640 (le plus fin)")]);
                            choice(ui, "Triangles de l'objet 3D", "Taille du fichier GLB.", &mut s.triangles,
                                &[(150_000, "150 000"), (300_000, "300 000"), (600_000, "600 000"), (1_000_000, "1 million")]);
                            choice(ui, "Texture de l'objet 3D", "Taille de l'image de texture. 16K : certains téléphones l'afficheront réduite.", &mut s.texture,
                                &[(4096, "4K (4096)"), (8192, "8K (8192)"), (16384, "16K (16384)")]);
                            choice(ui, "Splat pour le téléphone", "Gaussiennes gardées dans le zip renvoyé au téléphone.", &mut s.phone_splats,
                                &[(250_000, "250 000"), (500_000, "500 000"), (1_000_000, "1 million")]);
                        });
                    });
                });
            });
            ui.add_space(6.0);

            // 3. Run.
            ui.group(|ui| {
                ui.set_width(ui.available_width());
                ui.strong("3. Lancer");
                match &self.state {
                    State::Running { started } => {
                        let p = lock(&self.shared);
                        ui.add(egui::ProgressBar::new(p.progress.fraction).show_percentage());
                        ui.label(format!("{} — {}", p.progress.stage, p.progress.detail));
                        ui.label(format!("Temps écoulé : {}", pipeline::duration(started.elapsed().as_secs_f32())));
                        drop(p);
                        if ui.button("Annuler").clicked() {
                            self.cancel.store(true, Ordering::Relaxed);
                        }
                        ctx.request_repaint_after(std::time::Duration::from_millis(500));
                    }
                    _ => {
                        let ready = self.zip.is_some() && (self.settings.make_glb || self.settings.make_splat);
                        if ready && let Some(plan) = &plan {
                            ui.label(plan_text(plan, &self.settings));
                        }
                        if let Some(zip) = &self.zip {
                            let folder = cache::folder(zip);
                            ui.checkbox(&mut self.recompute_all, "Tout recalculer (ne rien reprendre du calcul précédent)").on_hover_text(format!(
                                "Les étapes de chaque calcul sont gardées dans le dossier « {} » à côté du zip. On peut le supprimer pour gagner de la place.",
                                folder.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
                            ));
                        }
                        if ui.add_enabled(ready, egui::Button::new("Reconstruire")).clicked() {
                            self.start(ctx);
                        }
                        if self.cancel.load(Ordering::Relaxed) && matches!(self.state, State::Idle) {
                            ui.label("Calcul annulé.");
                        }
                    }
                }
                match &self.state {
                    State::Done(out) => {
                        ui.add_space(6.0);
                        ui.colored_label(egui::Color32::from_rgb(0, 120, 0), "Terminé !");
                        ui.label(format!("Dossier : {}", out.folder.display()));
                        let mut made = Vec::new();
                        if out.glb.is_some() {
                            made.push("objet.glb (objet 3D)");
                        }
                        if out.splat.is_some() {
                            made.push("splat_objet.ply (splat)");
                        }
                        ui.label(format!("{}, et le zip à renvoyer au téléphone.", made.join(", ")));
                        ui.horizontal(|ui| {
                            if ui.button("Ouvrir le dossier").clicked() {
                                open(&out.folder);
                            }
                            if let Some(glb) = &out.glb
                                && ui.button("Voir l'objet 3D").clicked()
                            {
                                open(glb);
                            }
                        });
                        egui::CollapsingHeader::new("Rapport").show(ui, |ui| {
                            ui.monospace(&out.report);
                        });
                        let _ = &out.zip;
                    }
                    State::Failed(e) => {
                        ui.add_space(6.0);
                        ui.colored_label(egui::Color32::from_rgb(170, 0, 0), format!("Échec : {e}"));
                    }
                    _ => {}
                }
            });
          });
        });
    }
}
