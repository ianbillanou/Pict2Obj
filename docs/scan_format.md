# Format d'un scan (transforms.json, version 4)

Dossier `scans/scan_AAAAMMJJ_HHMMSS/` : `images/frame_NNN.jpg` (orientation capteur, paysage) + `transforms.json`.

## Racine
Compatible Nerfstudio : `camera_model` = `PINHOLE`, `frames[]`. Les valeurs `fl_x`, `fl_y`, `cx`, `cy`, `w` et `h` de la racine
sont celles de la première photo. **Utiliser plutôt celles de chaque photo**, car un même scan peut mélanger pleine résolution et 1080p.

## `pict2obj`
| Champ | Sens |
|---|---|
| `version` | 4 |
| `complete` | capture terminée normalement |
| `box.base_center` | centre de la base de la boîte, posé sur le support (m, repère monde, +Y vers le haut) |
| `box.shape` | `"cuboid"` (défaut si absent) ou `"dome"` |
| `box.width` / `depth` / `height` / `yaw_deg` | pavé : dimensions et rotation autour de Y. Dôme : width = depth = 2 × radius, height = radius |
| `box.radius` | dôme seulement : rayon de la demi-sphère, centrée sur `base_center` |
| `sheet.used` | les poses viennent de la feuille à marqueurs (voir `pose_source`) |
| `sheet.layout` | feuille utilisée : `1` = 10 marqueurs de 32 mm (ids 0-9), `2` = ChArUco pleine page (7 × 10 cases de 26 mm, marqueurs de 19,5 mm, ids 10-44, origine du plateau en (−91, −130) mm, centre gris uni de x ∈ [−65, 65] mm × z ∈ [−78, 78] mm), `3` = la même ChArUco en **A3** (tout × √2 : cases de 36,77 mm, marqueurs de 27,58 mm, ids 50-84 du dictionnaire DICT_4X4_100, origine du plateau en (−128,7, −183,8) mm, centre gris x ∈ [−91,9, 91,9] × z ∈ [−110,3, 110,3] mm), `0` = aucune |
| `sheet.format` | papier de la feuille réellement vue sur les photos : `"A4"`, `"A3"` ou `null` (aucune) ; `sheet.paper_size_m` = [largeur, hauteur] en mètres |
| `sheet.format_selected_in_settings` | format choisi dans les Paramètres au moment du scan (`"A4"` ou `"A3"`) ; la détection reconnaît les deux feuilles toute seule, c'est `sheet.format` qui fait foi |
| `sheet.frames_with_sheet`, `sheet.world_from_sheet` | nombre de photos où la feuille est vue, placement de la feuille dans le repère monde |
| `full_resolution_stream` | `"LxH"` du flux pleine résolution, ou `null` |
| `exposure_locked` | exposition et balance des blancs figées pendant la capture (anciennes versions seulement ; toujours `false` depuis glb-build-17x, car le blocage faisait bouger la boîte ARCore) |
| `equalize_colors` | option « Égaliser la luminosité et les couleurs » : la 3D doit égaliser les photos d'après `frames[].camera` (`exposure_time_ns`, `iso`, `wb_gains_rggb`) |

## Par photo (`frames[]`)
| Champ | Sens |
|---|---|
| `transform_matrix` | caméra → monde (convention OpenGL : +X droite, +Y haut, −Z vers l'avant) |
| `pose_source` | `"sheet"` (feuille, sans dérive), `"sheet_nearby"` (feuille hors champ : placée par rapport aux photos avec feuille prises juste avant/après, ~2-5 mm) ou `"arcore"` (relative à l'ancre de l'objet, peut avoir sauté de plusieurs cm). Si `sheet.used`, ignorer les photos `"arcore"`. |
| `capture_pass` | `"overview"` (objet entier dans l'image) ou `"close"` (détail : **l'objet peut être coupé par le bord de l'image**) |
| `image_source` | `"full_resolution"` (flux Camera2 partagé, ~4000×2250 sur S24) ou `"arcore_cpu"` (1920×1080) |
| `fl_x`, `fl_y`, `cx`, `cy`, `w`, `h` | intrinsèques propres à cette photo |
| `sharpness` | variance du laplacien (comparable seulement entre photos de même `image_source`) |
| `sector` | zone du tour d'ensemble (−1 pour les photos de près) |
| `sheet_layout`, `sheet_corners` | feuille vue sur cette photo (1, 2 ou 3) et, pour les ChArUco, nombre de coins d'échiquier utilisés. Seules les photos de la feuille majoritaire du scan servent aux poses |
| `sheet_transform_matrix`, `sheet_markers`, `sheet_rms_px` | caméra → repère de la feuille (origine au centre, +Y vers le haut), si la feuille est vue |
| `arcore_transform_matrix`, `anchor_matrix` | poses ARCore brutes |
| `timestamp_ns` | horodatage capteur |
| `camera` | (si caméra partagée) réglages réels de cette photo d'après Camera2 : `focus_distance_diopters` (1/m, 0 = infini ; la focale varie légèrement avec la mise au point), `lens_moving`, `af_state`, `exposure_time_ns`, `iso`, `wb_gains_rggb`, `lens_intrinsic_calibration` [fx, fy, cx, cy, s] (pixels du capteur actif, pas de l'image), `lens_distortion` [k1, k2, k3, p1, p2], `distortion_correction_mode` (0 = aucune, 1 = rapide, 2 = haute qualité), `active_array`, `pre_correction_array`, `crop_region` [gauche, haut, largeur, hauteur] (pixels capteur) |
| `full_res_offset_ms` | photo pleine résolution : écart de temps avec l'image ARCore de la pose (0 = même image capteur ; jusqu'à ±70 ms si le flux pleine résolution a sauté cette image, téléphone tenu immobile). `full_res_miss` : raison du repli en 1080p, le cas échéant |
| `intrinsics_source` | `camera2` : `fl_x/fl_y/cx/cy` viennent de `lens_intrinsic_calibration` de cette photo, ramenée à l'image (crop centré au format de l'image puis mise à l'échelle) ; `arcore` : valeurs ARCore. La feuille (solvePnP) utilise les mêmes. |
| `arcore_intrinsics` | [fx, fy, cx, cy] d'ARCore à l'échelle de l'image, pour comparaison (ARCore se trompait de ~7 % sur la focale du S24, glb-build-168) |

## Feuilles A4 et A3
Version 2 (actuelle) : `python3 tools/make_charuco_sheet.py DOSSIER A4|A3` → `app/src/main/assets/pict2obj_feuille_A4.pdf` et `pict2obj_feuille_A3.pdf` (+ `layout.json`), plateau ChArUco pleine page, au moins 4 marqueurs exigés. L'A3 est l'A4 agrandie de √2 avec d'autres identifiants de marqueurs : le format se reconnaît sur la photo. Détection : DICT_4X4_100 (ses 50 premiers marqueurs = DICT_4X4_50). Version 1 (anciens scans) :
`assets/pict2obj_feuille_A4.pdf`, générée par `tools/make_marker_sheet.py` : 10 marqueurs ArUco 4×4 (ids 0 à 9) de 32 mm en périphérie,
un centre gris neutre et une règle de 4 cm pour vérifier l'impression à 100 %.

## Résultats de l'appli PC (zip complété)
L'appli Windows `Pict2Obj-PC.exe` (dossier `windows/`) lit le zip d'un scan et écrit, dans un dossier `<nom du zip>_PC` à côté de lui :
`objet.glb`, `splat_objet.ply` (objet posé à l'origine), `rapport.txt` et `<nom du zip>_PC.zip`.

`<nom du zip>_PC.zip` est une copie du zip d'origine (même dossier racine `scan_AAAAMMJJ_HHMMSS/`, mêmes entrées) dont
`mesh/`, `model/` et `pc/` sont remplacés par :

| Entrée | Contenu |
|---|---|
| `mesh/objet.glb` | maillage texturé : mètres, +Y en haut, objet posé sur y = 0 et centré sur la boîte, matériau `KHR_materials_unlit`, 3 sommets par triangle, une texture JPEG de 4096 à 16384 px |
| `model/model.ply` | splat 3DGS au format Brush, repère **monde** du scan (comme `transforms.json`), SH degré 3, objet seul, plafonné (500 000 gaussiennes par défaut) |
| `model/info.json` | point de vue par défaut : `target`, `distance`, `elevation_deg`, `azimuth_deg` (azimut = atan2(dx, dz)) |
| `pc/reconstruction.json` | `format` (1), `app`, `created` (ISO 8601), `settings`, `splats`, `triangles`, `texture_size`, `seconds` |
| `pc/rapport.txt` | résumé lisible du calcul |

### Import sur le téléphone
Il faut `transforms.json` et au moins une photo. `model/` du zip remplace celui du téléphone (un ancien
`model.pgs` disparaît). Un `mesh/objet.glb` du zip devient un objet de plus dans la liste des objets 3D du scan (voir
plus bas), sans effacer ceux du téléphone ; s'il est identique à un objet déjà enregistré, aucun doublon n'est créé. Un scan déjà présent (même nom de dossier) est mis à jour sans doublon. Un zip sans dossier
racine est accepté, avec un nom tiré du fichier sans le suffixe `_PC`. Les textures sont réduites à 4096 px au chargement,
les coefficients SH au-delà du degré 1 sont ignorés.

## Objets 3D enregistrés (téléphone)
Chaque calcul « Objet 3D » ajoute un objet au lieu de remplacer le précédent :

| Chemin | Contenu |
|---|---|
| `mesh/objects/obj_<ms>/objet.glb` | l'objet (même format que `mesh/objet.glb`) |
| `mesh/objects/obj_<ms>/info.json` | `created_ms`, `settings` (réglages en clair), `imported`, `studio_stamp` (identifie le détourage utilisé) |
| `mesh/objects/obj_<ms>/photos.json` | rendu photo de la visionneuse : par vue détourée (`studio/view_NNN.jpg` + masque), caméra dans le repère du GLB (`R`, `t`, `A` : pixel = A·(x/z, y/z, 1) avec (x, y, z) = R·p + t, axes OpenCV), `gain` RVB d'égalisation, `eye` (centre de la caméra) |
| `mesh/selected.json` | objet affiché (`id`) et taille/date de la copie `mesh/objet.glb` |
| `mesh/objet.glb` | copie de l'objet affiché : c'est lui que lisent le mode AR, le zip partagé et l'appli PC |

`mesh/objects/` n'est pas mis dans le zip partagé (seul l'objet affiché l'est). Le rendu photo n'est proposé que si
`studio_stamp` correspond encore au détourage (refaire le détourage le désactive pour les objets plus anciens).
