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
| `sheet.frames_with_sheet`, `sheet.world_from_sheet` | nombre de photos où la feuille est vue, placement de la feuille dans le repère monde |
| `full_resolution_stream` | `"LxH"` du flux pleine résolution, ou `null` |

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
| `sheet_transform_matrix`, `sheet_markers`, `sheet_rms_px` | caméra → repère de la feuille (origine au centre, +Y vers le haut), si la feuille est vue |
| `arcore_transform_matrix`, `anchor_matrix` | poses ARCore brutes |
| `timestamp_ns` | horodatage capteur |

## Feuille A4
`assets/pict2obj_feuille_A4.pdf`, générée par `tools/make_marker_sheet.py` : 10 marqueurs ArUco 4×4 (ids 0 à 9) de 32 mm en périphérie,
un centre gris neutre et une règle de 4 cm pour vérifier l'impression à 100 %.
