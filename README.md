# Pict2Obj

Appli Android pour scanner un objet du quotidien en 3D, entièrement sur le téléphone.

## Étapes prévues
1. **Capture guidée** (en cours) : détection de la table avec ARCore, boîte réglable autour de l'objet,
   points de couverture qui se remplissent autour de l'objet, photos prises automatiquement
   quand le cadrage est bon, refus des photos floues / trop sombres, position de la caméra enregistrée
   pour chaque photo.
2. Détourage de l'objet (suppression du fond et du support).
3. Reconstruction 3D sur le téléphone (Gaussian Splatting).
4. Visionneuse 3D rotative + export / partage.

## Installer l'appli
Chaque modification sur `main` produit un APK dans la page **Releases** du dépôt
(`Pict2Obj.apk`). Sur le téléphone : ouvrir la dernière release, télécharger l'APK, l'ouvrir et
autoriser l'installation d'applis inconnues si Android le demande.

## Format d'un scan
Dans `Android/data/com.pict2obj/files/scans/scan_AAAAMMJJ_HHMMSS/` (ou via le bouton *Partager*, en .zip) :
- `images/frame_000.jpg …` : photos en orientation du capteur (paysage).
- `transforms.json` : format compatible Nerfstudio (intrinsèques par photo + matrice caméra→monde,
  convention OpenGL, monde ARCore en mètres avec Y vers le haut), plus la boîte de l'objet
  sous la clé `pict2obj`.

## Développement
Kotlin, Jetpack Compose, ARCore. Compilation : `./gradlew assembleRelease` (GitHub Actions le fait
à chaque push). La clé de signature n'est pas dans le dépôt (public) : GitHub Actions la lit dans les
secrets `SIGNING_KEYSTORE_B64` (fichier PKCS12 en base64, alias `pict2obj`) et `SIGNING_PASSWORD`, pour
que chaque nouvel APK puisse s'installer par-dessus l'ancien. Sans ces secrets, une compilation locale
utilise la clé de débogage.
