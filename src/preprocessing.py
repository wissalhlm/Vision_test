"""Partie 1 : chargement et prétraitement des images BBBC038 (Data Science Bowl 2018).

Étapes :
    1. Charger une image du dataset (PNG RGBA du format Kaggle, ou TIFF).
    2. La convertir en niveaux de gris.
    3. Étirer le contraste (les images de fluorescence sont souvent très sombres).
    4. Inverser l'image si le fond est clair (images en fond clair / coloration H&E),
       pour que les noyaux soient toujours clairs sur fond sombre.
    5. Réduire le bruit avec un flou gaussien.
    6. Seuiller (global ou Otsu) pour obtenir une image binaire 0 / 255.
    7. Cas fond clair (cellules entières visibles, noyaux sombres) : un Otsu global
       sépare les cellules du fond, pas les noyaux. On rehausse donc les noyaux
       par rapport au cytoplasme qui les entoure (fermeture morphologique = « bottom-hat »
       relatif) et on seuille uniquement à l'intérieur des cellules.

Organisation du dataset attendue (format Kaggle « stage1_train ») :

    dataset/stage1_train/<id>/images/<id>.png
    dataset/stage1_train/<id>/masks/<id_masque>.png   (un masque par noyau)
"""
from pathlib import Path

import cv2
import numpy as np

EXTENSIONS = (".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp")


# ---------------------------------------------------------------- chargement
def lister_echantillons(dossier):
    """Retourne la liste triée des dossiers d'échantillons (un par image) du dataset."""
    dossier = Path(dossier)
    if not dossier.is_dir():
        raise FileNotFoundError(f"Dossier introuvable : {dossier}")
    return sorted(d for d in dossier.iterdir() if (d / "images").is_dir())


def chemin_image(echantillon):
    """Chemin de l'image d'un dossier d'échantillon (<id>/images/<id>.png)."""
    images = sorted(p for p in (Path(echantillon) / "images").iterdir()
                    if p.suffix.lower() in EXTENSIONS)
    if not images:
        raise FileNotFoundError(f"Aucune image dans {echantillon}/images")
    return images[0]


def charger_image(chemin):
    """Charge une image en uint8, en BGR (3 canaux) ou en gris (1 canal).

    Les PNG du dataset sont en RGBA : le canal alpha (toujours plein) est ignoré.
    Les images 16 bits sont ramenées à 8 bits.
    """
    image = cv2.imread(str(chemin), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Image illisible : {chemin}")
    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if image.ndim == 3 and image.shape[2] == 4:
        image = image[:, :, :3]
    return image


# ---------------------------------------------------------------- prétraitement
def convertir_en_gris(image):
    """Convertit une image BGR en niveaux de gris (ne fait rien si déjà en gris)."""
    if image.ndim == 2:
        return image.copy()
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def etirer_contraste(gris, p_bas=1, p_haut=99.8):
    """Étire l'histogramme entre deux percentiles (robuste aux pixels extrêmes)."""
    bas, haut = np.percentile(gris, (p_bas, p_haut))
    if haut <= bas:
        return gris.copy()
    etire = (gris.astype(np.float32) - bas) * 255.0 / (haut - bas)
    return np.clip(etire, 0, 255).astype(np.uint8)


def fond_est_clair(gris):
    """Vrai si le fond est clair (noyaux sombres) : la médiane est au-dessus du seuil d'Otsu.

    Le fond occupe la majorité des pixels, donc la médiane est un pixel de fond.
    """
    seuil, _ = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return np.median(gris) > seuil


def normaliser_polarite(gris):
    """Inverse l'image si le fond est clair. Retourne (image, inversee)."""
    if fond_est_clair(gris):
        return cv2.bitwise_not(gris), True
    return gris, False


def appliquer_flou_gaussien(gris, taille=5):
    """Flou gaussien pour réduire le bruit avant le seuillage."""
    return cv2.GaussianBlur(gris, (taille, taille), 0)


def seuillage_global(gris, seuil=127):
    """Seuillage avec une valeur fixe. Retourne (seuil, binaire)."""
    return cv2.threshold(gris, seuil, 255, cv2.THRESH_BINARY)


def seuillage_otsu(gris):
    """Seuillage automatique d'Otsu. Retourne (seuil calculé, binaire)."""
    return cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)


def taille_noyau_auto(gris):
    """Taille (px, impaire) d'un élément structurant un peu plus grand qu'un noyau.

    Estimation simple à partir de la taille de l'image (environ 1/30 du petit côté),
    bornée entre 15 et 61 px.
    """
    k = int(np.clip(min(gris.shape[:2]) / 30, 15, 61))
    return k + 1 - k % 2


def rehausser_noyaux_fond_clair(gris, taille_noyau):
    """Carte « noyau » pour une image fond clair (noyaux plus sombres que le cytoplasme).

    La fermeture morphologique avec un disque plus grand qu'un noyau « bouche » les
    noyaux sombres et reconstruit le cytoplasme autour d'eux. La différence relative
    (fermeture - image) / fermeture vaut donc ~0 dans le cytoplasme et le fond, et
    est forte dans les noyaux, même dans les cellules très sombres.
    Retourne une image uint8 (noyaux clairs sur fond noir).
    """
    g = gris.astype(np.float32)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (taille_noyau, taille_noyau))
    fermeture = cv2.morphologyEx(g, cv2.MORPH_CLOSE, se)
    relatif = (fermeture - g) / (fermeture + 1.0)
    return cv2.normalize(relatif, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def masque_cellules(inverse_flou, taille_noyau):
    """Zone des cellules (Otsu sur l'image inversée), légèrement érodée pour ignorer
    le bord cellule / fond où la fermeture donne de faux noyaux."""
    _, cellules = seuillage_otsu(inverse_flou)
    r = max(3, taille_noyau // 2)
    return cv2.erode(cellules, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))


def seuillage_otsu_dans(image, zone):
    """Otsu calculé seulement sur les pixels de la zone. Retourne (seuil, binaire)."""
    valeurs = image[zone > 0]
    if valeurs.size == 0:
        return 0.0, np.zeros_like(image)
    seuil, _ = cv2.threshold(valeurs.reshape(-1, 1), 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binaire = ((image > seuil) & (zone > 0)).astype(np.uint8) * 255
    return seuil, binaire


def pretraiter(image, taille_flou=3, taille_noyau=None):
    """Chaîne complète de prétraitement.

    taille_noyau : taille (px) un peu supérieure au diamètre d'un noyau, utilisée
                   pour les images fond clair. None = estimation automatique.

    Retourne un dictionnaire avec chaque étape intermédiaire :
    gris, contraste, inversee (bool), flou, rehausse, seuil, binaire.
    """
    gris = convertir_en_gris(image)
    contraste = etirer_contraste(gris)
    contraste, inversee = normaliser_polarite(contraste)
    flou = appliquer_flou_gaussien(contraste, taille_flou)
    if inversee:
        # Fond clair : les noyaux sont sombres DANS des cellules grises.
        k = taille_noyau or taille_noyau_auto(gris)
        k = int(k) + 1 - int(k) % 2
        gris_flou = appliquer_flou_gaussien(gris, max(taille_flou, 5))
        rehausse = rehausser_noyaux_fond_clair(gris_flou, k)
        cellules = masque_cellules(appliquer_flou_gaussien(contraste, 5), k)
        seuil, binaire = seuillage_otsu_dans(rehausse, cellules)
    else:
        rehausse = flou
        seuil, binaire = seuillage_otsu(flou)
    return {"gris": gris, "contraste": contraste, "inversee": inversee,
            "flou": flou, "rehausse": rehausse, "seuil": seuil, "binaire": binaire}


if __name__ == "__main__":
    import sys

    racine = Path(__file__).resolve().parent.parent
    dossier = Path(sys.argv[1]) if len(sys.argv) > 1 else racine / "dataset" / "bbbc038_samples"
    echantillon = lister_echantillons(dossier)[0]
    etapes = pretraiter(charger_image(chemin_image(echantillon)))
    (racine / "results").mkdir(exist_ok=True)
    cv2.imwrite(str(racine / "results" / "binaire_otsu.png"), etapes["binaire"])
    print(f"{echantillon.name[:12]}… seuil d'Otsu = {etapes['seuil']:.0f}, "
          f"inversée = {etapes['inversee']} -> results/binaire_otsu.png")
