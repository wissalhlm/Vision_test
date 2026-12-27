"""Partie 2 : opérations morphologiques sur le masque binaire des noyaux.

Étapes :
    1. Opérations de base : érosion, dilatation, ouverture, fermeture.
    2. Nettoyage du masque : ouverture (enlève le bruit), remplissage des trous,
       suppression des petits objets.
    3. Préparation de la séparation des noyaux collés : transformée de distance
       et marqueurs (un maximum local de distance = le centre d'un noyau).
       Les marqueurs sont utilisés par le watershed de la partie 3 (detection.py).
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max


def element_structurant(taille=3):
    """Élément structurant elliptique (mieux adapté aux noyaux ronds qu'un carré)."""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (taille, taille))


# ---------------------------------------------------------------- opérations de base
def erosion(binaire, taille=3, iterations=1):
    return cv2.erode(binaire, element_structurant(taille), iterations=iterations)


def dilatation(binaire, taille=3, iterations=1):
    return cv2.dilate(binaire, element_structurant(taille), iterations=iterations)


def ouverture(binaire, taille=3, iterations=1):
    """Érosion puis dilatation : enlève les petits points de bruit."""
    return cv2.morphologyEx(binaire, cv2.MORPH_OPEN, element_structurant(taille),
                            iterations=iterations)


def fermeture(binaire, taille=3, iterations=1):
    """Dilatation puis érosion : bouche les petits trous et fissures."""
    return cv2.morphologyEx(binaire, cv2.MORPH_CLOSE, element_structurant(taille),
                            iterations=iterations)


# ---------------------------------------------------------------- nettoyage
def remplir_trous(binaire):
    """Remplit les trous à l'intérieur des noyaux (nucléoles sombres, etc.)."""
    return (ndi.binary_fill_holes(binaire > 0) * 255).astype(np.uint8)


def supprimer_petits_objets(binaire, surface_min=15):
    """Supprime les composantes connexes plus petites que surface_min pixels."""
    etiquettes, _ = ndi.label(binaire > 0)
    surfaces = np.bincount(etiquettes.ravel())
    garder = surfaces >= surface_min
    garder[0] = False
    return (garder[etiquettes] * 255).astype(np.uint8)


def nettoyer_masque(binaire, taille=3, surface_min=15):
    """Ouverture + remplissage des trous + suppression des petits objets."""
    masque = ouverture(binaire, taille)
    masque = remplir_trous(masque)
    return supprimer_petits_objets(masque, surface_min)


# ---------------------------------------------------------------- séparation
def carte_distance(masque):
    """Distance de chaque pixel de noyau au fond le plus proche (float32)."""
    return cv2.distanceTransform((masque > 0).astype(np.uint8), cv2.DIST_L2, 5)


def trouver_marqueurs(masque, distance_min=6, seuil_relatif=0.3):
    """Un marqueur par noyau : les maxima locaux de la carte de distance.

    distance_min : écart minimal (px) entre deux centres, à peu près le rayon
                   du plus petit noyau.
    seuil_relatif : ignore les maxima plus faibles que cette fraction du maximum
                   de leur composante (évite de couper un noyau allongé en deux).
    Retourne (distance, image des marqueurs étiquetés 1..N).
    """
    distance = carte_distance(masque)
    composantes, _ = ndi.label(masque > 0)
    # Seuil relatif calculé par composante connexe
    max_par_comp = ndi.maximum(distance, composantes, np.arange(composantes.max() + 1))
    plancher = np.asarray(max_par_comp)[composantes] * seuil_relatif
    lisse = cv2.GaussianBlur(distance, (3, 3), 0)
    pics = peak_local_max(lisse, min_distance=distance_min, labels=composantes,
                          exclude_border=False)
    pics = pics[lisse[pics[:, 0], pics[:, 1]] >= plancher[pics[:, 0], pics[:, 1]]]
    points = np.zeros(masque.shape, dtype=bool)
    points[tuple(pics.T)] = True
    marqueurs, _ = ndi.label(points)
    return distance, marqueurs


if __name__ == "__main__":
    import sys
    from pathlib import Path

    from preprocessing import charger_image, chemin_image, lister_echantillons, pretraiter

    racine = Path(__file__).resolve().parent.parent
    dossier = Path(sys.argv[1]) if len(sys.argv) > 1 else racine / "dataset" / "bbbc038_samples"
    echantillon = lister_echantillons(dossier)[0]
    binaire = pretraiter(charger_image(chemin_image(echantillon)))["binaire"]
    masque = nettoyer_masque(binaire)
    _, marqueurs = trouver_marqueurs(masque)
    (racine / "results").mkdir(exist_ok=True)
    cv2.imwrite(str(racine / "results" / "masque_morphologie.png"), masque)
    print(f"Masque nettoyé enregistré : results/masque_morphologie.png "
          f"({marqueurs.max()} marqueurs)")
