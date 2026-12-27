"""Partie 3 : détection, séparation et comptage des noyaux.

Étapes :
    1. Séparer les noyaux qui se touchent avec un watershed guidé par les
       marqueurs de la partie 2 (morphology.py).
    2. Filtrer les objets par surface (bruit, débris).
    3. Compter les noyaux et extraire leurs mesures (surface, diamètre, circularité).
    4. Dessiner les contours numérotés sur l'image originale.

La fonction detecter_noyaux() enchaîne les trois parties du projet.
"""
import cv2
import numpy as np
from skimage.measure import regionprops
from skimage.segmentation import relabel_sequential, watershed

from morphology import nettoyer_masque, trouver_marqueurs
from preprocessing import pretraiter


# ---------------------------------------------------------------- séparation
def separer_noyaux(masque, distance, marqueurs):
    """Watershed sur l'opposé de la carte de distance, limité au masque.

    Retourne une image d'étiquettes : 0 = fond, 1..N = un noyau par valeur.
    """
    return watershed(-distance, marqueurs, mask=masque > 0)


def filtrer_par_surface(etiquettes, surface_min=15, surface_max=None):
    """Supprime les objets trop petits (bruit) ou trop grands (amas, débris)."""
    surfaces = np.bincount(etiquettes.ravel())
    garder = surfaces >= surface_min
    if surface_max is not None:
        garder &= surfaces <= surface_max
    garder[0] = False
    filtre = np.where(garder[etiquettes], etiquettes, 0)
    return relabel_sequential(filtre)[0]


def filtrer_par_forme(etiquettes, solidite_min=0.8, circularite_min=0.45):
    """Garde les objets compacts (noyaux) et supprime les plis / bords de cellules allongés.

    solidite = surface / surface de l'enveloppe convexe, circularite = 4·pi·A / P².
    """
    garder = np.zeros(etiquettes.max() + 1, dtype=bool)
    for r in regionprops(etiquettes):
        p = r.perimeter
        circ = 4 * np.pi * r.area / p ** 2 if p else 0
        garder[r.label] = r.solidity >= solidite_min and circ >= circularite_min
    filtre = np.where(garder[etiquettes], etiquettes, 0)
    return relabel_sequential(filtre)[0]


# ---------------------------------------------------------------- comptage
def compter(etiquettes):
    """Nombre de noyaux détectés."""
    return len(np.unique(etiquettes)) - (1 if 0 in etiquettes else 0)


def mesurer(etiquettes):
    """Liste de dictionnaires : une ligne de mesures par noyau."""
    lignes = []
    for r in regionprops(etiquettes):
        perimetre = r.perimeter_crofton
        circ = 4 * np.pi * r.area / perimetre ** 2 if perimetre else 0
        lignes.append({"id": r.label, "surface_px": int(r.area),
                       "diametre_px": round(r.equivalent_diameter_area, 1),
                       "circularite": round(min(circ, 1.0), 2),
                       "y": int(r.centroid[0]), "x": int(r.centroid[1])})
    return lignes


# ---------------------------------------------------------------- visualisation
def dessiner_resultat(image, etiquettes, couleur=(0, 255, 0), numeroter=True,
                      couleur_numero=(0, 0, 255), titre="Noyaux", taille_min=1000):
    """Dessine le contour de chaque noyau, son numéro et le total (style coins_detected.png).

    Contours verts, numéros rouges au centre de chaque objet, total en haut à gauche.
    Les épaisseurs et la taille du texte s'adaptent à la taille de l'image et des noyaux.
    Les petites images sont agrandies (jusqu'à taille_min px) pour que les numéros restent lisibles.
    """
    sortie = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    f = int(min(4, max(1, np.ceil(taille_min / min(etiquettes.shape)))))
    if f > 1:
        sortie = cv2.resize(sortie, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        etiquettes = cv2.resize(etiquettes.astype(np.int32), None, fx=f, fy=f,
                                interpolation=cv2.INTER_NEAREST)
    regions = regionprops(etiquettes)
    h, w = etiquettes.shape
    diam = np.median([r.equivalent_diameter_area for r in regions]) if regions else 10
    echelle = float(np.clip(diam / 40, 0.3, 1.0))
    epaisseur = int(np.clip(round(diam / 15), 1, 3))
    trait = max(1, round(echelle * 1.5))
    for r in regions:
        objet = (etiquettes == r.label).astype(np.uint8)
        contours, _ = cv2.findContours(objet, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(sortie, contours, -1, couleur, epaisseur, cv2.LINE_AA)
    if numeroter:
        for r in regions:
            y, x = map(int, r.centroid)
            texte = str(r.label)
            (tw, th), _ = cv2.getTextSize(texte, cv2.FONT_HERSHEY_SIMPLEX, echelle, trait)
            org = (x - tw // 2, y + th // 2)
            cv2.putText(sortie, texte, org, cv2.FONT_HERSHEY_SIMPLEX, echelle, couleur_numero,
                        trait, cv2.LINE_AA)
    # Total en haut à gauche, sur un bandeau blanc pour rester lisible
    total = f"{titre}: {compter(etiquettes)}"
    fs = float(np.clip(min(h, w) / 600, 0.5, 1.6))
    tt = max(1, round(fs * 2))
    (tw, th), base = cv2.getTextSize(total, cv2.FONT_HERSHEY_SIMPLEX, fs, tt)
    m = round(8 * fs)
    cv2.rectangle(sortie, (0, 0), (tw + 2 * m, th + base + 2 * m), (255, 255, 255), -1)
    cv2.putText(sortie, total, (m, m + th), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 0, 0), tt,
                cv2.LINE_AA)
    return sortie


# ---------------------------------------------------------------- pipeline complet
def detecter_noyaux(image, taille_flou=3, taille_morpho=3, surface_min=15,
                    distance_min=6, seuil_relatif=0.3, separer=True, taille_noyau=None):
    """Prétraitement -> morphologie -> détection.

    taille_noyau : pour les images fond clair, taille (px) un peu supérieure au
                   diamètre d'un noyau (None = automatique).

    Retourne un dictionnaire : etapes du prétraitement, masque, distance,
    marqueurs, etiquettes et nombre de noyaux.
    """
    etapes = pretraiter(image, taille_flou, taille_noyau)
    masque = nettoyer_masque(etapes["binaire"], taille_morpho, surface_min)
    distance, marqueurs = trouver_marqueurs(masque, distance_min, seuil_relatif)
    if separer:
        etiquettes = separer_noyaux(masque, distance, marqueurs)
    else:
        etiquettes = cv2.connectedComponents(masque, connectivity=8)[1]
    etiquettes = filtrer_par_surface(etiquettes, surface_min)
    if etapes["inversee"]:
        # Fond clair : on enlève les plis et bords de cellules restants (objets non compacts)
        etiquettes = filtrer_par_forme(etiquettes)
        surfaces = np.bincount(etiquettes.ravel())[1:]
        if surfaces.size:  # débris nettement plus petits que le noyau typique
            etiquettes = filtrer_par_surface(etiquettes, max(surface_min, 0.4 * np.median(surfaces)))
    return {**etapes, "masque": masque, "distance": distance, "marqueurs": marqueurs,
            "etiquettes": etiquettes, "nombre": compter(etiquettes)}


if __name__ == "__main__":
    import sys
    from pathlib import Path

    from preprocessing import charger_image, chemin_image, lister_echantillons

    racine = Path(__file__).resolve().parent.parent
    dossier = Path(sys.argv[1]) if len(sys.argv) > 1 else racine / "dataset" / "bbbc038_samples"
    echantillon = lister_echantillons(dossier)[0]
    image = charger_image(chemin_image(echantillon))
    res = detecter_noyaux(image)
    (racine / "results").mkdir(exist_ok=True)
    cv2.imwrite(str(racine / "results" / "noyaux_detectes.png"),
                dessiner_resultat(image, res["etiquettes"]))
    print(f"Noyaux détectés : {res['nombre']} -> results/noyaux_detectes.png")
