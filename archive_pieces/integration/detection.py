"""Partie 3 : détection des contours, filtrage, numérotation et comptage des pièces."""
import cv2
import numpy as np


def preparer_binaire(binaire):
    """Binarise l'image et met les pièces en blanc sur fond noir."""
    _, binaire = cv2.threshold(binaire, 127, 255, cv2.THRESH_BINARY)
    if np.mean(binaire) > 127:
        binaire = cv2.bitwise_not(binaire)
    return binaire


def trouver_contours(binaire):
    """Retourne les contours extérieurs de l'image binaire."""
    contours, _ = cv2.findContours(binaire, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def filtrer_contours(contours, min_area=100, max_area=None):
    """Garde les contours dont la surface est entre min_area et max_area.

    max_area=None : pas de limite haute.
    max_area="auto" : 3 fois la surface médiane des contours gardés par min_area.
    """
    candidats = [c for c in contours if cv2.contourArea(c) >= min_area]
    if max_area == "auto" and candidats:
        max_area = 3 * np.median([cv2.contourArea(c) for c in candidats])
    if max_area is None or max_area == "auto":
        return candidats
    return [c for c in candidats if cv2.contourArea(c) <= max_area]


def lisser_contours(binaire, contours, marge=5):
    """Remplit chaque pièce, l'élargit légèrement et renvoie son enveloppe convexe.

    Corrige les bords rognés des pièces (fond clair en haut de l'image).
    """
    masque = np.zeros_like(binaire)
    cv2.drawContours(masque, contours, -1, 255, thickness=-1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (marge, marge))
    masque = cv2.dilate(masque, k)
    return [cv2.convexHull(c) for c in trouver_contours(masque)]


def dessiner_et_numeroter(image, contours):
    """Dessine, numérote les pièces et affiche le total. Retourne (image, nombre)."""
    sortie = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    for i, c in enumerate(contours, start=1):
        cv2.drawContours(sortie, [c], -1, (0, 255, 0), 2)
        M = cv2.moments(c)
        if M["m00"] != 0:
            cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
            cv2.putText(sortie, str(i), (cx - 10, cy + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    nb = len(contours)
    cv2.putText(sortie, f"Pieces: {nb}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    return sortie, nb


def detecter_pieces(binaire, image_originale, min_area=100, max_area="auto"):
    """Pipeline complet : binaire -> contours -> filtrage -> dessin et comptage."""
    binaire = preparer_binaire(binaire)
    contours = filtrer_contours(trouver_contours(binaire), min_area, max_area)
    contours = lisser_contours(binaire, contours)
    return dessiner_et_numeroter(image_originale, contours)


if __name__ == "__main__":
    b = cv2.imread("results/coins_morphology.png", cv2.IMREAD_GRAYSCALE)
    o = cv2.imread("dataset/coins.png")
    if b is None or o is None:
        raise SystemExit("Image introuvable : lancer depuis la racine du projet.")

    img, n = detecter_pieces(b, o, min_area=100, max_area="auto")
    cv2.imwrite("results/coins_detected.png", img)
    print("Nombre de pièces :", n)
