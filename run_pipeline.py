"""Lance le pipeline complet sur un dossier BBBC038 et évalue chaque image.

Exemples (depuis la racine du projet) :

    python run_pipeline.py                                   # échantillons fournis
    python run_pipeline.py --dataset dataset/stage1_train --limite 100

Sorties :
    results/metriques.csv        une ligne de métriques par image
    results/apercus/<id>.png     original | binaire | détection | vérité terrain
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "src"))

from detection import dessiner_resultat, detecter_noyaux  # noqa: E402
from evaluation import charger_verite_terrain, evaluer  # noqa: E402
from preprocessing import charger_image, chemin_image, lister_echantillons  # noqa: E402


def apercu(res, verite):
    """Bandeau de 4 images : contraste, binaire, détection, vérité terrain."""
    base = cv2.cvtColor(res["contraste"], cv2.COLOR_GRAY2BGR)
    binaire = cv2.cvtColor(res["masque"], cv2.COLOR_GRAY2BGR)
    detection = dessiner_resultat(base, res["etiquettes"], taille_min=0)
    reel = dessiner_resultat(base, verite, couleur=(255, 0, 255), numeroter=False, titre="Reels",
                             taille_min=0)
    return np.hstack([base, binaire, detection, reel])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default=RACINE / "dataset" / "bbbc038_samples", type=Path)
    parser.add_argument("--limite", type=int, default=None, help="nombre max d'images")
    parser.add_argument("--sortie", default=RACINE / "results", type=Path)
    parser.add_argument("--sans-apercus", action="store_true")
    args = parser.parse_args()

    echantillons = lister_echantillons(args.dataset)[: args.limite]
    dossier_apercus = args.sortie / "apercus"
    dossier_apercus.mkdir(parents=True, exist_ok=True)

    lignes = []
    for i, echantillon in enumerate(echantillons, 1):
        image = charger_image(chemin_image(echantillon))
        res = detecter_noyaux(image)
        verite = charger_verite_terrain(echantillon)
        m = evaluer(verite, res["etiquettes"])
        lignes.append({"image": echantillon.name, "hauteur": image.shape[0],
                       "largeur": image.shape[1], "inversee": res["inversee"], **m})
        if not args.sans_apercus:
            cv2.imwrite(str(dossier_apercus / f"{echantillon.name[:16]}.png"), apercu(res, verite))
        print(f"[{i}/{len(echantillons)}] {echantillon.name[:12]}  réels={m['noyaux_reels']:4d}"
              f"  prédits={m['noyaux_predits']:4d}  F1={m['F1']:.2f}  score DSB={m['score_dsb']:.2f}")

    table = pd.DataFrame(lignes)
    table.to_csv(args.sortie / "metriques.csv", index=False)
    erreur_rel = (table["erreur_comptage"] / table["noyaux_reels"]).mean()
    accuracy_objet = table["comptage_exact"].mean()
    print("\nMoyennes sur", len(table), "images :")
    print(f"  erreur de comptage : {table['erreur_comptage'].mean():.1f} noyaux "
          f"({100 * erreur_rel:.1f} % en moyenne)")
    print(f"  accuracy (comptage exact) : {accuracy_objet:.3f}")
    for col in ("precision", "rappel", "F1", "iou_moyen", "score_dsb"):
        print(f"  {col:<18} : {table[col].mean():.3f}")
    print("Métriques enregistrées :", args.sortie / "metriques.csv")


if __name__ == "__main__":
    main()
