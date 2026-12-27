# Guide de l'équipe : projet BBBC038 (noyaux cellulaires)

Objectif : détecter et compter automatiquement les noyaux cellulaires dans les images du dataset
**Data Science Bowl 2018 (BBBC038)**, puis comparer le résultat aux masques de vérité terrain.

Le pipeline est découpé en 3 parties, une par personne. Chaque partie a **son fichier de code** dans `src/`
et **son notebook** dans `notebooks/`. Chaque partie utilise la sortie de la précédente :

```text
image  ──>  [1. Prétraitement : Wissal]  ──>  masque binaire
       ──>  [2. Morphologie : Hajar]     ──>  masque propre + marqueurs
       ──>  [3. Détection : Samia]       ──>  noyaux séparés, comptés et évalués
```

---

## Étapes communes (tout le monde)

1. **Décompresser** le zip et ouvrir un terminal dans le dossier du projet.
2. **Créer l'environnement Python** :
   ```bash
   python -m venv .venv
   .venv\Scripts\Activate.ps1          # Windows
   source .venv/bin/activate           # Linux / macOS
   pip install -r requirements.txt
   ```
3. **Vérifier que tout marche** avec les 4 images fournies :
   ```bash
   python run_pipeline.py
   ```
   Vous devez voir les métriques s'afficher et un fichier `results/metriques.csv`.
4. **(Optionnel) Télécharger le dataset complet** : `stage1_train.zip` sur Kaggle
   (https://www.kaggle.com/c/data-science-bowl-2018/data) ou sur https://bbbc.broadinstitute.org/BBBC038.
   Le décompresser dans `dataset/stage1_train/`, puis :
   ```bash
   python run_pipeline.py --dataset dataset/stage1_train --limite 100
   ```
5. **Règle d'équipe** : chacun ne modifie que **ses propres fichiers**. Si vous changez le nom ou les
   paramètres d'une fonction utilisée par une autre partie, prévenez la personne concernée.

---

## Wissal : Partie 1, Prétraitement

**Fichiers** : `src/preprocessing.py`, `notebooks/1_Pretraitement_Wissal.ipynb`

**Rôle** : transformer chaque image brute en un **masque binaire** (noyaux en blanc, fond en noir).

**Étapes à suivre**
1. Lire et comprendre `src/preprocessing.py`. Les fonctions sont, dans l'ordre :
   `charger_image` → `convertir_en_gris` → `etirer_contraste` → `normaliser_polarite` →
   `appliquer_flou_gaussien` → `seuillage_otsu`. La fonction `pretraiter()` les enchaîne.
2. Ouvrir et exécuter le notebook `1_Pretraitement_Wissal.ipynb`.
3. Tester : `python src/preprocessing.py`, qui produit `results/binaire_otsu.png`.
4. Expliquer dans le rapport :
   - pourquoi on étire le contraste (images de fluorescence très sombres) ;
   - pourquoi on inverse les images à fond clair (pour que tous les noyaux soient clairs) ;
   - la comparaison seuillage global / Otsu, et pourquoi Otsu est retenu.
5. Pistes d'amélioration possibles : CLAHE, seuillage adaptatif pour les images H&E.

**Sortie transmise à Hajar** : le masque binaire (`pretraiter(image)["binaire"]`).

---

## Hajar : Partie 2, Morphologie

**Fichiers** : `src/morphology.py`, `notebooks/2_Morphologie_Hajar.ipynb`

**Rôle** : **nettoyer** le masque binaire et **préparer la séparation** des noyaux qui se touchent.

**Étapes à suivre**
1. Lire et comprendre `src/morphology.py` :
   - opérations de base : `erosion`, `dilatation`, `ouverture`, `fermeture` (élément elliptique) ;
   - `nettoyer_masque` = ouverture + `remplir_trous` + `supprimer_petits_objets` ;
   - `trouver_marqueurs` : carte de distance et un maximum local par noyau.
2. Ouvrir et exécuter le notebook `2_Morphologie_Hajar.ipynb`.
3. Tester : `python src/morphology.py`, qui produit `results/masque_morphologie.png`.
4. Expliquer dans le rapport :
   - l'effet de chaque opération (montrer les images avant / après du notebook) ;
   - le rôle de la carte de distance et des marqueurs ;
   - l'effet du paramètre `distance_min` (6 px par défaut).
5. Piste d'amélioration : adapter `distance_min` à la taille moyenne des noyaux de chaque image.

**Sortie transmise à Samia** : le masque propre, la carte de distance et les marqueurs.

---

## Samia : Partie 3, Détection, comptage et évaluation

**Fichiers** : `src/detection.py`, `src/evaluation.py`, `notebooks/3_Detection_Evaluation_Samia.ipynb`,
et le script global `run_pipeline.py`

**Rôle** : **séparer, compter et mesurer** les noyaux, puis **évaluer** le résultat contre la vérité terrain.

**Étapes à suivre**
1. Lire et comprendre `src/detection.py` :
   `separer_noyaux` (watershed) → `filtrer_par_surface` → `compter` / `mesurer` → `dessiner_resultat`.
   La fonction `detecter_noyaux()` enchaîne les 3 parties du projet.
2. Lire et comprendre `src/evaluation.py` : `charger_verite_terrain`, `matrice_iou`, `evaluer`.
3. Ouvrir et exécuter le notebook `3_Detection_Evaluation_Samia.ipynb`.
4. Tester : `python src/detection.py`, puis `python src/evaluation.py`, puis `python run_pipeline.py`.
5. Expliquer dans le rapport :
   - la comparaison sans séparation / avec watershed (erreur de comptage 19 % → 11 %) ;
   - les métriques : erreur de comptage, précision, rappel, F1 à IoU 0,5, score DSB ;
   - les résultats obtenus et les cas d'échec (images bruitées, amas denses, images H&E).

**Résultats de référence** (447 images, sous-ensemble fluorescence) : F1 = 0,84,
erreur de comptage ≈ 10 %, score DSB = 0,51.

---

## Intégration et présentation (toute l'équipe)

1. Lancer l'interface : `streamlit run app.py`, activer « Utiliser une image du dataset », choisir un
   échantillon et cliquer sur « Lancer la détection ». Les métriques contre la vérité terrain s'affichent.
2. Utiliser les images de `results/apercus/` (image | masque | détection | vérité terrain) pour les slides.
3. Le `README.md` décrit le projet complet ; l'ancienne version (pièces de monnaie) est dans `archive_pieces/`.

## Calendrier conseillé

| Étape | Qui | Quand |
|---|---|---|
| Installation et test `run_pipeline.py` | Tous | Jour 1 |
| Comprendre et commenter sa partie, exécuter son notebook | Chacun | Jours 1-2 |
| Tester sur le dataset complet, noter les résultats | Samia | Jour 3 |
| Rédiger sa section du rapport | Chacun | Jours 3-4 |
| Démo Streamlit et slides | Tous | Jour 5 |
