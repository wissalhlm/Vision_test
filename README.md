# Détection et comptage de noyaux cellulaires (BBBC038)

## Description du projet

Ce projet détecte, sépare et compte les **noyaux cellulaires** dans des images de microscopie,
avec des techniques classiques de vision par ordinateur (Python, OpenCV, scikit-image),
sans apprentissage profond.

Le résultat est comparé aux **masques de vérité terrain** du dataset pour mesurer la qualité
de la détection (erreur de comptage, précision, rappel, F1, score officiel du Data Science Bowl).

## Dataset : Data Science Bowl 2018 / BBBC038

- **Source** : Broad Bioimage Benchmark Collection, [BBBC038v1](https://bbbc.broadinstitute.org/BBBC038),
  aussi disponible sur [Kaggle](https://www.kaggle.com/c/data-science-bowl-2018/data).
- **Contenu** : environ 670 images d'entraînement annotées (`stage1_train`), très variées :
  fluorescence sur fond noir, fond clair, coloration H&E, tailles de 256×256 à 1040×1388.
- **Annotations** : un masque binaire PNG **par noyau**.
- **Licence** : CC0 (domaine public).
- **Référence** : Caicedo et al., *Nucleus segmentation across imaging experiments: the 2018 Data Science Bowl*,
  Nature Methods 16, 1247–1253 (2019).

Organisation d'un échantillon :

```text
<id>/
├── images/<id>.png          image à analyser (RGBA)
└── masks/<id_masque>.png    un masque binaire par noyau
```

### Installer le dataset complet

1. Télécharger `stage1_train.zip` depuis la page Kaggle (onglet *Data*) ou depuis la page BBBC038.
2. Le décompresser dans `dataset/stage1_train/` (ce dossier est ignoré par Git).

### Échantillons fournis

`dataset/bbbc038_samples/` contient 4 images réelles du dataset avec leurs masques (1,6 Mo),
pour tester le projet sans tout télécharger. Elles proviennent du sous-ensemble fluorescence de BBBC038
redistribué par le projet StarDist, remis au format Kaggle ci-dessus.

## Répartition du travail

| Partie | Responsable | Code | Notebook |
|---|---|---|---|
| 1. Prétraitement | **Wissal** | `src/preprocessing.py` | `notebooks/1_Pretraitement_Wissal.ipynb` |
| 2. Morphologie | **Hajar** | `src/morphology.py` | `notebooks/2_Morphologie_Hajar.ipynb` |
| 3. Détection, comptage et évaluation | **Samia** | `src/detection.py`, `src/evaluation.py` | `notebooks/3_Detection_Evaluation_Samia.ipynb` |

### Partie 1 : Prétraitement (Wissal)

1. Chargement des images (PNG RGBA, TIFF, 16 bits ramené à 8 bits).
2. Conversion en niveaux de gris.
3. Étirement du contraste entre les percentiles 1 et 99,8 (les images de fluorescence sont très sombres).
4. Normalisation de la polarité : si le fond est clair, l'image est inversée pour avoir toujours
   des noyaux clairs sur fond sombre.
5. Flou gaussien 3×3.
6. Seuillage global et seuillage d'Otsu (Otsu retenu, car le seuil s'adapte à chaque image).
7. Images fond clair (cellules entières grises, noyaux sombres) : un Otsu global sépare les
   cellules du fond au lieu des noyaux. On rehausse les noyaux par rapport au cytoplasme voisin
   avec une fermeture morphologique (`(fermeture − image) / fermeture`), puis on applique Otsu
   uniquement à l'intérieur des cellules. Les objets non compacts (plis, bords de cellules) et
   les débris trop petits sont ensuite écartés par un filtre de forme.

### Partie 2 : Morphologie (Hajar)

1. Érosion, dilatation, ouverture et fermeture avec un élément structurant elliptique.
2. Nettoyage du masque : ouverture, remplissage des trous, suppression des objets de moins de 15 px.
3. Carte de distance et marqueurs (maxima locaux, un par noyau) pour préparer la séparation des noyaux collés.

### Partie 3 : Détection, comptage et évaluation (Samia)

1. Séparation des noyaux collés par **watershed** guidé par les marqueurs.
2. Filtrage par surface, comptage et mesures (surface, diamètre, circularité).
3. Dessin des contours numérotés.
4. Évaluation contre la vérité terrain :
   - erreur de comptage `|prédits − réels|` ;
   - précision, rappel et F1 (un noyau est correct si son IoU avec un noyau réel dépasse 0,5) ;
   - **score DSB** : moyenne de TP / (TP + FP + FN) pour des seuils d'IoU de 0,50 à 0,95.

## Résultats

Sur **447 images** du sous-ensemble fluorescence de `stage1_train` (paramètres par défaut) :

| Métrique | Valeur |
|---|---|
| Erreur de comptage moyenne | 4,8 noyaux (10,4 % en moyenne) |
| Précision (IoU 0,5) | 0,87 |
| Rappel (IoU 0,5) | 0,82 |
| F1 (IoU 0,5) | 0,84 |
| Score DSB (IoU 0,50 à 0,95) | 0,51 |

Le watershed améliore nettement le comptage : sans séparation, l'erreur de comptage passe d'environ 11 % à 19 %
sur les 50 images de test du même sous-ensemble.

**Limites** : noyaux peu lumineux dans les images bruitées (manqués), amas très denses (sous-segmentés),
images colorées H&E (plus difficiles avec un seuil global). Ces résultats n'ont pas été mesurés
sur les images H&E et fond clair du dataset complet.

## Structure du projet

```text
Vision_Artificielle_Project/
├── app.py                     interface Streamlit
├── run_pipeline.py            pipeline + évaluation sur un dossier entier
├── dataset/
│   ├── bbbc038_samples/       4 échantillons fournis
│   └── stage1_train/          dataset complet (à télécharger, ignoré par Git)
├── notebooks/
│   ├── 1_Pretraitement_Wissal.ipynb
│   ├── 2_Morphologie_Hajar.ipynb
│   └── 3_Detection_Evaluation_Samia.ipynb
├── src/
│   ├── preprocessing.py       Wissal
│   ├── morphology.py          Hajar
│   ├── detection.py           Samia
│   ├── evaluation.py          Samia
│   └── comparaison_cellpose.py  comparaison avec Cellpose (optionnel)
├── results/                   sorties générées
├── archive_pieces/            ancienne version du projet (détection de pièces de monnaie)
├── requirements.txt
├── requirements-cellpose.txt  dépendances optionnelles (Cellpose + PyTorch)
└── README.md
```

## Installation

```bash
git clone https://github.com/wissalhlm/Vision_Artificielle_Project.git
cd Vision_Artificielle_Project
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows (sous Linux / macOS : source .venv/bin/activate)
pip install -r requirements.txt
```

## Exécution

Pipeline complet et évaluation (depuis la racine du projet) :

```bash
python run_pipeline.py                                          # 4 échantillons fournis
python run_pipeline.py --dataset dataset/stage1_train --limite 100
```

Sorties : `results/metriques.csv` (une ligne par image) et `results/apercus/` (image | masque | détection | vérité terrain).

Chaque partie peut aussi être lancée seule :

```bash
python src/preprocessing.py      # -> results/binaire_otsu.png
python src/morphology.py         # -> results/masque_morphologie.png
python src/detection.py          # -> results/noyaux_detectes.png
python src/evaluation.py         # métriques par image
```

Interface graphique :

```bash
streamlit run app.py
```

Notebooks : `jupyter notebook`, puis ouvrir les notebooks de `notebooks/` dans l'ordre 1, 2, 3.

## Comparaison avec Cellpose (optionnel)

`src/comparaison_cellpose.py` compare le pipeline classique avec **Cellpose**, un réseau de neurones
pré-entraîné pour segmenter les noyaux (modèle `nuclei`, utilisé tel quel, sans entraînement).
Les deux méthodes sont lancées sur les mêmes images et évaluées avec les fonctions de `src/evaluation.py`.

Installation (lourde : installe PyTorch, environ 200 Mo en version CPU ; pas besoin de GPU) :

```bash
pip install -r requirements-cellpose.txt
```

Le premier lancement télécharge les poids du modèle depuis cellpose.org (dans `~/.cellpose/models`).
On reste sur Cellpose 3 (`cellpose<4`), car Cellpose 4 a remplacé le modèle `nuclei` par le modèle
généraliste `cpsam`, beaucoup plus lent sans GPU. Le script fonctionne aussi avec Cellpose 4 et utilise alors `cpsam`.

Exécution (depuis la racine du projet) :

```bash
python src/comparaison_cellpose.py                                       # 4 échantillons fournis
python src/comparaison_cellpose.py --dataset dataset/stage1_train --n 100 --apercus
```

Options utiles : `--n` (nombre d'images, 50 par défaut, tirées au hasard avec `--graine 0`),
`--premieres` (prendre les n premières), `--diametre` (diamètre des noyaux en pixels, 0 = estimé
par Cellpose), `--gpu`. Comptez quelques secondes par image pour Cellpose sur CPU.

Sorties dans `results/comparaison_cellpose/` :

- `comparaison_par_image.csv` : une ligne par image et par méthode (type d'image, métriques, temps) ;
- `comparaison_resume.csv` : moyennes par méthode, globalement et par type d'image
  (fluorescence, fond clair, histologie H&E, détectés automatiquement) ;
- `apercus/` (option `--apercus`) : image | classique (vert) | Cellpose (jaune) | vérité terrain (magenta).

Pour Cellpose, les images couleur ou RGBA sont converties en niveaux de gris, puis inversées si le fond est clair,
pour avoir des noyaux clairs sur fond sombre comme dans ses images d'entraînement.
