"""Interface Streamlit : détection et comptage des noyaux cellulaires (BBBC038).

Lancer depuis la racine du projet :  streamlit run app.py
"""
import base64
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from detection import dessiner_resultat, detecter_noyaux, mesurer
from evaluation import charger_verite_terrain, evaluer
from preprocessing import chemin_image, charger_image, lister_echantillons

DATASET = ROOT / "dataset" / "bbbc038_samples"


# ---------------------------------------------------------------- traitement
def pipeline(image, distance_min, surface_min, taille_noyau=None):
    t0 = time.perf_counter()
    res = detecter_noyaux(image, distance_min=distance_min, surface_min=surface_min,
                          taille_noyau=taille_noyau)
    etiquettes = res["etiquettes"]
    # Contours verts + numéro de chaque noyau + total (comme coins_detected.png)
    out = dessiner_resultat(image, etiquettes)
    rows = [{"N°": m["id"], "Surface (px²)": m["surface_px"], "Diamètre (px)": m["diametre_px"],
             "Circularité": m["circularite"], "x": m["x"], "y": m["y"]} for m in mesurer(etiquettes)]
    return {"gray": res["contraste"], "tophat": res["binaire"], "binary": res["masque"],
            "rehausse": res["rehausse"], "inversee": res["inversee"],
            "cleaned": (res["distance"] / max(res["distance"].max(), 1) * 255).astype(np.uint8),
            "etiquettes": etiquettes, "resultat": out, "table": pd.DataFrame(rows),
            "ms": (time.perf_counter() - t0) * 1000}


def to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


def b64(img):
    return base64.b64encode(cv2.imencode(".png", img)[1]).decode()


# ---------------------------------------------------------------- style
st.set_page_config(page_title="VisionCount", page_icon="◉", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;800&display=swap');
html, body, .stApp, .stMarkdown, button, input {font-family: 'Inter', sans-serif !important;}
.stApp {background: radial-gradient(1200px 600px at 10% -10%, #1e1b4b 0%, transparent 60%),
                     radial-gradient(900px 500px at 110% 10%, #083344 0%, transparent 55%), #0b0d12;}
.block-container {padding-top: 3.5rem !important; max-width: 1250px;}
header[data-testid="stHeader"] {background: transparent;}
.hero {display:flex; justify-content:space-between; align-items:center; gap:2rem;
       background: linear-gradient(135deg, rgba(79,70,229,.35), rgba(8,145,178,.25));
       border:1px solid rgba(255,255,255,.1); border-radius:22px; padding:1.8rem 2.2rem; margin-bottom:1.6rem;}
.hero .logo {font-weight:800; font-size:.95rem; color:#c7d2fe; letter-spacing:.08em; text-transform:uppercase;}
.hero h1 {font-size:2.4rem !important; font-weight:800 !important; color:#fff !important;
          letter-spacing:-.03em; line-height:1.15 !important; margin:.4rem 0 .5rem !important; padding:0 !important;}
.hero h1 span {background: linear-gradient(90deg,#a5b4fc,#22d3ee); -webkit-background-clip:text; color:transparent;}
.hero p {color:#cbd5e1 !important; margin:0 !important; font-size:1rem !important;}
.label {color:#64748b; font-size:.72rem; text-transform:uppercase; letter-spacing:.12em; font-weight:600; margin-bottom:.5rem;}
.kpis {display:grid; grid-template-columns: repeat(4,1fr); gap: .9rem; margin: 1.4rem 0 1rem;}
.kpi {background: rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.08); border-radius:16px; padding:1rem 1.2rem;}
.kpi .v {font-size:1.9rem; font-weight:800; color:#fff;}
.kpi .k {color:#94a3b8; font-size:.8rem;}
.kpi.main {background: linear-gradient(135deg,#4f46e5,#0891b2); border:none;}
.kpi.main .k {color:#e0e7ff;}
.cmp {position:relative; border-radius:16px; overflow:hidden; border:1px solid rgba(255,255,255,.08);}
.cmp img {display:block; width:100%;}
.cmp .top {position:absolute; inset:0; overflow:hidden; border-right:2px solid #22d3ee;}
.cmp .top img {max-width:none;}
.empty {text-align:center; padding:3.5rem 1rem; color:#64748b; border:1.5px dashed rgba(255,255,255,.12); border-radius:18px; margin-top:1.4rem;}
.empty b {display:block; color:#e2e8f0; font-size:1.2rem; margin-bottom:.4rem;}
.stButton button {border-radius:12px !important; height:3rem; font-weight:600 !important; border:none !important;
   background: linear-gradient(90deg,#6366f1,#06b6d4) !important; color:white !important;}
.stButton button:disabled {background:#1e293b !important; color:#475569 !important;}
.stTabs [data-baseweb="tab-list"] {gap:.4rem;}
.stTabs [data-baseweb="tab"] {background:rgba(255,255,255,.04); border-radius:10px; padding:.4rem 1rem;}
.stTabs [aria-selected="true"] {background:rgba(99,102,241,.25);}
[data-testid="stFileUploaderDropzone"] {background: rgba(255,255,255,.03); border-radius:14px;}
</style>
<div class="hero">
  <div>
    <div class="logo">◉ VisionCount</div>
    <h1>Détectez et comptez<br><span>les noyaux cellulaires.</span></h1>
    <p>Dataset BBBC038 (Data Science Bowl 2018) : prétraitement, morphologie et watershed.</p>
  </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- contrôles
exemples = {e.name[:12]: e for e in lister_echantillons(DATASET)} if DATASET.exists() else {}
c1, c2, c3 = st.columns([1.3, 1.3, 1], gap="large")
with c1:
    st.markdown('<div class="label">Image source</div>', unsafe_allow_html=True)
    fichier = st.file_uploader("image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
                               label_visibility="collapsed")
    use_demo = fichier is None and bool(exemples) and st.toggle("Utiliser une image du dataset")
    choix = st.selectbox("Échantillon", list(exemples), label_visibility="collapsed") if use_demo else None
with c2:
    st.markdown('<div class="label">Réglages</div>', unsafe_allow_html=True)
    background_size = st.slider("Distance min. entre centres (px)", 2, 20, 6,
                                help="À peu près le rayon du plus petit noyau")
    min_area = st.slider("Surface minimale (px²)", 5, 300, 15, step=5,
                         help="Les objets plus petits sont ignorés")
    taille_noyau = st.slider("Taille d'un noyau, images fond clair (px, 0 = auto)", 0, 80, 0,
                             help="Un peu plus que le diamètre d'un noyau. Utilisé seulement "
                                  "quand le fond est clair (noyaux sombres dans des cellules grises).")
with c3:
    st.markdown('<div class="label">Action</div>', unsafe_allow_html=True)
    lancer = st.button("Lancer la détection  →", use_container_width=True,
                       disabled=fichier is None and not use_demo)

image, nom = None, None
if fichier is not None:
    image = cv2.imdecode(np.frombuffer(fichier.getvalue(), np.uint8), cv2.IMREAD_UNCHANGED)
    if image is not None and image.ndim == 3 and image.shape[2] == 4:
        image = image[:, :, :3]
    nom = fichier.name
elif use_demo:
    image, nom = charger_image(chemin_image(exemples[choix])), choix

# ---------------------------------------------------------------- résultats
if image is None:
    st.markdown('<div class="empty"><b>Aucune image</b>Déposez une image ou activez '
                'l\'image d\'exemple pour commencer.</div>', unsafe_allow_html=True)
    st.stop()

if image.ndim == 2:
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
cle = (nom, background_size, min_area, taille_noyau)
if lancer:
    with st.spinner("Analyse en cours…"):
        st.session_state["res"], st.session_state["cle"] = pipeline(image, background_size, min_area, taille_noyau or None), cle
res = st.session_state.get("res") if st.session_state.get("cle", (None,))[0] == nom else None

if res is None:
    _, mid, _ = st.columns([1, 2, 1])
    mid.image(to_rgb(image), caption=f"{nom} · prête à être analysée", use_container_width=True)
    st.stop()

t = res["table"]
moy = f'{t["Diamètre (px)"].mean():.0f}' if len(t) else "–"
circ = f'{t["Circularité"].mean():.2f}' if len(t) else "–"
st.markdown(f"""
<div class="kpis">
  <div class="kpi main"><div class="v">{len(t)}</div><div class="k">noyaux détectés</div></div>
  <div class="kpi"><div class="v">{moy}<small style="font-size:.9rem;color:#64748b"> px</small></div><div class="k">diamètre moyen</div></div>
  <div class="kpi"><div class="v">{circ}</div><div class="k">circularité moyenne</div></div>
  <div class="kpi"><div class="v">{res["ms"]:.0f}<small style="font-size:.9rem;color:#64748b"> ms</small></div><div class="k">temps de traitement</div></div>
</div>""", unsafe_allow_html=True)
if st.session_state.get("cle") != cle:
    st.caption("⚠️ Les réglages ont changé : relancez la détection pour mettre à jour.")

if use_demo and choix:
    m = evaluer(charger_verite_terrain(exemples[choix]), res["etiquettes"])
    st.caption(f"Vérité terrain : {m['noyaux_reels']} noyaux · erreur de comptage {m['erreur_comptage']} · "
               f"précision {m['precision']:.2f} · rappel {m['rappel']:.2f} · F1 {m['F1']:.2f} · "
               f"score DSB {m['score_dsb']:.2f}")

t1, t2, t3 = st.tabs(["Résultat", "Avant / Après", "Étapes"])
with t1:
    g, d = st.columns([1, 1], gap="medium")
    g.image(to_rgb(image), caption="Original", use_container_width=True)
    d.image(to_rgb(res["resultat"]), caption="Détection", use_container_width=True)
with t2:
    _, mid, _ = st.columns([1, 3, 1])
    with mid:
        pos = st.slider("Comparer", 1, 100, 50, label_visibility="collapsed")
        st.markdown(f"""<div class="cmp"><img src="data:image/png;base64,{b64(res['resultat'])}">
        <div class="top" style="width:{pos}%"><img style="width:{100 * 100 / pos:.2f}%"
        src="data:image/png;base64,{b64(image)}"></div></div>""", unsafe_allow_html=True)
with t3:
    etapes = [(res["gray"], "1. Gris (normalisé)")]
    if res["inversee"]:
        etapes.append((res["rehausse"], "1b. Noyaux rehaussés (fond clair)"))
    etapes += [(res["tophat"], "2. Otsu"), (res["binary"], "3. Morphologie"),
               (res["cleaned"], "4. Distance")]
    cols = st.columns(len(etapes))
    for col, (img, cap) in zip(cols, etapes):
        col.image(img, caption=cap, use_container_width=True)

st.write("")
_, dl, _ = st.columns([1, 1, 1])
dl.download_button("⬇ Télécharger l'image annotée", cv2.imencode(".png", res["resultat"])[1].tobytes(),
                   "resultat.png", "image/png", use_container_width=True)
