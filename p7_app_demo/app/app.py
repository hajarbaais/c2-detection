"""P7 - Tableau de bord Streamlit de la démo C2 (Aicha, Sprint 3).

Dépôt d'un PCAP -> tableau des sessions (alertes en rouge) -> détail + graphe SHAP -> chronomètre.

Lancement (depuis la racine du dépôt) :
    streamlit run p7_app_demo/app/app.py

Trois sources de données :
  - « Déposer un PCAP »   : C2Pipeline.run_pcap()            (attend extract/sessionize de P7.1)
  - « Sorties P2 »        : C2Pipeline.run_from_p2_output()  (données + modèles du Drive)
  - « Démo »              : données simulées, aucune dépendance (développement, secours en soutenance)
"""
from __future__ import annotations

import html
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
REPO = APP_DIR.parents[1]
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(REPO / "p7_app_demo"))

import dashboard_lib as lib  # noqa: E402

UPLOAD_DIR = Path(tempfile.gettempdir()) / "c2-uploads"
C2_COLOR, NORMAL_COLOR, ONCE_COLOR = "#d33a3a", "#2563eb", "#94a3b8"
SEVERITY_COLORS = {"high": "#d33a3a", "medium": "#d9821f", "low": "#2e9e5b"}
SCORE_NAMES = {"iforest_score": "Score Isolation Forest", "ae_score": "Score autoencodeur",
               "lstm_score": "Score LSTM", "transformer_score": "Score Transformer", "final_score": "Score final"}

st.set_page_config(page_title="Détection C2", layout="wide")

# ---------------------------------------------------------------- style
# Thème « console SOC » : fond bleu nuit, accent cyan, rouge = C2. Le thème Streamlit sombre est fixé dans
# .streamlit/config.toml (racine du dépôt) ; ce CSS l'habille. Animations coupées si l'utilisateur
# préfère réduire les mouvements.
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
  :root {
    --bg: #f4f6f8; --panel: #ffffff; --panel-2: #eef2f6; --line: #dce2e9;
    --text: #18212f; --muted: #5b6878; --accent: #2563eb; --accent-2: #2563eb;
    --c2: #d33a3a; --ok: #2e9e5b; --warn: #c98a2b; --info: #2563eb;
    --shadow: 0 1px 2px rgba(16,24,40,.06), 0 1px 3px rgba(16,24,40,.04);
  }
  html, body, .stApp, .stMarkdown, button, input, textarea {font-family: 'Inter', system-ui, sans-serif;}
  .stApp {background: var(--bg); color: var(--text);}
  /* les conteneurs internes de Streamlit sont rendus TRANSPARENTS pour laisser voir le fond anime
     (sinon un calque opaque masque l'animation selon la version de Streamlit) */
  [data-testid="stAppViewContainer"], [data-testid="stMain"], section.main,
  [data-testid="stMainBlockContainer"] {background: transparent !important;}
  /* fond anime : halos bleus qui derivent derriere tout le contenu (gradients deja doux, SANS blur
     anime qui serait tres couteux) ; on anime seulement transform -> compose par le GPU, fluide */
  .stApp::before {content: ""; position: fixed; inset: -25%; z-index: 0; pointer-events: none;
    will-change: transform;
    background:
      radial-gradient(44% 44% at 16% 18%, rgba(37,99,235,.28), transparent 60%),
      radial-gradient(46% 46% at 84% 26%, rgba(99,102,241,.24), transparent 60%),
      radial-gradient(42% 42% at 60% 94%, rgba(37,99,235,.20), transparent 60%);
    animation: c2-drift 18s ease-in-out infinite alternate;}
  /* 2e couche : grille de points bleus STATIQUE (texture "cyber") ; pas d'animation -> cout nul */
  .stApp::after {content: ""; position: fixed; inset: 0; z-index: 0; pointer-events: none; opacity: .55;
    background-image: radial-gradient(rgba(37,99,235,.13) 1px, transparent 1.5px); background-size: 30px 30px;}
  /* 3e couche VISIBLE : faisceau bleu qui balaie l'ecran ; anime via transform (GPU), sans blur */
  .c2-scan {position: fixed; inset: 0; z-index: 0; pointer-events: none; overflow: hidden;}
  .c2-scan::before {content: ""; position: absolute; top: -60%; left: 0; width: 22%; height: 220%;
    background: linear-gradient(90deg, transparent, rgba(37,99,235,.26), rgba(99,102,241,.20), transparent);
    will-change: transform; animation: c2-scan-move 8s ease-in-out infinite;}
  .block-container {position: relative; z-index: 1;
    animation: c2-fade .4s ease both; padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1440px;}
  @keyframes c2-fade {from {opacity: 0; transform: translateY(5px);} to {opacity: 1; transform: none;}}
  #MainMenu, footer {visibility: hidden;}
  header[data-testid="stHeader"] {background: transparent;}

  /* ---------- barre latérale */
  section[data-testid="stSidebar"] {background: var(--panel); border-right: 1px solid var(--line);}
  .c2-brand {display: flex; align-items: center; gap: .7rem; margin: .2rem 0 1rem 0;}
  .c2-brand .logo {width: 38px; height: 38px; border-radius: 9px; display: grid; place-items: center;
    font-size: .78rem; font-weight: 800; color: #fff; background: var(--accent);}
  .c2-brand .name {font-weight: 800; letter-spacing: .01em; font-size: 1.05rem; line-height: 1.1;}
  .c2-brand .tag {font-size: .7rem; color: var(--muted); text-transform: uppercase; letter-spacing: .1em;}
  .c2-legend {font-size: .84rem; line-height: 1.9; color: var(--muted);}
  .c2-legend b {color: var(--text);}
  .c2-dot {display: inline-block; width: .6rem; height: .6rem; border-radius: 50%; margin-right: .45rem;
    vertical-align: middle;}

  /* ---------- en-tête */
  .c2-hero {position: relative; padding: 1rem 1.2rem; margin-bottom: 1.1rem; border-radius: 12px;
    border: 1px solid var(--line); background: var(--panel); box-shadow: var(--shadow);}
  .c2-hero h1 {font-size: 1.55rem; font-weight: 700; margin: .2rem 0 .25rem 0; padding: 0; letter-spacing: -.01em;}
  .c2-hero h1 .grad {color: var(--accent);}
  .c2-hero p {margin: 0; color: var(--muted);}
  .c2-eyebrow {font-size: .72rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: var(--muted);}
  .c2-live {display: inline-block; width: .5rem; height: .5rem; border-radius: 50%; background: var(--ok);
    margin-right: .5rem; vertical-align: middle; animation: c2-ping 1.8s infinite;}
  .cursor, .c2-radar {display: none;}
  .c2-chip {display: inline-block; padding: .2rem .65rem; margin: .7rem .4rem 0 0; border-radius: 999px;
    font-size: .76rem; font-weight: 600; border: 1px solid var(--line); background: var(--panel-2); color: var(--muted);}
  .c2-chip.warn {background: rgba(201,138,43,.10); border-color: rgba(201,138,43,.4); color: var(--warn);}

  /* ---------- cartes de chiffres clés */
  /* les 4 cartes du haut : meme hauteur (flex vertical + hauteur minimale commune) */
  div[data-testid="stHorizontalBlock"] {align-items: stretch;}
  .c2-card {position: relative; overflow: hidden; padding: .95rem 1.1rem; height: 100%; min-height: 136px;
    display: flex; flex-direction: column; --k: var(--accent); border-radius: 12px;
    border: 1px solid var(--line); border-top: 3px solid var(--k); background: var(--panel); box-shadow: var(--shadow);
    transition: transform .2s ease, box-shadow .2s ease; animation: c2-rise .5s ease both;}
  /* relief au survol : la carte se souleve legerement */
  .c2-card:hover {transform: translateY(-3px); box-shadow: 0 8px 22px rgba(16,24,40,.12);}
  /* reflet lumineux qui balaie la carte UNE fois a l'apparition (effet premium, discret) */
  .c2-card::after {content: ""; position: absolute; top: 0; left: -75%; width: 50%; height: 100%;
    background: linear-gradient(115deg, transparent, rgba(255,255,255,.5), transparent);
    transform: skewX(-18deg); animation: c2-sheen 1.3s ease .25s both; pointer-events: none;}
  .c2-card.alert, .c2-card.bad {--k: var(--c2);}
  .c2-card.good {--k: var(--ok);}
  .c2-card.info {--k: var(--accent);}
  .c2-card .head {display: flex; align-items: center; justify-content: space-between;}
  .c2-card .label {font-size: .72rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; color: var(--muted);}
  .c2-card .icon {display: none;}
  .c2-card .value {font-family: 'JetBrains Mono', ui-monospace, monospace; font-size: 1.9rem; font-weight: 700;
    line-height: 1.1; margin-top: .35rem; color: var(--text);}
  .c2-card.alert .value {color: var(--c2);}
  .c2-card.good .value {color: var(--ok);}
  .c2-card .sub {font-size: .76rem; color: var(--muted); margin-top: .3rem;}
  .c2-bar {height: 5px; border-radius: 99px; background: var(--panel-2); margin-top: auto; overflow: hidden;}
  .c2-bar span {display: block; height: 100%; border-radius: 99px; background: var(--k);}

  /* ---------- onglets */
  .stTabs [data-baseweb="tab-list"] {gap: .2rem; background: transparent; padding: 0; border-bottom: 1px solid var(--line);
    width: 100%;}
  .stTabs [data-baseweb="tab"] {height: 2.4rem; padding: 0 1rem; font-weight: 600; color: var(--muted);}
  .stTabs [aria-selected="true"] {color: var(--accent); border-bottom: 2px solid var(--accent);}
  .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none;}

  /* ---------- détail */
  .c2-section {display: flex; align-items: center; gap: .5rem; font-size: .98rem; font-weight: 700;
    margin: .7rem 0 .6rem 0; color: var(--text);}
  .c2-section::before {content: ""; width: 4px; height: 1.05rem; border-radius: 3px; background: var(--accent);}
  .c2-verdict {display: flex; align-items: center; gap: .8rem; padding: .85rem 1rem; margin-bottom: .9rem;
    font-size: 1rem; border-radius: 10px; border: 1px solid var(--line);}
  .c2-verdict .ring {flex: none; width: 11px; height: 11px; border-radius: 50%;}
  .c2-verdict.alert {background: rgba(211,58,58,.07); border-color: rgba(211,58,58,.3); border-left: 3px solid var(--c2);}
  .c2-verdict.alert .ring {background: var(--c2); animation: c2-pulse-red 2s ease-out infinite;}
  .c2-verdict.normal {background: rgba(46,158,91,.07); border-color: rgba(46,158,91,.3); border-left: 3px solid var(--ok);}
  .c2-verdict.normal .ring {background: var(--ok);}
  .c2-facts {display: grid; grid-template-columns: max-content 1fr; font-size: .86rem;
    border: 1px solid var(--line); border-radius: 10px; overflow: hidden; background: var(--panel); box-shadow: var(--shadow);}
  .c2-facts .k, .c2-facts .v {padding: .45rem .8rem; border-bottom: 1px solid var(--line);}
  .c2-facts .k {color: var(--muted);}
  .c2-facts .v {font-family: 'JetBrains Mono', ui-monospace, monospace; font-size: .82rem; word-break: break-all; color: var(--text);}
  .c2-mitre {display: inline-flex; align-items: center; gap: .4rem; margin: .25rem .4rem .25rem 0; padding: .32rem .65rem;
    border-radius: 8px; background: rgba(37,99,235,.07); border: 1px solid rgba(37,99,235,.25); font-size: .82rem;}
  .c2-mitre a {text-decoration: none; font-weight: 700; color: var(--accent);}
  .c2-sev {display: inline-block; padding: .1rem .55rem; border-radius: 999px; color: #fff;
    font-size: .7rem; font-weight: 700; margin-left: .2rem; text-transform: uppercase; letter-spacing: .04em;}
  .c2-timer {display: inline-flex; align-items: center; gap: .5rem; margin-top: .4rem; padding: .45rem .8rem;
    border-radius: 8px; font-size: .84rem; border: 1px solid var(--line); background: var(--panel);}
  .c2-empty {text-align: center; padding: 2.5rem 1rem; border: 1px dashed var(--line); border-radius: 12px;
    background: var(--panel); color: var(--muted);}
  .c2-empty b {color: var(--text);}
  div[data-testid="stDataFrame"] {border: 1px solid var(--line); border-radius: 10px; overflow: hidden; box-shadow: var(--shadow);}
  div[data-testid="stExpander"] details {border-radius: 10px; border-color: var(--line); background: var(--panel);}

  @keyframes c2-ping {0% {box-shadow: 0 0 0 0 rgba(46,158,91,.6);} 70% {box-shadow: 0 0 0 7px rgba(46,158,91,0);}
                      100% {box-shadow: 0 0 0 0 rgba(46,158,91,0);}}
  @keyframes c2-drift {
    0%   {transform: translate3d(0, 0, 0) scale(1);}
    100% {transform: translate3d(-3%, -2.5%, 0) scale(1.08);}}
  /* faisceau de scan : traverse l'ecran de gauche a droite (transform = compose par le GPU, fluide) */
  @keyframes c2-scan-move {0% {transform: rotate(16deg) translateX(-250%);}
                           100% {transform: rotate(16deg) translateX(600%);}}
  /* entree douce des cartes : leger fondu vers le haut */
  @keyframes c2-rise {from {opacity: 0; transform: translateY(10px);} to {opacity: 1; transform: none;}}
  /* reflet qui balaie la carte une fois */
  @keyframes c2-sheen {from {left: -75%;} to {left: 130%;}}
  /* halo rouge qui pulse autour de l'anneau d'alerte */
  @keyframes c2-pulse-red {0% {box-shadow: 0 0 0 0 rgba(211,58,58,.55);}
                           70% {box-shadow: 0 0 0 8px rgba(211,58,58,0);}
                           100% {box-shadow: 0 0 0 0 rgba(211,58,58,0);}}
  @media (prefers-reduced-motion: reduce) {
    .c2-live, .stApp::before, .stApp::after, .c2-scan::before, .c2-card, .c2-card::after,
    .c2-verdict.alert .ring {animation: none;}}
  @media (max-width: 700px) {.c2-hero h1 {font-size: 1.3rem;}}
</style>
""", unsafe_allow_html=True)

# calque du faisceau de scan anime (fond)
st.markdown('<div class="c2-scan"></div>', unsafe_allow_html=True)


def esc(x) -> str:
    """Échappe toute valeur venant des données avant de l'insérer dans du HTML."""
    return html.escape("" if x is None or (not isinstance(x, str) and pd.isna(x)) else str(x))


def card(label: str, value: str, sub: str = "", kind: str = "info", icon: str = "",
         progress: float | None = None) -> str:
    """Carte de chiffre clé ; `progress` (0..1) ajoute une jauge (ex. temps / objectif de 5 s)."""
    bar = ""
    if progress is not None:
        bar = f'<div class="c2-bar"><span style="width:{max(0.0, min(progress, 1.0)) * 100:.0f}%"></span></div>'
    return (f'<div class="c2-card {kind}"><div class="head"><div class="label">{label}</div>'
            f'<div class="icon">{icon}</div></div>'
            f'<div class="value">{value}</div><div class="sub">{sub}</div>{bar}</div>')


def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", " ")


# ---------------------------------------------------------------- pipeline (chargé une seule fois)
@st.cache_resource(show_spinner="Chargement des modèles…")
def get_pipeline():
    """C2Pipeline est instancié UNE fois par serveur (contrainte < 5 s : pas de rechargement des modèles)."""
    from pipeline import C2Pipeline
    # LSTM/Transformer desactives : ils ne pilotent pas le verdict (gbm + regles) et leur scoring
    # sur toutes les sessions ralentit beaucoup l'analyse. Le SHAP est couvert par gbm DNS + sidecar paire.
    pipe = C2Pipeline()
    pipe.warm_up_shap()   # import SHAP : une fois ici, pas a chaque alerte
    return pipe


def pipeline_or_error():
    try:
        return get_pipeline(), None
    except Exception as e:   # dépendance absente (sklearn, torch…), modèle manquant…
        return None, f"{type(e).__name__} : {e}"


def run_timed(fn, *args, **kwargs) -> dict:
    t0 = time.perf_counter()
    res = fn(*args, **kwargs)
    res["wall_s"] = time.perf_counter() - t0
    return res


# ---------------------------------------------------------------- barre latérale : source
st.sidebar.markdown('<div class="c2-brand"><div class="logo">C2</div><div><div class="name">C2 Sentinel</div>'
                    '<div class="tag">Détection Command &amp; Control</div></div></div>', unsafe_allow_html=True)
st.sidebar.caption("Détection de trafic Command & Control par apprentissage automatique.")
source = st.sidebar.radio("Source des données",
                          ["Déposer un PCAP", "Sorties P2 déjà calculées", "Démo (données simulées)"],
                          index=2)

if source == "Déposer un PCAP":
    up = st.sidebar.file_uploader("Capture réseau", type=["pcap", "pcapng", "cap"],
                                  help=f"{lib.MAX_UPLOAD_MB} Mo max. Le fichier est seulement lu, jamais exécuté.")
    if up is not None and st.sidebar.button("Analyser", type="primary", width="stretch"):
        pipe, err = pipeline_or_error()
        if err:
            st.sidebar.error(f"Pipeline indisponible — {err}")
        else:
            path = None
            try:
                path = lib.save_upload(up.getvalue(), UPLOAD_DIR)
                with st.spinner("Analyse de la capture…"):
                    st.session_state["res"] = run_timed(pipe.run_pcap, path, explain=False)
                    st.session_state["res_label"] = f"PCAP déposé ({up.size / 1e6:.1f} Mo)"
            except ValueError as e:
                st.sidebar.error(str(e))
            except NotImplementedError:
                st.sidebar.warning("L'analyse d'un PCAP n'est pas encore branchée dans le pipeline "
                                   "(P7.1 : extract / sessionize). Utiliser « Sorties P2 » ou « Démo ».")
            except Exception as e:
                st.sidebar.error(f"Erreur pendant l'analyse — {type(e).__name__} : {e}")
            finally:
                if path is not None:
                    path.unlink(missing_ok=True)   # rien ne reste sur le disque

elif source == "Sorties P2 déjà calculées":
    p2 = st.sidebar.text_input("Dossier output de P2", os.environ.get("C2_P2_DIR", ""),
                               help="Contient sessions_pcap.parquet (Drive de l'équipe).")
    limit = st.sidebar.number_input("Sessions (0 = toutes)", min_value=0, value=5000, step=1000)
    if st.sidebar.button("Analyser", type="primary", width="stretch"):
        if not p2 or not (Path(p2) / "sessions_pcap.parquet").exists():
            st.sidebar.error("sessions_pcap.parquet introuvable dans ce dossier.")
        else:
            pipe, err = pipeline_or_error()
            if err:
                st.sidebar.error(f"Pipeline indisponible — {err}")
            else:
                try:
                    with st.spinner("Analyse des sessions…"):
                        st.session_state["res"] = run_timed(pipe.run_from_p2_output, Path(p2),
                                                            limit=int(limit) or None, explain=False)
                        st.session_state["res_label"] = f"Sorties P2 ({Path(p2).name})"
                except Exception as e:
                    st.sidebar.error(f"Erreur pendant l'analyse — {type(e).__name__} : {e}")

else:
    n = st.sidebar.slider("Nombre de sessions simulées", 50, 2000, 300, step=50)
    if st.sidebar.button("Générer", type="primary", width="stretch") or "res" not in st.session_state:
        st.session_state["res"] = run_timed(lib.demo_result, n=n)
        st.session_state["res_label"] = "Démo (données simulées)"

st.sidebar.divider()
st.sidebar.markdown(
    '<div class="c2-legend"><b>Lecture</b><br>'
    f'<span class="c2-dot" style="background:{SEVERITY_COLORS["high"]}"></span>sévérité haute : modèle + règles d\'accord<br>'
    f'<span class="c2-dot" style="background:{SEVERITY_COLORS["medium"]}"></span>sévérité moyenne : modèle (gbm)<br>'
    f'<span class="c2-dot" style="background:{SEVERITY_COLORS["low"]}"></span>sévérité faible : règles seules<br>'
    f'<b>SHAP</b> : <span style="color:{C2_COLOR}">■</span> pousse vers C2 · '
    f'<span style="color:{NORMAL_COLOR}">■</span> vers normal</div>', unsafe_allow_html=True)
with st.sidebar.expander("Chaîne de traitement"):
    st.markdown("PCAP → **P2** sessions → **P4/P5** features → **P6** modèles "
                "(règles, Isolation Forest, autoencodeur, LSTM, Transformer) → **P7.3** alertes JSON + MITRE "
                "→ **P7.2** explications SHAP → ce tableau de bord.")

# ---------------------------------------------------------------- en-tête
res = st.session_state.get("res")
label = st.session_state.get("res_label", "")
chips = f'<span class="c2-chip">{esc(label)}</span>' if label and not (res or {}).get("simulated") else ""
if res is not None and res.get("simulated"):
    chips += '<span class="c2-chip warn">Données simulées</span>'
st.markdown(f'<div class="c2-hero">'
            f'<div class="c2-eyebrow"><span class="c2-live"></span>Moniteur de trafic — métadonnées uniquement, aucun déchiffrement</div>'
            f'<h1>Détection <span class="grad">Command &amp; Control</span></h1>'
            f'{chips}</div>', unsafe_allow_html=True)

if res is None:
    st.markdown('<div class="c2-empty"><b>Aucune analyse pour l\'instant</b><br>'
                'Choisir une source dans la barre latérale, puis cliquer sur « Analyser ».</div>',
                unsafe_allow_html=True)
    st.stop()
if res.get("simulated"):
    st.caption("Domaines fictifs (.example / .test), scores et explications inventés : "
               "sert à présenter l'interface sans les données ni les modèles.")

table = lib.sessions_table(res)
alerts = lib.alerts_by_session(res["alerts"])
timings = res["timings"]
stats = lib.summary(table)
total = float(timings.get("total", res.get("wall_s", 0.0)))
ok = lib.latency_ok(timings)
# metriques de temps INDEPENDANTES de la taille du dataset (le total depend du nombre de sessions) :
# temps moyen par session (latence unitaire) et debit (sessions traitees par seconde)
n_sess = int(stats["sessions"])
per_session_ms = (total / n_sess * 1000.0) if n_sess else 0.0
throughput = (n_sess / total) if total > 0 else 0.0

# ---------------------------------------------------------------- chiffres clés
k1, k2, k3, k4 = st.columns(4)
k1.markdown(card("Sessions analysées", fmt_int(stats["sessions"]), "connexions DNS / web", "info"),
            unsafe_allow_html=True)
k2.markdown(card("Alertes C2", fmt_int(stats["alerts"]), f"{stats['alert_pct']:.1f} % des sessions", "alert",
                 progress=stats["alert_pct"] / 100), unsafe_allow_html=True)
k3.markdown(card("Sévérité haute", fmt_int(stats["high"]),
                 f"{stats['medium']} moyenne · {stats['low']} faible", "alert"),
            unsafe_allow_html=True)
k4.markdown(card("Temps par session", f"{per_session_ms:.2f} ms",
                 f"débit {throughput:,.0f} sessions/s".replace(",", " "), "info"),
            unsafe_allow_html=True)
st.write("")

tab_inv, tab_overview, tab_perf = st.tabs(["Investigation", "Vue d'ensemble", "Performance"])

# ================================================================ onglet 1 : investigation
with tab_inv:
    f1, f2, f3 = st.columns([1, 2, 2])
    only_alerts = f1.toggle("Alertes seulement", value=False)
    types = f2.multiselect("Type", sorted(table["type"].dropna().unique()), placeholder="Tous les types")
    query = f3.text_input("Rechercher", "", placeholder="destination ou identifiant de session")

    view = table
    if only_alerts:
        view = view[view["alerte"]]
    if types:
        view = view[view["type"].isin(types)]
    if query:
        q = query.lower()
        view = view[view["destination"].fillna("").str.lower().str.contains(q, regex=False)
                    | view["session_id"].str.lower().str.contains(q, regex=False)]
    total_rows = len(view)
    MAX_ROWS = 1500   # Streamlit ne peut pas styler un tableau geant : alertes d'abord, puis plafond
    view = (view.sort_values("alerte", ascending=False, kind="stable")
            .head(MAX_ROWS).reset_index(drop=True))
    shown = view.assign(sévérité=view["sévérité"].map(lib.SEVERITY_BADGES).fillna("—"),
                        destination=view["destination"].fillna("—"),
                        **{c: view[c].map(lambda x: "—" if pd.isna(x) else f"{x:.3f}")
                           for c in lib.SCORE_COLUMNS if c in view})

    event = st.dataframe(
        shown.style.apply(lib.row_style, axis=1),
        hide_index=True, width="stretch", height=360,
        on_select="rerun", selection_mode="single-row",
        column_order=["alerte", "sévérité", "type", "destination", "détecteurs",
                      *[c for c in lib.SCORE_COLUMNS if c in shown], "session_id"],
        column_config={
            "alerte": st.column_config.CheckboxColumn("Alerte", width="small"),
            "sévérité": st.column_config.TextColumn("Sévérité", width="small"),
            "type": st.column_config.TextColumn("Type", width="small"),
            "destination": st.column_config.TextColumn("Destination", width="medium"),
            "détecteurs": st.column_config.TextColumn("Détecteurs"),
            "iforest_score": st.column_config.TextColumn("Score IF", width="small"),
            "ae_score": st.column_config.TextColumn("Score AE", width="small"),
            "lstm_score": st.column_config.TextColumn("Score LSTM", width="small"),
            "transformer_score": st.column_config.TextColumn("Score Transformer", width="small"),
            "final_score": st.column_config.TextColumn("Score final", width="small"),
            "session_id": st.column_config.TextColumn("Session"),
        },
    )
    note = (f"{fmt_int(len(view))} sur {fmt_int(total_rows)} sessions affichées (alertes d'abord, "
            f"plafond {fmt_int(MAX_ROWS)})" if total_rows > len(view) else f"{fmt_int(len(view))} session(s) affichée(s)")
    st.caption(f"{note}. Lignes rouges = alertes. Cliquer sur une ligne pour voir son détail ci-dessous. "
               "Astuce : activer « Alertes seulement » pour ne voir que les sessions signalées.")

    # ------------------------------------------------------------ détail + SHAP
    rows = event.selection.rows if event and event.selection else []
    if rows:
        selected = view.iloc[rows[0]]
    elif view["alerte"].any():
        selected = view[view["alerte"]].iloc[0]
    elif len(view):
        selected = view.iloc[0]
    else:
        st.info("Aucune session avec ces filtres.")
        st.stop()

    alert = alerts.get(selected["session_id"])
    shap_s = None   # SHAP calculé au clic (objectif < 5 s : la détection ne l'attend pas)
    if alert and not res.get("simulated") and str(selected["session_id"]) not in res.get("explained", set()):
        pipe, err = pipeline_or_error()
        if pipe is not None:
            with st.spinner("Calcul de l'explication SHAP…"):
                shap_s = pipe.explain(res, [selected["session_id"]])
            res.setdefault("shap_times", {})[str(selected["session_id"])] = shap_s
    if alert and shap_s is None:
        shap_s = res.get("shap_times", {}).get(str(selected["session_id"]))
    st.markdown('<div class="c2-section">Détail de la session</div>', unsafe_allow_html=True)
    if not rows:
        st.caption("Aucune ligne sélectionnée : affichage de la première session de la liste.")
    left, right = st.columns([2, 3], gap="large")

    with left:
        if selected["alerte"]:
            sev = selected["sévérité"] or ""
            badge = (f'<span class="c2-sev" style="background:{SEVERITY_COLORS.get(sev, "#888")}">'
                     f'{esc({"high": "haute", "medium": "moyenne", "low": "faible"}.get(sev, sev))}</span>') if sev else ""
            st.markdown(f'<div class="c2-verdict alert"><span class="ring"></span><div><b>Alerte C2</b>{badge}'
                        f'<br><small>{esc(selected["détecteurs"])}</small></div></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="c2-verdict normal"><span class="ring"></span><div><b>Session normale</b>'
                        '<br><small>aucun détecteur n\'a alerté</small></div></div>', unsafe_allow_html=True)

        facts = {"Session": selected["session_id"], "Type": selected["type"],
                 "Destination": selected["destination"] or "—", "Détecteurs": selected["détecteurs"] or "—"}
        for c, name in SCORE_NAMES.items():
            if c in selected and pd.notna(selected[c]):
                facts[name] = f"{selected[c]:.4f}"
        if alert:
            facts["IP source (hachée)"] = alert.get("src_ip_hash", "—")
            if alert.get("time_utc"):
                facts["Début (UTC)"] = alert["time_utc"]
        st.markdown('<div class="c2-facts">' + "".join(
            f'<div class="k">{esc(k)}</div><div class="v">{esc(v)}</div>' for k, v in facts.items()) + "</div>",
            unsafe_allow_html=True)

        mitre = (alert or {}).get("mitre") or []
        if mitre:
            st.markdown('<div class="c2-section" style="margin-top:1rem">MITRE ATT&amp;CK</div>' + "".join(
                f'<span class="c2-mitre"><a href="{esc(lib.mitre_url(m.get("technique_id", "")))}" target="_blank">'
                f'{esc(m.get("technique_id"))}</a> · {esc(m.get("name"))}</span>' for m in mitre),
                unsafe_allow_html=True)
        if alert:
            with st.expander("Alerte JSON (format SIEM, P7.3)"):
                st.json(alert)

    with right:
        st.markdown('<div class="c2-section">Pourquoi ? Explication SHAP</div>', unsafe_allow_html=True)
        shap = lib.shap_frame(alert)
        pair_shap = False
        if shap.empty and selected["alerte"]:
            shap = lib.pair_shap_frame(selected["session_id"])   # web : SHAP par paire precalcule (Farah)
            pair_shap = not shap.empty
        live_shap = False
        if shap.empty and selected["alerte"] and not res.get("simulated"):
            pipe, err = pipeline_or_error()                      # dernier recours : SHAP gbm EN DIRECT
            if pipe is not None:
                with st.spinner("Calcul de l'explication SHAP…"):
                    feats = pipe.explain_gbm(res, selected["session_id"])
                shap = lib.shap_frame({"top_features": feats})
                live_shap = not shap.empty
        if not selected["alerte"]:
            st.caption("Les explications sont calculées pour les sessions en alerte.")
        elif bool(selected.get("ioc_hit")):
            # signalee par blocage de domaine / IOC : la raison n'est PAS dans ses propres features
            # (impacts SHAP tous nuls), donc pas de graphe -> on explique clairement le mecanisme
            dest = selected["destination"] or "ce domaine"
            st.markdown(f"**Pourquoi cette alerte :** signalée par **blocage de domaine** — "
                        f"le domaine `{esc(dest)}` a déjà déclenché une alerte C2 (renseignement de menace). "
                        "La session partage ce domaine mais ne présente **aucune anomalie dans ses propres "
                        "caractéristiques**.")
            st.caption("Pas de graphe SHAP ici : la décision vient de la réputation du domaine, pas des "
                       "features de la session — il n'y a donc rien à expliquer au niveau de la session.")
        elif shap.empty:
            dets = str(selected["détecteurs"] or "")
            why = []
            if "gbm" in dets:
                if selected["type"] == "dns":
                    why.append("le **modèle (gbm)** a repéré un profil d'exfiltration DNS "
                               "(entropie et volume de requêtes anormaux)")
                else:
                    why.append("le **modèle (gbm)** a repéré un **balisage** suspect de la paire "
                               "machine↔serveur (périodicité, persistance, réputation faible) "
                               "ou un serveur déjà connu comme C2")
            if "rules" in dets:
                why.append("une **règle experte** a été franchie (entropie, longueur, périodicité "
                           "ou régularité DNS au-dessus du seuil)")
            msg = " ; ".join(why) if why else "signalé par un détecteur, sans explication détaillée disponible"
            st.markdown(f"**Pourquoi cette alerte :** {msg}.")
            st.caption("Le graphe SHAP détaillé s'affiche pour les alertes dont la décision vient des "
                       "features de la session ; pour les autres, voici la raison ci-dessus.")
        else:
            if pair_shap or (live_shap and selected["type"] != "dns"):
                st.caption("Explication au niveau de la **paire** machine↔serveur (le modèle web décide par paire).")
            elif live_shap:
                st.caption("Explication du **modèle (gbm)** pour cette session DNS.")
            st.markdown(lib.explain_sentence(shap))
            shap = shap.assign(feature=shap["name"].map(lib.feature_label),
                               valeur=shap["value"].map(lambda v: "" if pd.isna(v) else f"{v:g}"))
            base = alt.Chart(shap).encode(
                y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
                tooltip=[alt.Tooltip("feature:N", title="mesure"), alt.Tooltip("name:N", title="colonne"),
                         alt.Tooltip("valeur:N", title="valeur"),
                         alt.Tooltip("impact:Q", title="impact", format="+.3f")],
            )
            bars = base.mark_bar(cornerRadiusEnd=4, height=22).encode(
                x=alt.X("impact:Q", title="impact sur la décision (SHAP)"),
                color=alt.Color("sens:N", title=None,
                                scale=alt.Scale(domain=["vers C2", "vers normal"], range=[C2_COLOR, NORMAL_COLOR]),
                                legend=alt.Legend(orient="bottom")),
            )
            rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#888").encode(x="x:Q")
            st.altair_chart((bars + rule).properties(height=alt.Step(46)), width="stretch")
            st.caption("Barre rouge : la valeur de cette mesure pousse vers « C2 ». Bleue : vers « normal ». "
                       "Survoler une barre pour voir la valeur.")
        if selected["alerte"] and shap_s is not None:
            alert_total = total + shap_s
            st.markdown(f'<div class="c2-timer">Détection <b>{total:.2f} s</b> + '
                        f'explication <b>{shap_s:.2f} s</b> = <b>{alert_total:.2f} s</b></div>',
                        unsafe_allow_html=True)

# ================================================================ onglet 2 : vue d'ensemble
with tab_overview:
    if not stats["sessions"]:
        st.info("Aucune session.")
    else:
        o1, o2 = st.columns(2, gap="large")
        by_type = (table.assign(statut=table["alerte"].map({True: "alerte", False: "normale"}))
                   .groupby(["type", "statut"]).size().reset_index(name="sessions"))
        with o1:
            st.markdown('<div class="c2-section">Sessions par type</div>', unsafe_allow_html=True)
            st.altair_chart(alt.Chart(by_type).mark_bar(cornerRadiusEnd=4).encode(
                y=alt.Y("type:N", title=None), x=alt.X("sessions:Q", title="sessions"),
                color=alt.Color("statut:N", title=None, scale=alt.Scale(domain=["alerte", "normale"],
                                                                         range=[C2_COLOR, NORMAL_COLOR]),
                                legend=alt.Legend(orient="bottom")),
                tooltip=["type", "statut", "sessions"]).properties(height=alt.Step(40)), width="stretch")
        with o2:
            st.markdown('<div class="c2-section">Alertes par sévérité</div>', unsafe_allow_html=True)
            sev = pd.DataFrame({"sévérité": ["haute", "moyenne", "faible"],
                                "alertes": [stats["high"], stats["medium"], stats["low"]]})
            st.altair_chart(alt.Chart(sev).mark_arc(innerRadius=48, outerRadius=78, cornerRadius=4, padAngle=0.02).encode(
                theta=alt.Theta("alertes:Q", stack=True),
                color=alt.Color("sévérité:N", title=None, sort=["haute", "moyenne", "faible"],
                                scale=alt.Scale(domain=["haute", "moyenne", "faible"],
                                                range=[SEVERITY_COLORS["high"], SEVERITY_COLORS["medium"],
                                                       SEVERITY_COLORS["low"]]),
                                legend=alt.Legend(orient="bottom")),
                tooltip=["sévérité", "alertes"]).properties(width=240, height=220), width="content")

        o3, o4 = st.columns(2, gap="large")
        flagged = table[table["alerte"]]
        with o3:
            st.markdown('<div class="c2-section">Destinations les plus alertées</div>', unsafe_allow_html=True)
            top_dest = (flagged["destination"].fillna("(inconnue)").value_counts().head(8)
                        .rename_axis("destination").reset_index(name="alertes"))
            if top_dest.empty:
                st.caption("Aucune alerte.")
            else:
                st.altair_chart(alt.Chart(top_dest).mark_bar(cornerRadiusEnd=4, color=C2_COLOR).encode(
                    y=alt.Y("destination:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240)),
                    x=alt.X("alertes:Q", title="alertes", axis=alt.Axis(tickMinStep=1, format="d")),
                    tooltip=["destination", "alertes"])
                    .properties(height=alt.Step(30)), width="stretch")
        with o4:
            st.markdown('<div class="c2-section">Quels détecteurs ont alerté ?</div>', unsafe_allow_html=True)
            dets = (flagged["détecteurs"].str.split(",").explode().loc[lambda s: s.fillna("").str.len() > 0]
                    .value_counts().rename_axis("détecteur").reset_index(name="alertes"))
            if dets.empty:
                st.caption("Aucune alerte.")
            else:
                st.altair_chart(alt.Chart(dets).mark_bar(cornerRadiusEnd=4, color=NORMAL_COLOR).encode(
                    y=alt.Y("détecteur:N", sort="-x", title=None),
                    x=alt.X("alertes:Q", title="alertes", axis=alt.Axis(tickMinStep=1, format="d")),
                    tooltip=["détecteur", "alertes"]).properties(height=alt.Step(40)), width="stretch")
            st.caption("Une alerte peut venir de plusieurs détecteurs à la fois.")

# ================================================================ onglet 3 : performance
with tab_perf:
    p1, p2, p3 = st.columns(3)
    p1.markdown(card("Temps par session", f"{per_session_ms:.2f} ms",
                     f"débit {throughput:,.0f} sessions/s · {total:.2f} s au total".replace(",", " "),
                     "info"), unsafe_allow_html=True)
    p2.markdown(card("Chargement des modèles", f"{timings.get('load_models', 0):.2f} s",
                     "une seule fois au démarrage du serveur", "info"), unsafe_allow_html=True)
    shap_times = list(res.get("shap_times", {}).values())
    if shap_times:
        worst = total + max(shap_times)
        p3.markdown(card("Explication SHAP (au clic)", f"{sum(shap_times) / len(shap_times):.2f} s",
                         f"moyenne sur {len(shap_times)} alerte(s) ouverte(s) · pire : {worst:.2f} s",
                         "info"), unsafe_allow_html=True)
    else:
        p3.markdown(card("Explication SHAP (au clic)", "—",
                         "calculée quand on ouvre une alerte" if not res.get("simulated") else "incluse (démo)",
                         "info"), unsafe_allow_html=True)
    st.write("")
    tf = lib.timings_frame(timings)
    if not tf.empty:
        st.altair_chart(alt.Chart(tf).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("secondes:Q", title="secondes"),
            y=alt.Y("étape:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
            color=alt.condition("datum.une_fois", alt.value(ONCE_COLOR), alt.value(NORMAL_COLOR)),
            tooltip=["étape", alt.Tooltip("secondes:Q", format=".3f")],
        ).properties(height=36 * len(tf) + 20), width="stretch")
        st.caption("En gris : préparation faite une seule fois (modèles et bibliothèque SHAP au démarrage, "
                   "référence SHAP par analyse), non comptée dans le temps de détection ni dans celui d'une alerte.")

# ---------------------------------------------------------------- export
if res["alerts"]:
    st.sidebar.divider()
    st.sidebar.download_button("Télécharger les alertes (JSON)",
                               json.dumps(res["alerts"], indent=2, default=str),
                               file_name="alertes_c2.json", mime="application/json", width="stretch")
