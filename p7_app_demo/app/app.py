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
C2_COLOR, NORMAL_COLOR, ONCE_COLOR = "#f43f5e", "#38bdf8", "#64748b"
SEVERITY_COLORS = {"high": "#f43f5e", "medium": "#fb923c", "low": "#facc15"}
SCORE_NAMES = {"iforest_score": "Score Isolation Forest", "ae_score": "Score autoencodeur",
               "lstm_score": "Score LSTM", "transformer_score": "Score Transformer", "final_score": "Score final"}

st.set_page_config(page_title="Détection C2", page_icon="🛡️", layout="wide")

# ---------------------------------------------------------------- style
# Thème « console SOC » : fond bleu nuit, accent cyan, rouge = C2. Le thème Streamlit sombre est fixé dans
# .streamlit/config.toml (racine du dépôt) ; ce CSS l'habille. Animations coupées si l'utilisateur
# préfère réduire les mouvements.
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
  :root {
    --bg: #1c2740; --panel: rgba(46,61,92,.72); --panel-2: rgba(62,79,115,.6); --line: rgba(173,188,212,.24);
    --text: #f1f5f9; --muted: #bcc8da; --accent: #22d3ee; --accent-2: #818cf8;
    --c2: #f43f5e; --ok: #34d399; --warn: #fb923c; --info: #38bdf8;
  }
  html, body, .stApp, .stMarkdown, button, input, textarea {font-family: 'Inter', system-ui, sans-serif;}
  .stApp {
    background:
      radial-gradient(1200px 500px at 85% -10%, rgba(34,211,238,.16), transparent 60%),
      radial-gradient(900px 500px at -10% 10%, rgba(129,140,248,.16), transparent 60%),
      linear-gradient(rgba(203,213,225,.05) 1px, transparent 1px) 0 0 / 100% 32px,
      linear-gradient(90deg, rgba(203,213,225,.05) 1px, transparent 1px) 0 0 / 32px 100%,
      var(--bg);
  }
  #MainMenu, footer {visibility: hidden;}
  header[data-testid="stHeader"] {background: transparent;}
  .block-container {padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1440px;}

  /* ---------- barre latérale */
  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #26334f 0%, #1f2a44 100%); border-right: 1px solid var(--line);}
  .c2-brand {display: flex; align-items: center; gap: .7rem; margin: .2rem 0 1rem 0;}
  .c2-brand .logo {width: 40px; height: 40px; border-radius: 12px; display: grid; place-items: center; font-size: 1.2rem;
    background: linear-gradient(135deg, rgba(34,211,238,.25), rgba(129,140,248,.25));
    border: 1px solid rgba(34,211,238,.45); box-shadow: 0 0 18px rgba(34,211,238,.25);}
  .c2-brand .name {font-weight: 800; letter-spacing: .02em; font-size: 1.05rem; line-height: 1.1;}
  .c2-brand .tag {font-size: .7rem; color: var(--muted); text-transform: uppercase; letter-spacing: .12em;}
  .c2-legend {font-size: .84rem; line-height: 1.9; color: var(--muted);}
  .c2-legend b {color: var(--text);}
  .c2-dot {display: inline-block; width: .6rem; height: .6rem; border-radius: 50%; margin-right: .45rem;
    vertical-align: middle;}

  /* ---------- en-tête */
  .c2-hero {position: relative; overflow: hidden; padding: 1.5rem 1.7rem 1.2rem; border-radius: 20px;
    margin-bottom: 1.2rem; border: 1px solid var(--line);
    background: linear-gradient(135deg, rgba(34,211,238,.16), rgba(129,140,248,.12) 45%, rgba(244,63,94,.10)),
                var(--panel);}
  .c2-hero h1 {font-size: 2rem; font-weight: 800; margin: .25rem 0 .35rem 0; padding: 0; letter-spacing: -.02em;}
  .c2-hero h1 .grad {background: linear-gradient(90deg, var(--accent), var(--accent-2) 55%, var(--c2));
    -webkit-background-clip: text; background-clip: text; color: transparent;}
  .c2-hero p {margin: 0; color: var(--muted); max-width: 760px;}
  .c2-eyebrow {font-size: .72rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; color: var(--accent);}
  .c2-live {display: inline-block; width: .55rem; height: .55rem; border-radius: 50%; background: var(--ok);
    margin-right: .5rem; vertical-align: middle; animation: c2-ping 1.8s infinite;}
  .c2-radar {position: absolute; right: -60px; top: -60px; width: 260px; height: 260px; border-radius: 50%;
    border: 1px solid rgba(34,211,238,.20); pointer-events: none;
    background:
      radial-gradient(circle, transparent 0 30%, rgba(34,211,238,.12) 30.5% 31%, transparent 31.5% 55%,
                      rgba(34,211,238,.12) 55.5% 56%, transparent 56.5%),
      conic-gradient(from 0deg, rgba(34,211,238,.28), transparent 22%);
    animation: c2-spin 6s linear infinite;}
  .c2-pipe {display: flex; flex-wrap: wrap; align-items: center; gap: .35rem; margin-top: 1rem; position: relative;}
  .c2-step {font-size: .76rem; font-weight: 600; padding: .28rem .65rem; border-radius: 8px;
    background: var(--panel-2); border: 1px solid var(--line);}
  .c2-step small {color: var(--accent); font-family: 'JetBrains Mono', monospace; margin-right: .3rem; font-size: .7rem;}
  .c2-arrow {color: var(--muted); font-size: .8rem;}
  .c2-chip {display: inline-block; padding: .2rem .7rem; margin: .8rem .4rem 0 0; border-radius: 999px;
    font-size: .78rem; font-weight: 600; border: 1px solid rgba(34,211,238,.35); background: rgba(34,211,238,.08);}
  .c2-chip.warn {background: rgba(251,146,60,.12); border-color: rgba(251,146,60,.5);}

  /* ---------- cartes de chiffres clés */
  .c2-card {position: relative; overflow: hidden; padding: 1rem 1.15rem 1.05rem; border-radius: 16px; height: 100%;
    border: 1px solid var(--line); background: var(--panel); transition: transform .18s ease, border-color .18s ease;}
  .c2-card:hover {transform: translateY(-2px); border-color: rgba(148,163,184,.32);}
  .c2-card::before {content: ""; position: absolute; inset: 0 0 auto 0; height: 3px; background: var(--k);}
  .c2-card::after {content: ""; position: absolute; right: -30px; top: -30px; width: 110px; height: 110px;
    border-radius: 50%; background: radial-gradient(circle, var(--k), transparent 70%); opacity: .14;}
  .c2-card.alert, .c2-card.bad {--k: var(--c2);}
  .c2-card.good {--k: var(--ok);}
  .c2-card.info {--k: var(--info);}
  .c2-card .head {display: flex; align-items: center; justify-content: space-between;}
  .c2-card .label {font-size: .72rem; font-weight: 700; text-transform: uppercase; letter-spacing: .1em; color: var(--muted);}
  .c2-card .icon {font-size: 1rem; width: 30px; height: 30px; display: grid; place-items: center; border-radius: 9px;
    background: rgba(148,163,184,.10);}
  .c2-card .value {font-family: 'JetBrains Mono', monospace; font-size: 2rem; font-weight: 600; line-height: 1.15;
    margin-top: .45rem; letter-spacing: -.02em;}
  .c2-card .sub {font-size: .8rem; color: var(--muted); margin-top: .25rem;}
  .c2-bar {height: 6px; border-radius: 99px; background: rgba(148,163,184,.15); margin-top: .65rem; overflow: hidden;}
  .c2-bar span {display: block; height: 100%; border-radius: 99px; background: linear-gradient(90deg, var(--accent), var(--k));}

  /* ---------- onglets */
  .stTabs [data-baseweb="tab-list"] {gap: .35rem; background: var(--panel); padding: .35rem; border-radius: 14px;
    border: 1px solid var(--line); width: fit-content;}
  .stTabs [data-baseweb="tab"] {height: 2.4rem; padding: 0 1rem; border-radius: 10px; font-weight: 600;}
  .stTabs [aria-selected="true"] {background: rgba(34,211,238,.12); color: var(--accent);}
  .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none;}

  /* ---------- détail */
  .c2-section {display: flex; align-items: center; gap: .55rem; font-size: 1rem; font-weight: 700; margin: .6rem 0 .6rem 0;}
  .c2-section::before {content: ""; width: 4px; height: 1.1rem; border-radius: 4px;
    background: linear-gradient(180deg, var(--accent), var(--accent-2));}
  .c2-verdict {display: flex; align-items: center; gap: .8rem; padding: 1rem 1.15rem;
    border-radius: 14px; margin-bottom: .9rem; font-size: 1.02rem;}
  .c2-verdict .ring {flex: none; width: 14px; height: 14px; border-radius: 50%;}
  .c2-verdict.alert {background: linear-gradient(90deg, rgba(244,63,94,.18), rgba(244,63,94,.05));
    border: 1px solid rgba(244,63,94,.5); box-shadow: 0 0 28px rgba(244,63,94,.12);}
  .c2-verdict.alert .ring {background: var(--c2); animation: c2-ping-red 1.6s infinite;}
  .c2-verdict.normal {background: linear-gradient(90deg, rgba(52,211,153,.15), rgba(52,211,153,.04));
    border: 1px solid rgba(52,211,153,.45);}
  .c2-verdict.normal .ring {background: var(--ok);}
  .c2-facts {display: grid; grid-template-columns: max-content 1fr; font-size: .9rem;
    border: 1px solid var(--line); border-radius: 12px; overflow: hidden; background: var(--panel);}
  .c2-facts .k, .c2-facts .v {padding: .45rem .8rem; border-bottom: 1px solid var(--line);}
  .c2-facts .k {color: var(--muted);}
  .c2-facts .v {font-family: 'JetBrains Mono', monospace; font-size: .84rem; word-break: break-all;}
  .c2-mitre {display: inline-flex; align-items: center; gap: .4rem; margin: .25rem .4rem .25rem 0; padding: .35rem .7rem;
    border-radius: 10px; background: rgba(129,140,248,.10); border: 1px solid rgba(129,140,248,.4); font-size: .84rem;}
  .c2-mitre a {text-decoration: none; font-weight: 700; color: var(--accent-2); font-family: 'JetBrains Mono', monospace;}
  .c2-sev {display: inline-block; padding: .12rem .6rem; border-radius: 999px; color: #1c2740;
    font-size: .72rem; font-weight: 800; margin-left: .2rem; text-transform: uppercase; letter-spacing: .05em;}
  .c2-card {box-shadow: 0 4px 18px rgba(8,15,30,.25);}
  .c2-timer {display: inline-flex; align-items: center; gap: .5rem; margin-top: .4rem; padding: .45rem .8rem;
    border-radius: 10px; font-size: .86rem; border: 1px solid var(--line); background: var(--panel);}
  .c2-timer.good {border-color: rgba(52,211,153,.45);}
  .c2-timer.bad {border-color: rgba(244,63,94,.5);}
  .c2-timer b {font-family: 'JetBrains Mono', monospace;}
  .c2-empty {text-align: center; padding: 3rem 1rem; border: 1px dashed var(--line); border-radius: 18px;
    background: var(--panel); color: var(--muted);}
  .c2-empty .big {font-size: 2.4rem;}
  .c2-empty b {color: var(--text);}
  div[data-testid="stDataFrame"] {border: 1px solid var(--line); border-radius: 14px; overflow: hidden;}
  div[data-testid="stExpander"] details {border-radius: 12px; border-color: var(--line); background: var(--panel);}

  @keyframes c2-spin {to {transform: rotate(360deg);}}
  @keyframes c2-ping {0% {box-shadow: 0 0 0 0 rgba(52,211,153,.7);} 70% {box-shadow: 0 0 0 9px rgba(52,211,153,0);}
                      100% {box-shadow: 0 0 0 0 rgba(52,211,153,0);}}
  @keyframes c2-ping-red {0% {box-shadow: 0 0 0 0 rgba(244,63,94,.7);} 70% {box-shadow: 0 0 0 10px rgba(244,63,94,0);}
                          100% {box-shadow: 0 0 0 0 rgba(244,63,94,0);}}
  @media (prefers-reduced-motion: reduce) {.c2-radar, .c2-live, .c2-verdict .ring {animation: none;}}
  @media (max-width: 700px) {.c2-hero h1 {font-size: 1.45rem;} .c2-radar {display: none;}}
</style>
""", unsafe_allow_html=True)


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
    from pipeline import MODELS_DIR, P5_DIR, C2Pipeline
    lstm, transformer = lib.sequence_checkpoints(MODELS_DIR, P5_DIR)
    pipe = C2Pipeline(lstm_path=lstm, transformer_path=transformer)
    pipe.warm_up_shap()   # import SHAP + références : une fois ici, pas à chaque alerte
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
st.sidebar.markdown('<div class="c2-brand"><div class="logo">🛡️</div><div><div class="name">C2 Sentinel</div>'
                    '<div class="tag">Détection Command &amp; Control</div></div></div>', unsafe_allow_html=True)
st.sidebar.caption("Détection de trafic Command & Control par apprentissage automatique.")
source = st.sidebar.radio("Source des données",
                          ["Déposer un PCAP", "Sessions déjà calculées", "Démo (données simulées)"],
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
                st.sidebar.warning("L'analyse directe d'un PCAP n'est pas encore disponible (extraction en cours "
                                   "d'intégration). Utiliser « Sessions déjà calculées » ou « Démo ».")
            except Exception as e:
                st.sidebar.error(f"Erreur pendant l'analyse — {type(e).__name__} : {e}")
            finally:
                if path is not None:
                    path.unlink(missing_ok=True)   # rien ne reste sur le disque

elif source == "Sessions déjà calculées":
    p2 = st.sidebar.text_input("Dossier des sessions", os.environ.get("C2_P2_DIR", ""),
                               help="Contient sessions_pcap.parquet (Drive de l'équipe).")
    limit = st.sidebar.number_input("Sessions (0 = toutes)", min_value=0, value=5000, step=1000)
    if st.sidebar.button("Analyser", type="primary", width="stretch"):
        if not p2 or not (Path(p2) / "sessions_pcap.parquet").exists():
            st.sidebar.error("sessions_pcap.parquet introuvable dans ce dossier.")
        else:
            if not (REPO / "p4_features_dns_time" / "output" / "features_dns.parquet").exists():
                st.sidebar.warning("features_dns.parquet absent de p4_features_dns_time/output/ : "
                                   "les règles DNS et les détecteurs qui en dépendent sont désactivés.")
            pipe, err = pipeline_or_error()
            if err:
                st.sidebar.error(f"Pipeline indisponible — {err}")
            else:
                try:
                    with st.spinner("Analyse des sessions…"):
                        st.session_state["res"] = run_timed(pipe.run_from_p2_output, Path(p2),
                                                            limit=int(limit) or None, explain=False)
                        st.session_state["res_label"] = f"Sessions calculées ({Path(p2).name})"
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
    f'<span class="c2-dot" style="background:{SEVERITY_COLORS["high"]}"></span>sévérité haute : 3 détecteurs ou plus<br>'
    f'<span class="c2-dot" style="background:{SEVERITY_COLORS["medium"]}"></span>sévérité moyenne : 2 détecteurs<br>'
    f'<span class="c2-dot" style="background:{SEVERITY_COLORS["low"]}"></span>sévérité faible : 1 détecteur<br>'
    f'<b>SHAP</b> : <span style="color:{C2_COLOR}">■</span> pousse vers C2 · '
    f'<span style="color:{NORMAL_COLOR}">■</span> vers normal</div>', unsafe_allow_html=True)
with st.sidebar.expander("Chaîne de traitement"):
    st.markdown("Capture réseau (PCAP) → **sessions** → **features** (DNS, temps, TLS, séquences) → "
                "**détecteurs** (règles, Isolation Forest, autoencodeur, LSTM, Transformer) → "
                "**alertes JSON + MITRE** → **explications SHAP** → ce tableau de bord.")

# ---------------------------------------------------------------- en-tête
res = st.session_state.get("res")
label = st.session_state.get("res_label", "")
chips = f'<span class="c2-chip">📂 {esc(label)}</span>' if label and not (res or {}).get("simulated") else ""
if res is not None and res.get("simulated"):
    chips += '<span class="c2-chip warn">🧪 Données simulées</span>'
PIPE_STEPS = [("01", "Sessions"), ("02", "Features"), ("03", "Détecteurs"), ("04", "Alertes + MITRE"),
              ("05", "Explications SHAP")]
pipe_html = '<span class="c2-arrow">→</span>'.join(
    f'<span class="c2-step"><small>{k}</small>{v}</span>' for k, v in PIPE_STEPS)
st.markdown(f'<div class="c2-hero"><div class="c2-radar"></div>'
            f'<div class="c2-eyebrow"><span class="c2-live"></span>Surveillance réseau · métadonnées uniquement, '
            f'aucun déchiffrement</div>'
            f'<h1>Détection de trafic <span class="grad">Command &amp; Control</span></h1>'
            f'<p>Sessions DNS et HTTPS analysées par les détecteurs du projet ; chaque alerte est expliquée '
            f'avec SHAP et reliée à MITRE ATT&amp;CK.</p>'
            f'<div class="c2-pipe">{pipe_html}</div>{chips}</div>', unsafe_allow_html=True)

if res is None:
    st.markdown('<div class="c2-empty"><div class="big">📡</div><b>Aucune analyse pour l\'instant</b><br>'
                'Choisir une source dans la barre latérale, puis cliquer sur « Analyser ».</div>',
                unsafe_allow_html=True)
    st.stop()
if res.get("simulated"):
    st.caption("🧪 Domaines fictifs (.example / .test), scores et explications inventés : "
               "sert à présenter l'interface sans les données ni les modèles.")

table = lib.sessions_table(res)
alerts = lib.alerts_by_session(res["alerts"])
timings = res["timings"]
stats = lib.summary(table)
total = float(timings.get("total", res.get("wall_s", 0.0)))
ok = lib.latency_ok(timings)

# ---------------------------------------------------------------- chiffres clés
k1, k2, k3, k4 = st.columns(4)
k1.markdown(card("Sessions analysées", fmt_int(stats["sessions"]), "connexions DNS / web", "info", "🌐"),
            unsafe_allow_html=True)
k2.markdown(card("Alertes C2", fmt_int(stats["alerts"]), f"{stats['alert_pct']:.1f} % des sessions", "alert", "🚨",
                 progress=stats["alert_pct"] / 100), unsafe_allow_html=True)
k3.markdown(card("Sévérité haute", fmt_int(stats["high"]),
                 f"{stats['medium']} moyenne · {stats['low']} faible", "alert", "🔥"),
            unsafe_allow_html=True)
k4.markdown(card("Temps de détection", f"{total:.2f} s",
                 f"{'✅ respecté' if ok else '❌ dépassé'} · objectif &lt; {lib.LATENCY_TARGET_S:.0f} s",
                 "good" if ok else "bad", "⏱️", progress=total / lib.LATENCY_TARGET_S),
            unsafe_allow_html=True)
st.write("")

tab_inv, tab_overview, tab_perf = st.tabs(["🔎 Investigation", "📊 Vue d'ensemble", "⏱️ Performance"])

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
    view = view.reset_index(drop=True)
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
    st.caption(f"{fmt_int(len(view))} session(s) affichée(s). Lignes rouges = alertes. "
               "Cliquer sur une ligne pour voir son détail ci-dessous.")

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
    st.markdown('<div class="c2-section">🔍 Détail de la session</div>', unsafe_allow_html=True)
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
            with st.expander("Alerte JSON (format SIEM)"):
                st.json(alert)

    with right:
        st.markdown('<div class="c2-section">Pourquoi ? Explication SHAP</div>', unsafe_allow_html=True)
        shap = lib.shap_frame(alert)
        if not selected["alerte"]:
            st.caption("Les explications sont calculées pour les sessions en alerte.")
        elif shap.empty:
            st.info("Pas d'explication SHAP pour cette alerte : elle vient seulement des règles, "
                    "ou aucune session bénigne de référence n'existe pour ce groupe.")
        else:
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
            good = alert_total < lib.LATENCY_TARGET_S
            st.markdown(f'<div class="c2-timer {"good" if good else "bad"}">⏱️ Détection <b>{total:.2f} s</b> + '
                        f'explication <b>{shap_s:.2f} s</b> = <b>{alert_total:.2f} s</b> '
                        f'{"✅" if good else "❌"} objectif &lt; {lib.LATENCY_TARGET_S:.0f} s par alerte</div>',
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
    p1.markdown(card("Temps de détection", f"{total:.2f} s",
                     f"objectif &lt; {lib.LATENCY_TARGET_S:.0f} s · {'respecté ✅' if ok else 'dépassé ❌'}",
                     "good" if ok else "bad", "⏱️", progress=total / lib.LATENCY_TARGET_S), unsafe_allow_html=True)
    p2.markdown(card("Chargement des modèles", f"{timings.get('load_models', 0):.2f} s",
                     "une seule fois au démarrage du serveur", "info", "📦"), unsafe_allow_html=True)
    shap_times = list(res.get("shap_times", {}).values())
    if shap_times:
        worst = total + max(shap_times)
        p3.markdown(card("Explication SHAP (au clic)", f"{sum(shap_times) / len(shap_times):.2f} s",
                         f"moyenne sur {len(shap_times)} alerte(s) ouverte(s) · pire alerte + explication "
                         f"{worst:.2f} s {'✅' if worst < lib.LATENCY_TARGET_S else '❌'}",
                         "good" if worst < lib.LATENCY_TARGET_S else "bad", "🧠",
                         progress=worst / lib.LATENCY_TARGET_S), unsafe_allow_html=True)
    else:
        p3.markdown(card("Explication SHAP (au clic)", "—",
                         "calculée quand on ouvre une alerte" if not res.get("simulated") else "incluse (démo)",
                         "info", "🧠"), unsafe_allow_html=True)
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
    st.sidebar.download_button("⬇️ Télécharger les alertes (JSON)",
                               json.dumps(res["alerts"], indent=2, default=str),
                               file_name="alertes_c2.json", mime="application/json", width="stretch")
