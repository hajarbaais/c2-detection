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
C2_COLOR, NORMAL_COLOR, ONCE_COLOR = "#d64545", "#3b82c4", "#9aa5b1"
SEVERITY_COLORS = {"high": "#d64545", "medium": "#e8853d", "low": "#d9a400"}
SCORE_NAMES = {"iforest_score": "Score Isolation Forest", "ae_score": "Score autoencodeur",
               "lstm_score": "Score LSTM", "transformer_score": "Score Transformer", "final_score": "Score final"}

st.set_page_config(page_title="Détection C2", page_icon="🛡️", layout="wide")

# ---------------------------------------------------------------- style
# Fonds semi-transparents et couleur de texte héritée : lisible en thème clair comme en thème sombre.
st.markdown("""
<style>
  #MainMenu, footer {visibility: hidden;}
  .block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1400px;}
  .c2-hero {padding: 1.1rem 1.4rem; border-radius: 14px; margin-bottom: 1rem;
            background: linear-gradient(120deg, rgba(59,130,196,.16), rgba(214,69,69,.10));
            border: 1px solid rgba(128,128,128,.22);}
  .c2-hero h1 {font-size: 1.75rem; margin: 0 0 .2rem 0; padding: 0;}
  .c2-hero p {margin: 0; opacity: .8;}
  .c2-chip {display: inline-block; padding: .15rem .65rem; margin: .5rem .4rem 0 0; border-radius: 999px;
            font-size: .8rem; font-weight: 600; border: 1px solid rgba(128,128,128,.35);
            background: rgba(128,128,128,.10);}
  .c2-chip.warn {background: rgba(232,133,61,.16); border-color: rgba(232,133,61,.55);}
  .c2-card {padding: .9rem 1.1rem; border-radius: 12px; height: 100%;
            border: 1px solid rgba(128,128,128,.22); background: rgba(128,128,128,.06);}
  .c2-card .label {font-size: .78rem; text-transform: uppercase; letter-spacing: .04em; opacity: .7;}
  .c2-card .value {font-size: 1.9rem; font-weight: 700; line-height: 1.2; margin-top: .2rem;}
  .c2-card .sub {font-size: .82rem; opacity: .75; margin-top: .15rem;}
  .c2-card.alert {border-left: 5px solid #d64545;}
  .c2-card.good {border-left: 5px solid #2f9e6b;}
  .c2-card.bad {border-left: 5px solid #d64545;}
  .c2-card.info {border-left: 5px solid #3b82c4;}
  .c2-verdict {padding: .9rem 1.1rem; border-radius: 12px; margin-bottom: .8rem; font-size: 1.05rem;}
  .c2-verdict.alert {background: rgba(214,69,69,.14); border: 1px solid rgba(214,69,69,.55);}
  .c2-verdict.normal {background: rgba(47,158,107,.13); border: 1px solid rgba(47,158,107,.5);}
  .c2-facts {display: grid; grid-template-columns: max-content 1fr; gap: .35rem 1rem; font-size: .92rem;}
  .c2-facts .k {opacity: .65;}
  .c2-facts .v {font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; word-break: break-all;}
  .c2-mitre {display: inline-block; margin: .25rem .4rem .25rem 0; padding: .25rem .6rem; border-radius: 8px;
             background: rgba(214,69,69,.12); border: 1px solid rgba(214,69,69,.45); font-size: .85rem;}
  .c2-mitre a {text-decoration: none; font-weight: 700;}
  .c2-sev {display: inline-block; padding: .1rem .55rem; border-radius: 999px; color: #fff;
           font-size: .8rem; font-weight: 700; margin-left: .35rem;}
  .c2-section {font-size: 1.05rem; font-weight: 700; margin: .4rem 0 .5rem 0;}
  div[data-testid="stSidebar"] .c2-legend {font-size: .85rem; line-height: 1.7;}
</style>
""", unsafe_allow_html=True)


def esc(x) -> str:
    """Échappe toute valeur venant des données avant de l'insérer dans du HTML."""
    return html.escape("" if x is None or (not isinstance(x, str) and pd.isna(x)) else str(x))


def card(label: str, value: str, sub: str = "", kind: str = "info") -> str:
    return (f'<div class="c2-card {kind}"><div class="label">{label}</div>'
            f'<div class="value">{value}</div><div class="sub">{sub}</div></div>')


def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", " ")


# ---------------------------------------------------------------- pipeline (chargé une seule fois)
@st.cache_resource(show_spinner="Chargement des modèles…")
def get_pipeline():
    """C2Pipeline est instancié UNE fois par serveur (contrainte < 5 s : pas de rechargement des modèles)."""
    from pipeline import MODELS_DIR, P5_DIR, C2Pipeline
    lstm, transformer = lib.sequence_checkpoints(MODELS_DIR, P5_DIR)
    return C2Pipeline(lstm_path=lstm, transformer_path=transformer)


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
st.sidebar.markdown("## 🛡️ Détection C2")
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
                    st.session_state["res"] = run_timed(pipe.run_pcap, path)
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
                                                            limit=int(limit) or None)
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
    '🔴 sévérité haute : 3 détecteurs ou plus<br>'
    '🟠 sévérité moyenne : 2 détecteurs<br>'
    '🟡 sévérité faible : 1 détecteur<br>'
    '<b>SHAP</b> : rouge = pousse vers C2, bleu = vers normal</div>', unsafe_allow_html=True)
with st.sidebar.expander("Chaîne de traitement"):
    st.markdown("PCAP → **P2** sessions → **P4/P5** features → **P6** modèles "
                "(règles, Isolation Forest, autoencodeur, LSTM, Transformer) → **P7.3** alertes JSON + MITRE "
                "→ **P7.2** explications SHAP → ce tableau de bord.")

# ---------------------------------------------------------------- en-tête
res = st.session_state.get("res")
label = st.session_state.get("res_label", "")
chips = f'<span class="c2-chip">📂 {esc(label)}</span>' if label else ""
if res is not None and res.get("simulated"):
    chips += '<span class="c2-chip warn">🧪 Données simulées</span>'
st.markdown(f'<div class="c2-hero"><h1>🛡️ Détection de trafic Command &amp; Control</h1>'
            f'<p>Sessions réseau analysées par les détecteurs du projet, alertes expliquées avec SHAP.</p>'
            f'{chips}</div>', unsafe_allow_html=True)

if res is None:
    st.info("Choisir une source dans la barre latérale, puis cliquer sur « Analyser ».", icon="👈")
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
k1.markdown(card("Sessions analysées", fmt_int(stats["sessions"]), "connexions DNS / web", "info"),
            unsafe_allow_html=True)
k2.markdown(card("Alertes C2", fmt_int(stats["alerts"]), f"{stats['alert_pct']:.1f} % des sessions", "alert"),
            unsafe_allow_html=True)
k3.markdown(card("Sévérité haute", fmt_int(stats["high"]),
                 f"🟠 {stats['medium']} moyenne · 🟡 {stats['low']} faible", "alert"),
            unsafe_allow_html=True)
k4.markdown(card("Temps de traitement", f"{total:.2f} s",
                 f"{'✅' if ok else '❌'} objectif &lt; {lib.LATENCY_TARGET_S:.0f} s", "good" if ok else "bad"),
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
    shown = view.assign(sévérité=view["sévérité"].map(lib.SEVERITY_BADGES).fillna("—"))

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
            "iforest_score": st.column_config.NumberColumn("Score IF", format="%.3f"),
            "ae_score": st.column_config.NumberColumn("Score AE", format="%.3f"),
            "lstm_score": st.column_config.NumberColumn("Score LSTM", format="%.3f"),
            "transformer_score": st.column_config.NumberColumn("Score Transformer", format="%.3f"),
            "final_score": st.column_config.NumberColumn("Score final", format="%.3f"),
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
    st.markdown('<div class="c2-section">🔍 Détail de la session</div>', unsafe_allow_html=True)
    if not rows:
        st.caption("Aucune ligne sélectionnée : affichage de la première session de la liste.")
    left, right = st.columns([2, 3], gap="large")

    with left:
        if selected["alerte"]:
            sev = selected["sévérité"] or ""
            badge = (f'<span class="c2-sev" style="background:{SEVERITY_COLORS.get(sev, "#888")}">'
                     f'{esc(lib.SEVERITY_BADGES.get(sev, sev))}</span>') if sev else ""
            st.markdown(f'<div class="c2-verdict alert">🚨 <b>Alerte C2</b>{badge}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="c2-verdict normal">✅ <b>Session normale</b> : aucun détecteur n\'a alerté.</div>',
                        unsafe_allow_html=True)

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
        if not selected["alerte"]:
            st.caption("Les explications sont calculées pour les sessions en alerte.")
        elif shap.empty:
            st.info("Pas d'explication SHAP pour cette alerte : elle vient seulement des règles, "
                    "ou aucune session bénigne de référence n'existe pour ce groupe (P7.2).")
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
            st.altair_chart((bars + rule).properties(height=46 * len(shap) + 50), width="stretch")
            st.caption("Barre rouge : la valeur de cette mesure pousse vers « C2 ». Bleue : vers « normal ». "
                       "Survoler une barre pour voir la valeur.")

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
                tooltip=["type", "statut", "sessions"]).properties(height=200), width="stretch")
        with o2:
            st.markdown('<div class="c2-section">Alertes par sévérité</div>', unsafe_allow_html=True)
            sev = pd.DataFrame({"sévérité": ["haute", "moyenne", "faible"],
                                "alertes": [stats["high"], stats["medium"], stats["low"]]})
            st.altair_chart(alt.Chart(sev).mark_arc(innerRadius=55).encode(
                theta="alertes:Q",
                color=alt.Color("sévérité:N", title=None, sort=["haute", "moyenne", "faible"],
                                scale=alt.Scale(domain=["haute", "moyenne", "faible"],
                                                range=[SEVERITY_COLORS["high"], SEVERITY_COLORS["medium"],
                                                       SEVERITY_COLORS["low"]]),
                                legend=alt.Legend(orient="bottom")),
                tooltip=["sévérité", "alertes"]).properties(height=200), width="stretch")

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
                    x=alt.X("alertes:Q", title="alertes"), tooltip=["destination", "alertes"])
                    .properties(height=28 * len(top_dest) + 30), width="stretch")
        with o4:
            st.markdown('<div class="c2-section">Quels détecteurs ont alerté ?</div>', unsafe_allow_html=True)
            dets = (flagged["détecteurs"].str.split(",").explode().loc[lambda s: s.fillna("").str.len() > 0]
                    .value_counts().rename_axis("détecteur").reset_index(name="alertes"))
            if dets.empty:
                st.caption("Aucune alerte.")
            else:
                st.altair_chart(alt.Chart(dets).mark_bar(cornerRadiusEnd=4, color=NORMAL_COLOR).encode(
                    y=alt.Y("détecteur:N", sort="-x", title=None), x=alt.X("alertes:Q", title="alertes"),
                    tooltip=["détecteur", "alertes"]).properties(height=34 * len(dets) + 30), width="stretch")
            st.caption("Une alerte peut venir de plusieurs détecteurs à la fois.")

# ================================================================ onglet 3 : performance
with tab_perf:
    p1, p2 = st.columns(2)
    p1.markdown(card("Temps de traitement", f"{total:.2f} s",
                     f"objectif &lt; {lib.LATENCY_TARGET_S:.0f} s · {'respecté ✅' if ok else 'dépassé ❌'}",
                     "good" if ok else "bad"), unsafe_allow_html=True)
    p2.markdown(card("Chargement des modèles", f"{timings.get('load_models', 0):.2f} s",
                     "une seule fois au démarrage du serveur", "info"), unsafe_allow_html=True)
    st.write("")
    tf = lib.timings_frame(timings)
    if not tf.empty:
        st.altair_chart(alt.Chart(tf).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("secondes:Q", title="secondes"),
            y=alt.Y("étape:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
            color=alt.condition("datum.une_fois", alt.value(ONCE_COLOR), alt.value(NORMAL_COLOR)),
            tooltip=["étape", alt.Tooltip("secondes:Q", format=".3f")],
        ).properties(height=36 * len(tf) + 20), width="stretch")
        st.caption("En gris : fait une seule fois au démarrage, non compté dans le temps de traitement.")

# ---------------------------------------------------------------- export
if res["alerts"]:
    st.sidebar.divider()
    st.sidebar.download_button("⬇️ Télécharger les alertes (JSON)",
                               json.dumps(res["alerts"], indent=2, default=str),
                               file_name="alertes_c2.json", mime="application/json", width="stretch")
