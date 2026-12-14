"""P7 - Calcul des features DNS EN MÉMOIRE pour le mode live (dépôt d'un PCAP).

Reproduit exactement les 22 colonnes DNS de P4 (features_dns.parquet) à partir des
sessions + événements déjà sessionisés, SANS relire de parquet. On importe les fonctions
de calcul des scripts P4 (entropie, digit_ratio, périodicité, CV) pour garantir des formules
strictement identiques ; seules les agrégations par session sont recopiées depuis leurs main().

`duration` et `n_events` ne sont PAS recalculés ici : ils viennent déjà des sessions.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

_P4 = Path(__file__).resolve().parents[1] / "p4_features_dns_time" / "scripts"
if str(_P4) not in sys.path:
    sys.path.insert(0, str(_P4))

import p4_01_entropy as _f1   # shannon_entropy, subdomain
import p4_02_shape as _f2     # digit_ratio
import p4_03_iat as _f3       # cv
import p4_04_periodicity as _f4  # periodicity, MIN_EVENTS

QTYPE_TXT, QTYPE_CNAME, QTYPE_NULL, RCODE_NXDOMAIN = 16, 5, 10, 3

# les 22 colonnes calculées ici (duration et n_events viennent des sessions)
DNS_FEATURE_COLS = [
    "dns_entropy_mean", "dns_entropy_max", "dns_qname_len_mean", "dns_qname_len_max",
    "dns_n_levels_mean", "dns_digit_ratio_mean", "dns_pct_txt", "dns_pct_cname", "dns_pct_null",
    "dns_unique_ratio", "dns_pct_nxdomain", "dns_iat_mean", "dns_iat_median", "dns_iat_std",
    "dns_iat_cv", "dns_period_dominant", "dns_periodicity_score", "dns_persist_hours",
    "dns_span_hours", "dns_events_per_hour", "dns_max_events_6h", "dns_coverage",
]


def compute_dns_features(sessions: pd.DataFrame, events: pd.DataFrame,
                         file_tag: str = "live") -> pd.DataFrame:
    """sessions + events -> 1 ligne par session DNS avec les 22 features DNS de P4.

    Renvoie un DataFrame indexé par session_id (colonne), prêt à être joint aux sessions.
    """
    dns_sess = sessions[sessions["session_type"] == "dns"].copy()
    if dns_sess.empty:
        return pd.DataFrame(columns=["session_id"] + DNS_FEATURE_COLS)
    dns_ids = set(dns_sess["session_id"])
    ev = events[(events["event_type"] == "dns_query") & (events["session_id"].isin(dns_ids))].copy()

    # --- P4.1 entropie + P4.2 forme (par requête puis agrégation) ---
    ev = ev.merge(dns_sess[["session_id", "parent_domain"]], on="session_id", how="left")
    ev["sub"] = [_f1.subdomain(q, p) for q, p in zip(ev["query"], ev["parent_domain"])]
    ev["entropy"] = ev["sub"].map(_f1.shannon_entropy)
    q = ev["query"].astype("string").fillna("")
    ev["qlen"] = q.str.len()
    ev["levels"] = q.str.count(r"\.") + 1
    ev["dratio"] = [_f2.digit_ratio(x) for x in q]
    ev["is_txt"] = (ev["qtype"] == QTYPE_TXT)
    ev["is_cname"] = (ev["qtype"] == QTYPE_CNAME)
    ev["is_null"] = (ev["qtype"] == QTYPE_NULL)
    ev["is_nx"] = (ev["rcode"] == RCODE_NXDOMAIN)
    g = ev.groupby("session_id")
    feat = pd.DataFrame({
        "dns_entropy_mean": g["entropy"].mean(),
        "dns_entropy_max": g["entropy"].max(),
        "dns_qname_len_mean": g["qlen"].mean(),
        "dns_qname_len_max": g["qlen"].max(),
        "dns_n_levels_mean": g["levels"].mean(),
        "dns_digit_ratio_mean": g["dratio"].mean(),
        "dns_pct_txt": g["is_txt"].mean(),
        "dns_pct_cname": g["is_cname"].mean(),
        "dns_pct_null": g["is_null"].mean(),
        "dns_unique_ratio": g["query"].nunique() / g["query"].size(),
        "dns_pct_nxdomain": g["is_nx"].mean(),
    })

    # --- P4.3 IAT / rythme (horodatages des requêtes DNS) ---
    ts = ev[["session_id", "ts"]].sort_values(["session_id", "ts"])
    ts["iat"] = ts.groupby("session_id")["ts"].diff()
    ts = ts.dropna(subset=["iat"])
    gi = ts.groupby("session_id")["iat"]
    iat = pd.DataFrame({
        "dns_iat_mean": gi.mean(), "dns_iat_median": gi.median(), "dns_iat_std": gi.std(),
    })
    iat["dns_iat_cv"] = [_f3.cv(s, m) for s, m in zip(iat["dns_iat_std"], iat["dns_iat_mean"])]

    # --- P4.4 périodicité (>= MIN_EVENTS points) ---
    rows = []
    for sid, arr in ev.groupby("session_id")["ts"]:
        if len(arr) >= _f4.MIN_EVENTS:
            period, score = _f4.periodicity(arr.values)
        else:
            period, score = np.nan, 0.0
        rows.append((sid, period, score))
    per = pd.DataFrame(rows, columns=["session_id", "dns_period_dominant",
                                      "dns_periodicity_score"]).set_index("session_id")

    # --- P4.5 fenêtres 1 h / 6 h par (file, session_key) ---
    se = dns_sess.copy()
    if "file" not in se.columns:
        se["file"] = file_tag
    KEY = ["file", "session_key"]
    gw = se.groupby(KEY)
    persist = gw["window_idx"].nunique()
    span = gw["window_idx"].max() - gw["window_idx"].min() + 1
    ev_total = gw["n_events"].sum()
    se["block6"] = se["window_idx"] // 6
    max6 = se.groupby(KEY + ["block6"])["n_events"].sum().groupby(KEY).max()
    kf = pd.DataFrame({
        "dns_persist_hours": persist, "dns_span_hours": span,
        "dns_events_per_hour": ev_total / persist, "dns_max_events_6h": max6,
    })
    kf["dns_coverage"] = kf["dns_persist_hours"] / kf["dns_span_hours"]
    kf = kf.reset_index()
    win = se[["session_id"] + KEY].merge(kf, on=KEY, how="left").drop(columns=KEY).set_index("session_id")

    out = feat.join(iat).join(per).join(win)
    out["dns_periodicity_score"] = out["dns_periodicity_score"].fillna(0.0)
    return out.reindex(columns=DNS_FEATURE_COLS).reset_index()
