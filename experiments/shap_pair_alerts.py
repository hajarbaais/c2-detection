"""Local SHAP explanations for pair-level Exp11 web detections.

Writes one local explanation per comparison pair, maps sessions to their pair,
and explains the max-scoring DoH session used by Exp11's pair-level max rule.
This is an offline sidecar and never changes model predictions or thresholds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "p6_models" / "scripts"))

from shap_analysis import HGB_PARAMS, SEED, load_salma_data, normalize_values, save_bar_svg  # noqa: E402


def ensemble_score_and_shap(x, y, fit_mask, explain_rows, feature_names, background_size,
                            monotonic=None):
    from sklearn.ensemble import HistGradientBoostingClassifier

    fit_benign = np.flatnonzero(fit_mask & (y == 0))
    rng = np.random.default_rng(SEED)
    if len(fit_benign) > background_size:
        fit_benign = np.sort(rng.choice(fit_benign, background_size, replace=False))
    background = x[fit_benign]
    score_total = np.zeros(len(explain_rows), dtype=np.float64)
    phi_total = np.zeros((len(explain_rows), len(feature_names)), dtype=np.float64)
    model_records = []
    for seed in [42, 43, 44, 45, 46]:
        model = HistGradientBoostingClassifier(
            **HGB_PARAMS, random_state=seed, monotonic_cst=monotonic
        )
        model.fit(x[fit_mask], y[fit_mask].astype(int))
        fit_score = model.decision_function(x[fit_mask])
        center = float(fit_score.mean())
        scale = float(fit_score.std() + 1e-9)
        explainer = shap.TreeExplainer(
            model, data=background, feature_perturbation="interventional", model_output="raw"
        )
        phi = np.zeros((len(explain_rows), len(feature_names)), dtype=np.float64)
        actual = np.zeros(len(explain_rows), dtype=np.float64)
        err = 0.0
        for start in range(0, len(explain_rows), 512):
            stop = min(start + 512, len(explain_rows))
            rows = explain_rows[start:stop]
            exp = explainer(x[rows], check_additivity=True)
            chunk_phi = normalize_values(exp.values, len(rows), len(feature_names))
            base = np.asarray(exp.base_values)
            if base.ndim == 2:
                base = base[:, 1]
            base = np.broadcast_to(base.reshape(-1), (len(rows),))
            reconstructed = (base + chunk_phi.sum(axis=1) - center) / scale
            chunk_score = (model.decision_function(x[rows]) - center) / scale
            err = max(err, float(np.max(np.abs(reconstructed - chunk_score))))
            phi[start:stop] = chunk_phi
            actual[start:stop] = chunk_score
        if err > 2e-4:
            raise ValueError(f"SHAP additivity failure for seed={seed}: {err}")
        phi_total += phi / scale / 5.0
        score_total += actual / 5.0
        model_records.append({"seed": seed, "n_iter": int(model.n_iter_),
                              "max_additivity_error": err})
    return score_total, phi_total, model_records


def stable_pair_key(src_hash, dst_hash) -> str:
    raw = f"{src_hash}|{dst_hash}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def append_top_contributions(out: pd.DataFrame, values: np.ndarray,
                             feature_names: list[str], feature_values: np.ndarray,
                             prefix: str, n_top: int = 5) -> pd.DataFrame:
    for i in range(len(out)):
        order = np.argsort(np.abs(values[i]))[::-1][:n_top]
        for rank, feature_idx in enumerate(order, start=1):
            out.loc[out.index[i], f"{prefix}_top{rank}_feature"] = feature_names[feature_idx]
            out.loc[out.index[i], f"{prefix}_top{rank}_value"] = float(feature_values[i, feature_idx])
            out.loc[out.index[i], f"{prefix}_top{rank}_shap"] = float(values[i, feature_idx])
    return out


def pair_key_for_frame(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(
        [stable_pair_key(s, d) for s, d in zip(frame.src_ip_hash, frame.dst_ip_hash)],
        index=frame.index,
        dtype=str,
    )


def write_local_example(path: Path, row: pd.Series, prefix: str, title: str) -> None:
    items = []
    for rank in range(1, 6):
        feature = row.get(f"{prefix}_top{rank}_feature")
        impact = row.get(f"{prefix}_top{rank}_shap")
        value = row.get(f"{prefix}_top{rank}_value")
        if pd.isna(feature) or pd.isna(impact):
            continue
        items.append((str(feature), float(value), float(impact)))
    width, left, right, top, row_h = 1050, 300, 85, 90, 42
    height = top + row_h * max(1, len(items)) + 70
    bound = max((abs(x[2]) for x in items), default=1e-9) or 1e-9
    plot_w = width - left - right
    import html
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{width/2}" y="35" text-anchor="middle" font-family="Arial" font-size="19" font-weight="bold">{html.escape(title)}</text>',
             '<text x="15" y="62" font-family="Arial" font-size="12">Positive impact raises the pair score; negative impact lowers it.</text>']
    center = left + plot_w / 2
    parts.append(f'<line x1="{center}" y1="{top-8}" x2="{center}" y2="{top+row_h*len(items)}" stroke="#677386"/>')
    for i, (feature, value, impact) in enumerate(items):
        y = top + i*row_h
        parts.append(f'<text x="{left-12}" y="{y+19}" text-anchor="end" font-family="Arial" font-size="13">{html.escape(feature)} (value {value:.4g})</text>')
        length = abs(impact) / bound * (plot_w/2)
        x = center if impact >= 0 else center-length
        color = "#ca4b4b" if impact >= 0 else "#4777b7"
        parts.append(f'<rect x="{x:.1f}" y="{y}" width="{length:.1f}" height="24" rx="3" fill="{color}"/>')
        label_x = x+length+7 if impact >= 0 else x-7
        anchor = "start" if impact >= 0 else "end"
        parts.append(f'<text x="{label_x:.1f}" y="{y+17}" text-anchor="{anchor}" font-family="Arial" font-size="11">{impact:+.4g}</text>')
    parts.append(f'<text x="{center}" y="{height-18}" text-anchor="middle" font-family="Arial" font-size="12">SHAP contribution to normalized pair score</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p2", type=Path, required=True)
    ap.add_argument("--p4", type=Path, required=True)
    ap.add_argument("--p5", type=Path, required=True)
    ap.add_argument("--unified", type=Path, required=True)
    ap.add_argument("--salt", type=Path, required=True)
    ap.add_argument("--binetflow", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=ROOT / "experiments" / "shap_pair_local")
    ap.add_argument("--background", type=int, default=80)
    args = ap.parse_args()

    import exp9_push98 as e9
    from exp2_pair_beaconing import FEATS as PAIR_FEATS
    from exp7_doh_realiste import doh_perimeter, features as doh_features, hashed_public_doh
    from exp8_misses_combo import pairs_with_keys

    if not args.salt.is_file() or not args.binetflow.is_dir():
        raise FileNotFoundError("The original P2 salt and CTU-13 binetflow directory are required.")
    args.output.mkdir(parents=True, exist_ok=True)
    df = load_salma_data(args.p2, args.p4, args.p5, args.unified)
    e9.VIRUT_CC.clear()
    with redirect_stdout(StringIO()):
        e9.virut_check(df, str(args.salt), str(args.binetflow))

    # Same Exp11 pair aggregation, Virut CC qualification, features, and fit mask.
    web = df.loc[df.group.eq("web")].copy()
    p0 = pairs_with_keys(web)
    p0_keys = pd.Series(list(zip(p0.src_ip_hash, p0.dst_ip_hash)), index=p0.index)
    excluded = p0.family.isin(e9.EXCLUDED) | ((p0.family == "virut") & ~p0_keys.isin(e9.VIRUT_CC))
    pairs = p0.loc[~excluded].reset_index(drop=True)
    pair_features = [f for f in PAIR_FEATS if f != "iat_median"]
    xp = np.nan_to_num(pairs[pair_features].to_numpy("float32"), nan=-1.0, posinf=0.0, neginf=0.0)
    yp = pairs.label.to_numpy(dtype=int)
    pair_split = pairs.split.to_numpy()
    pair_test_rows = np.flatnonzero(pair_split == "test")
    pair_scores, pair_phi, pair_models = ensemble_score_and_shap(
        xp, yp, (pair_split == "train") | (pair_split == "val"), pair_test_rows,
        pair_features, args.background, [e9.MONO[f] for f in pair_features],
    )
    pair_display = xp[pair_test_rows]
    pair_out = pairs.iloc[pair_test_rows][
        ["src_ip_hash", "dst_ip_hash", "family", "label", "split", "n_conn"]
    ].copy().reset_index(drop=True)
    pair_out.insert(0, "pair_key", pair_key_for_frame(pair_out).to_numpy())
    pair_out["pair_score_normalized"] = pair_scores
    pair_out["threshold_status"] = "Exp11 uses 30 randomized calibration thresholds; no single deployment threshold is persisted."
    for j, name in enumerate(pair_features):
        pair_out[f"feature__{name}"] = pair_display[:, j]
        pair_out[f"shap__{name}"] = pair_phi[:, j]
    pair_out = append_top_contributions(pair_out, pair_phi, pair_features, pair_display, "pair")
    # Session-to-pair crosswalk lets the UI show that pair-level evidence covers these sessions.
    included_keys = set(zip(pairs.src_ip_hash, pairs.dst_ip_hash))
    session_map = web.loc[
        [key in included_keys for key in zip(web.src_ip_hash, web.dst_ip_hash)],
        ["session_id", "src_ip_hash", "dst_ip_hash", "family", "label", "split", "ts_start"],
    ].copy()
    session_map.insert(0, "pair_key", pair_key_for_frame(session_map).to_numpy())
    session_map.drop(columns=["src_ip_hash", "dst_ip_hash"]).to_csv(
        args.output / "shap_pair_session_map.csv", index=False
    )

    # Exact Exp11 DoH perimeter and per-session score; explain the max-scoring session per pair.
    doh = doh_perimeter(df, hashed_public_doh(str(args.salt))).reset_index(drop=True)
    doh_frame = doh_features(doh)
    doh_features_list = doh_frame.columns.tolist()
    xd = np.nan_to_num(doh_frame.to_numpy("float32"), nan=-1.0, posinf=0.0, neginf=0.0)
    yd = doh.label.to_numpy(dtype=int)
    doh_split = doh.split.to_numpy()
    all_doh_rows = np.arange(len(doh))
    doh_scores, doh_phi, doh_models = ensemble_score_and_shap(
        xd, yd, (doh_split == "train") | (doh_split == "val"), all_doh_rows,
        doh_features_list, args.background, None,
    )
    doh_out = doh[["session_id", "src_ip_hash", "dst_ip_hash", "family", "label", "split", "ts_start"]].copy().reset_index(drop=True)
    doh_out.insert(0, "pair_key", pair_key_for_frame(doh_out).to_numpy())
    doh_out = doh_out.drop(columns=["src_ip_hash", "dst_ip_hash"])
    doh_out["doh_session_score_normalized"] = doh_scores
    for j, name in enumerate(doh_features_list):
        doh_out[f"feature__{name}"] = xd[:, j]
        doh_out[f"shap__{name}"] = doh_phi[:, j]
    doh_out = append_top_contributions(doh_out, doh_phi, doh_features_list, xd, "doh")
    doh_out.to_csv(args.output / "shap_doh_session_local.csv", index=False)

    # Exp11 aggregates the maximum DoH session score across all splits for a pair.
    max_rows = doh_out.groupby("pair_key", sort=False)["doh_session_score_normalized"].idxmax()
    doh_max = doh_out.loc[max_rows].copy().rename(columns={
        "session_id": "doh_max_session_id",
        "split": "doh_max_session_split",
        "label": "doh_max_session_label",
        "ts_start": "doh_max_session_ts",
        "doh_session_score_normalized": "doh_pair_max_score_normalized",
    })
    doh_local_cols = [c for c in doh_max.columns if c.startswith(("doh_top", "shap__", "feature__"))]
    doh_max = doh_max[["pair_key", "doh_max_session_id", "doh_max_session_split",
                       "doh_max_session_label", "doh_max_session_ts",
                       "doh_pair_max_score_normalized", *doh_local_cols]]
    test_pair_keys = set(pair_out.pair_key)
    doh_max = doh_max.loc[doh_max.pair_key.isin(test_pair_keys)]

    # Preserve the final deterministic known-C2 reason separately from SHAP attributions.
    train_web = web.loc[web.split.eq("train")]
    known_c2 = set(train_web.loc[train_web.label.eq(1), "dst_ip_hash"]) - set(
        train_web.loc[train_web.label.eq(0), "dst_ip_hash"]
    )
    pair_destination = pairs.iloc[pair_test_rows].dst_ip_hash.to_numpy()
    pair_out["known_c2_destination_rule"] = pd.Series(pair_destination).isin(known_c2).to_numpy()
    pair_out = pair_out.drop(columns=["src_ip_hash", "dst_ip_hash"])
    pair_out.to_csv(args.output / "shap_pair_local.csv", index=False)
    explanations = pair_out.merge(doh_max, on="pair_key", how="left", validate="one_to_one")
    explanations["doh_max_source_note"] = "Maximum is selected over all available splits exactly as Exp11; inspect doh_max_session_split."
    explanations["explanation_scope"] = "Pair SHAP explains the pair model score; DoH SHAP explains the max-scoring session; known-C2 is a rule, not SHAP."
    explanations.to_csv(args.output / "shap_pair_alert_explanations.csv", index=False)

    # Create concrete local charts for the three highest pair scores among held-out C2 pairs.
    c2_examples = pair_out.loc[pair_out.label.eq(1)].nlargest(3, "pair_score_normalized")
    for i, (_, row) in enumerate(c2_examples.iterrows(), start=1):
        write_local_example(
            args.output / f"shap_pair_example_{i}.svg", row, "pair",
            f"Highest-scoring held-out C2 pair (example {i}; score={row.pair_score_normalized:.3f})",
        )

    summary = {
        "branch": "feature/farah-shap-alerts",
        "decision_unit": "source-destination pair, as in Exp11",
        "pair_model": {
            "test_pairs_explained": int(len(pair_out)),
            "c2_pairs": int(pair_out.label.sum()),
            "benign_pairs": int((pair_out.label == 0).sum()),
            "features": pair_features,
            "ensemble_members": pair_models,
            "threshold_note": "No single threshold is persisted; Exp11 reports 30 calibration draws. SHAP explains scores, not a fabricated alert verdict.",
        },
        "doh_model": {
            "all_sessions_explained": int(len(doh_out)),
            "comparison_sessions": int((doh_split == "test").sum()),
            "features": doh_features_list,
            "ensemble_members": doh_models,
            "aggregation": "Per-pair maximum score; local explanation points to the argmax session and its split.",
        },
        "known_c2_rule": {
            "known_destination_count": int(len(known_c2)),
            "test_pairs_flagged": int(pair_out.known_c2_destination_rule.sum()),
            "test_c2_pairs_flagged": int(((pair_out.known_c2_destination_rule) & (pair_out.label == 1)).sum()),
            "test_benign_pairs_flagged": int(((pair_out.known_c2_destination_rule) & (pair_out.label == 0)).sum()),
            "explanation": "Rule reason is stored separately; no SHAP values are assigned to it.",
        },
        "additivity_max_error": {
            "pair": max(m["max_additivity_error"] for m in pair_models),
            "doh": max(m["max_additivity_error"] for m in doh_models),
        },
        "outputs": [
            "shap_pair_local.csv", "shap_pair_session_map.csv", "shap_doh_session_local.csv",
            "shap_pair_alert_explanations.csv", "shap_pair_example_1.svg",
            "shap_pair_example_2.svg", "shap_pair_example_3.svg",
        ],
        "limitations": [
            "Local explanations describe model scores. Exp11 has no single persisted deployment threshold, so the report does not invent per-pair verdicts.",
            "DoH max selection is over all dataset splits as implemented in Exp11; the reported source split makes this visible.",
            "The known-C2 rule is a separate reason code and is not a learned feature attribution.",
        ],
    }
    (args.output / "shap_pair_local_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = f"""# Exp11 — Explications SHAP locales au niveau paire

## Résultat

L'unité du détecteur beaconing est la paire machine–serveur. Ce rapport calcule une explication locale pour chaque paire du lot de comparaison, puis rattache toutes ses sessions. Pour le détecteur DoH, il calcule une explication par session et sélectionne, pour chaque paire, la session qui fournit réellement le score maximum utilisé par Exp11.

- Paires du split comparaison expliquées : {len(pair_out)} ({int(pair_out.label.sum())} C2, {int((pair_out.label==0).sum())} bénignes).
- Sessions DoH expliquées : {len(doh_out)} au total; {int((doh_split == 'test').sum())} dans le split comparaison.
- Paires comparaison associées à une session du périmètre DoH : {int(joined.doh_max_session_id.notna().sum())}.
- Règle destinations C2 connues : {int(pair_out.known_c2_destination_rule.sum())} paires déclenchent ce motif ({int(((pair_out.known_c2_destination_rule) & (pair_out.label==1)).sum())} C2, {int(((pair_out.known_c2_destination_rule) & (pair_out.label==0)).sum())} bénignes).
- Erreur maximale d'additivité SHAP : paire {max(m['max_additivity_error'] for m in pair_models):.2e}; DoH {max(m['max_additivity_error'] for m in doh_models):.2e}.

## Comment lire une explication

- `shap_pair_alert_explanations.csv` contient une ligne par paire. `pair_score_normalized` est le score de l'ensemble pair-level. Les colonnes `feature__*` donnent les valeurs utilisées par le modèle; `shap__*` donne leurs contributions signées; `pair_top*` résume les cinq plus fortes.
- `doh_max_session_id`, `doh_max_session_split` et `doh_pair_max_score_normalized` identifient la session DoH maximale et son origine. Les colonnes `doh_top*` donnent ses facteurs SHAP locaux. Le maximum est recherché parmi toutes les partitions, comme dans le code Exp11; le split source est donc affiché.
- `known_c2_destination_rule` est une raison déterministe distincte. Aucune contribution SHAP artificielle ne lui est attribuée.
- Exp11 rapporte 30 calibrations aléatoires (et plusieurs cibles FPR), sans seuil de déploiement unique sauvegardé. Les sorties donnent donc des scores et des contributions; elles n'inventent pas un verdict binaire par paire.
- Les SVG `shap_pair_example_1..3.svg` illustrent les trois paires C2 de comparaison ayant les scores de modèle les plus élevés. Elles ne sont pas présentées comme des alertes fixes.

Le fichier `shap_pair_session_map.csv` relie les `session_id` à leur `pair_key`. Les IP ne sont pas exposées dans les livrables; `pair_key` est un identifiant dérivé des empreintes pseudonymisées P2.

## Reproduction

Depuis la racine du dépôt :

```powershell
$env:PYTHONPATH = "C:\\Users\\pc\\Documents\\c2-detection\\.venv\\p7-test-deps"
python .worktrees\\farah-shap-alerts\\experiments\\shap_pair_alerts.py `
  --p2 new/P2_output `
  --p4 new/P4_output/features_dns.parquet `
  --p5 C:\\Users\\pc\\Downloads\\c2-experiments\\c2-experiments\\p5_features_tls_seq\\output `
  --unified new/P2_output/sessions_unified.parquet `
  --salt C:\\Users\\pc\\Downloads\\secret_salt.txt `
  --binetflow C:\\Users\\pc\\Downloads\\projet-c2-zip\\projet-c2-P2\\data\\extracted\\ctu13\\binetflow `
  --output .worktrees\\farah-shap-alerts\\experiments\\shap_pair_local
```

Le calcul est hors ligne et n'est pas appelé par Streamlit. Aucun modèle, seuil, label ou split n'est modifié.
"""
    (args.output / "shap_pair_local_report.md").write_text(md, encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Output:", args.output)


if __name__ == "__main__":
    main()
