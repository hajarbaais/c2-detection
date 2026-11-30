"""Offline SHAP report for Salma's DNS folds and Exp11 web HGB ensembles.

This is a sidecar analysis: it never imports or changes the live P7 pipeline.
Salma's experiments did not persist fitted estimators, so the exact Exp5/Exp11
HGB configurations are refit on their original train+validation rows. Only
comparison rows are explained; development benign rows form the SHAP background.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from html import escape
from io import StringIO
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "p6_models" / "scripts"))
sys.path.insert(0, str(ROOT / "p6_models" / "evaluation"))
sys.path.insert(0, str(ROOT / "experiments"))
from p6_common import feature_columns, load_dataset, to_matrix  # noqa: E402
from p6_08_feature_fusion import seq_summary  # noqa: E402

SEED = 42
HGB_PARAMS = dict(
    max_iter=600,
    learning_rate=0.05,
    max_leaf_nodes=31,
    l2_regularization=1.0,
    class_weight="balanced",
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=30,
)


def load_salma_data(p2: Path, p4: Path, p5: Path, unified: Path) -> pd.DataFrame:
    # Keep exactly the P6/Exp5 joins and train-fitted TLS reference calculation.
    df = load_dataset(p2, features_path=p4, p5=p5)
    df = df.merge(seq_summary(p5), on="session_id", how="left")
    flag = pd.read_parquet(unified, columns=["session_id", "ctu13_broad_label"])
    df = df.merge(flag, on="session_id", how="left")
    df["ctu13_broad_label"] = df["ctu13_broad_label"].fillna(False)
    return df.loc[~((df.label == 1) & df.ctu13_broad_label)].reset_index(drop=True)


def grouped_folds(g: pd.DataFrame) -> list[np.ndarray]:
    files = np.array(sorted(g.loc[g.label.eq(1), "file"].unique()))
    rng = np.random.default_rng(SEED)
    rng.shuffle(files)
    return [np.asarray(x) for x in np.array_split(files, 6)]


def fold_split(g: pd.DataFrame, held_files: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sp = g.split.to_numpy(copy=True)
    c2 = g.label.to_numpy() == 1
    held = c2 & g.file.isin(held_files).to_numpy()
    outside = c2 & ~held
    sp[outside] = np.where(sp[outside] == "test", "train", sp[outside])
    sp[held] = "test"
    return sp, held


def select_explained(g: pd.DataFrame, held: np.ndarray, benign_per_fold: int) -> np.ndarray:
    pos = np.flatnonzero(held)
    neg = np.flatnonzero(g.split.eq("test").to_numpy() & g.label.eq(0).to_numpy())
    rng = np.random.default_rng(SEED + int(g.file.astype(str).str.len().sum()))
    if len(neg) > benign_per_fold:
        neg = np.sort(rng.choice(neg, size=benign_per_fold, replace=False))
    return np.concatenate([pos, neg])


def normalize_values(values, n_rows: int, n_features: int) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim == 3:
        # Binary sklearn classifiers may expose [samples, features, classes].
        arr = arr[:, :, 1]
    if arr.shape != (n_rows, n_features):
        raise ValueError(f"Unexpected SHAP shape {arr.shape}; expected {(n_rows, n_features)}")
    return arr


def target_groups(features: list[str]) -> dict[str, list[str]]:
    low = {f: f.lower() for f in features}
    return {
        "dns_entropy": [f for f, n in low.items() if "entropy" in n],
        "inter_arrival": [f for f, n in low.items() if "iat" in n or "inter_arrival" in n],
        "periodicity_jitter": [f for f, n in low.items() if any(k in n for k in ("period", "jitter", "beacon"))],
    }


def make_rankings(feature_names: list[str], values: np.ndarray) -> list[dict]:
    mean_abs = np.abs(values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    return [
        {"rank": rank, "feature": feature_names[idx], "mean_abs_shap": float(mean_abs[idx]),
         "mean_shap": float(values[:, idx].mean())}
        for rank, idx in enumerate(order, start=1)
    ]


def explain_hgb_ensemble(
    x: np.ndarray,
    y: np.ndarray,
    fit_mask: np.ndarray,
    explain_rows: np.ndarray,
    feature_names: list[str],
    output_scale: str,
    monotonic: list[int] | None = None,
    background_size: int = 80,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Explain e9.gbm's mean train-normalized score as the mean of TreeSHAPs."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    fit_benign = np.flatnonzero(fit_mask & (y == 0))
    rng = np.random.default_rng(SEED)
    if len(fit_benign) > background_size:
        fit_benign = np.sort(rng.choice(fit_benign, size=background_size, replace=False))
    background = x[fit_benign]
    total_values = np.zeros((len(explain_rows), len(feature_names)), dtype=np.float64)
    details = []
    for seed in [42, 43, 44, 45, 46]:
        model = HistGradientBoostingClassifier(
            **HGB_PARAMS, random_state=seed,
            monotonic_cst=monotonic,
        )
        model.fit(x[fit_mask], y[fit_mask].astype(int))
        fit_scores = model.decision_function(x[fit_mask])
        score_mean = float(fit_scores.mean())
        score_std = float(fit_scores.std() + 1e-9)
        explainer = shap.TreeExplainer(
            model, data=background, feature_perturbation="interventional", model_output="raw"
        )
        explanation = explainer(x[explain_rows], check_additivity=True)
        phi = normalize_values(explanation.values, len(explain_rows), len(feature_names))
        base = np.asarray(explanation.base_values)
        if base.ndim == 2:
            base = base[:, 1]
        base = np.broadcast_to(base.reshape(-1), (len(explain_rows),))
        reconstructed = (base + phi.sum(axis=1) - score_mean) / score_std
        expected = (model.decision_function(x[explain_rows]) - score_mean) / score_std
        max_error = float(np.max(np.abs(reconstructed - expected)))
        if max_error > 2e-4:
            raise ValueError(f"Normalized ensemble member {seed} SHAP additivity error: {max_error}")
        total_values += phi / score_std / 5.0
        details.append({"seed": seed, "n_iter": int(model.n_iter_), "normalization_mean": score_mean,
                        "normalization_std": score_std, "max_additivity_error": max_error,
                        "explainer": "TreeExplainer"})
    return total_values, background, details


def balanced_test_rows(y: np.ndarray, test_mask: np.ndarray, max_per_class: int = 200) -> np.ndarray:
    selected = []
    rng = np.random.default_rng(SEED)
    for label in (1, 0):
        candidates = np.flatnonzero(test_mask & (y == label))
        if len(candidates) > max_per_class:
            candidates = np.sort(rng.choice(candidates, max_per_class, replace=False))
        selected.extend(candidates.tolist())
    return np.asarray(selected, dtype=int)


def explain_web_final(df: pd.DataFrame, salt_file: Path, binetflow: Path,
                      out_dir: Path, background_size: int) -> dict:
    """Explain the two exact Exp11 learned score components; report known-C2 as a rule."""
    import exp9_push98 as e9
    from exp2_pair_beaconing import FEATS as PAIR_FEATS
    from exp7_doh_realiste import doh_perimeter, features as doh_features, hashed_public_doh
    from exp8_misses_combo import pairs_with_keys

    e9.VIRUT_CC.clear()
    with redirect_stdout(StringIO()):
        e9.virut_check(df, str(salt_file), str(binetflow))
    web = df.loc[df.group.eq("web")].copy()
    p0 = pairs_with_keys(web)
    pair_keys = pd.Series(list(zip(p0.src_ip_hash, p0.dst_ip_hash)), index=p0.index)
    drop = p0.family.isin(e9.EXCLUDED) | ((p0.family == "virut") & ~pair_keys.isin(e9.VIRUT_CC))
    pairs = p0.loc[~drop].reset_index(drop=True)
    pair_features = [f for f in PAIR_FEATS if f != "iat_median"]
    xp = np.nan_to_num(pairs[pair_features].to_numpy("float32"), nan=-1.0,
                       posinf=0.0, neginf=0.0)
    yp = pairs.label.to_numpy(dtype=int)
    sp = pairs.split.to_numpy()
    pair_test = balanced_test_rows(yp, sp == "test")
    pair_phi, pair_bg, pair_models = explain_hgb_ensemble(
        xp, yp, (sp == "train") | (sp == "val"), pair_test, pair_features,
        "mean standardized decision_function", [e9.MONO[c] for c in pair_features], background_size,
    )
    pair_display = pd.DataFrame(xp[pair_test], columns=pair_features)
    pair_rank = make_rankings(pair_features, pair_phi)
    pd.DataFrame(pair_rank).to_csv(out_dir / "shap_web_pair_importance.csv", index=False)
    pair_values = pd.DataFrame(pair_phi, columns=[f"shap__{c}" for c in pair_features])
    pair_values.insert(0, "label", yp[pair_test])
    pair_values.to_csv(out_dir / "shap_web_pair_heldout_values.csv", index=False)
    save_bar_svg(out_dir / "shap_web_pair_global_bar.svg", pair_rank, 20,
                 "Feature importance — SHAP (Exp11 pair HGB ensemble)")
    save_beeswarm_svg(out_dir / "shap_web_pair_beeswarm.svg", pair_phi, pair_display, pair_rank, 20,
                      "SHAP beeswarm (Exp11 pair HGB ensemble)")
    for key, feature in (("inter_arrival", "iat_cv"), ("beacon", "beacon_score")):
        if feature in pair_features:
            save_dependence_svg(out_dir / f"shap_web_pair_{key}.svg", feature, pair_phi,
                                pair_display, f"SHAP dependence — {feature} (Exp11 pair score)")

    d = doh_perimeter(df, hashed_public_doh(str(salt_file))).reset_index(drop=True)
    doh_frame = doh_features(d)
    doh_features_list = doh_frame.columns.tolist()
    xd = np.nan_to_num(doh_frame.to_numpy("float32"), nan=-1.0, posinf=0.0, neginf=0.0)
    yd = d.label.to_numpy(dtype=int)
    spd = d.split.to_numpy()
    doh_test = balanced_test_rows(yd, spd == "test")
    doh_phi, doh_bg, doh_models = explain_hgb_ensemble(
        xd, yd, (spd == "train") | (spd == "val"), doh_test, doh_features_list,
        "mean standardized decision_function", None, background_size,
    )
    doh_display = pd.DataFrame(xd[doh_test], columns=doh_features_list)
    doh_rank = make_rankings(doh_features_list, doh_phi)
    pd.DataFrame(doh_rank).to_csv(out_dir / "shap_web_doh_importance.csv", index=False)
    doh_values = pd.DataFrame(doh_phi, columns=[f"shap__{c}" for c in doh_features_list])
    doh_values.insert(0, "label", yd[doh_test])
    doh_values.to_csv(out_dir / "shap_web_doh_heldout_values.csv", index=False)
    save_bar_svg(out_dir / "shap_web_doh_global_bar.svg", doh_rank, 20,
                 "Feature importance — SHAP (Exp11 DoH HGB ensemble)")
    save_beeswarm_svg(out_dir / "shap_web_doh_beeswarm.svg", doh_phi, doh_display, doh_rank, 20,
                      "SHAP beeswarm (Exp11 DoH HGB ensemble)")

    train = web.loc[web.split.eq("train")]
    known_c2 = set(train.loc[train.label.eq(1), "dst_ip_hash"]) - set(
        train.loc[train.label.eq(0), "dst_ip_hash"]
    )
    intel = pairs.dst_ip_hash.isin(known_c2).to_numpy()
    pair_test_mask = sp == "test"
    return {
        "status": "EXPLAINED_COMPONENTS_EXACT_RECONSTRUCTION",
        "pair_model": {
            "model": "five HistGradientBoostingClassifier; normalized decision_function mean, Exp11 pair scope and monotonic constraints",
            "features": pair_features,
            "samples_explained": int(len(pair_test)),
            "positive_samples": int(yp[pair_test].sum()),
            "benign_samples": int((yp[pair_test] == 0).sum()),
            "top_features": pair_rank[:10],
            "feature_rankings": pair_rank,
            "target_features": {name: next((r for r in pair_rank if r["feature"] == name), None)
                                for name in ("iat_cv", "beacon_score", "span_h")},
            "models": pair_models,
            "test_population": {"pairs": int((sp == "test").sum()),
                                "c2": int(((sp == "test") & (yp == 1)).sum()),
                                "benign": int(((sp == "test") & (yp == 0)).sum())},
        },
        "doh_model": {
            "model": "five HistGradientBoostingClassifier; normalized decision_function mean; Exp11 realistic resolver perimeter",
            "features": doh_features_list,
            "samples_explained": int(len(doh_test)),
            "positive_samples": int(yd[doh_test].sum()),
            "benign_samples": int((yd[doh_test] == 0).sum()),
            "top_features": doh_rank[:10],
            "feature_rankings": doh_rank,
            "target_features": {name: next((r for r in doh_rank if r["feature"] == name), None)
                                for name in ("seq_log_dt_mean", "seq_log_dt_std", "seq_log_dt_max")},
            "models": doh_models,
            "test_population": {"sessions": int((spd == "test").sum()),
                                "c2": int(((spd == "test") & (yd == 1)).sum()),
                                "benign": int(((spd == "test") & (yd == 0)).sum())},
        },
        "known_c2_rule": {
            "explanation": "Rule-based reason code; not a fitted model, so SHAP is not applicable.",
            "known_destination_count": int(len(known_c2)),
            "test_pairs_flagged": int((intel & pair_test_mask).sum()),
            "test_c2_flagged": int((intel & pair_test_mask & (yp == 1)).sum()),
            "test_benign_flagged": int((intel & pair_test_mask & (yp == 0)).sum()),
        },
        "resolver_perimeter": {"public_doh_hashes": int(len(hashed_public_doh(str(salt_file)))),
                               "doh_test_sessions": int((spd == "test").sum())},
    }


def svg_text(x: float, y: float, value: str, size: int = 13, color: str = "#202938",
             anchor: str = "start", weight: str = "normal") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial,sans-serif" '
            f'font-size="{size}px" fill="{color}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{escape(value)}</text>')


def save_bar_svg(path: Path, ranked: list[dict], limit: int, title: str) -> None:
    rows = ranked[:limit]
    width, left, right, row_h, top = 1100, 300, 60, 30, 90
    height = top + row_h * len(rows) + 75
    plot_w = width - left - right
    max_v = max((r["mean_abs_shap"] for r in rows), default=1.0) or 1.0
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             svg_text(width / 2, 38, title, 22, weight="bold", anchor="middle")]
    for i, row in enumerate(rows):
        y = top + i * row_h
        v = row["mean_abs_shap"]
        parts.append(svg_text(left - 12, y + 18, row["feature"], 13, anchor="end"))
        parts.append(f'<rect x="{left}" y="{y+3}" width="{plot_w*v/max_v:.2f}" height="19" rx="3" fill="#4056A1"/>')
        parts.append(svg_text(left + plot_w*v/max_v + 8, y + 18, f"{v:.4g}", 11, color="#455166"))
    for k in range(6):
        x = left + plot_w * k / 5
        parts.extend([f'<line x1="{x:.1f}" y1="{top-5}" x2="{x:.1f}" y2="{top+len(rows)*row_h}" stroke="#e4e8ef"/>',
                      svg_text(x, height - 24, f"{max_v*k/5:.3g}", 11, color="#596579", anchor="middle")])
    parts.append(svg_text(left + plot_w/2, height - 4, "Mean absolute SHAP value (probability scale)", 12, anchor="middle"))
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def save_beeswarm_svg(path: Path, values: np.ndarray, matrix: pd.DataFrame,
                      ranked: list[dict], limit: int, title: str) -> None:
    rows = ranked[:limit]
    width, left, right, row_h, top = 1200, 300, 65, 32, 85
    height = top + row_h * len(rows) + 70
    plot_w = width - left - right
    chosen = [r["feature"] for r in rows]
    ids = [matrix.columns.get_loc(n) for n in chosen]
    subset = values[:, ids]
    bound = float(np.nanpercentile(np.abs(subset), 98)) or 1.0
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             svg_text(width/2, 35, title, 21, weight="bold", anchor="middle")]
    rng = np.random.default_rng(SEED)
    for ridx, feat_id in enumerate(ids):
        y0 = top + ridx * row_h + row_h/2
        name = chosen[ridx]
        feat_values = matrix[name].to_numpy(dtype=float)
        lo, hi = np.nanpercentile(feat_values, [5, 95])
        den = max(float(hi - lo), 1e-12)
        normalized = np.clip((feat_values - lo) / den, 0, 1)
        shap_values = np.clip(values[:, feat_id], -bound, bound)
        xs = left + (shap_values + bound) / (2*bound) * plot_w
        jitter = rng.uniform(-row_h*0.38, row_h*0.38, len(xs))
        for px, jy, c in zip(xs, jitter, normalized):
            red = int(55 + 190*c)
            blue = int(225 - 160*c)
            green = int(115 - 35*c)
            parts.append(f'<circle cx="{px:.1f}" cy="{y0+jy:.1f}" r="3" fill="#{red:02x}{green:02x}{blue:02x}" fill-opacity="0.64"/>')
        parts.append(svg_text(left-12, y0+4, name, 12, anchor="end"))
    center = left + plot_w/2
    for k in range(5):
        x = left + plot_w*k/4
        value = -bound + 2*bound*k/4
        parts.extend([f'<line x1="{x:.1f}" y1="{top-5}" x2="{x:.1f}" y2="{top+len(rows)*row_h}" stroke="{"#aab3c2" if k==2 else "#e4e8ef"}"/>',
                      svg_text(x, height-25, f"{value:.3g}", 11, color="#596579", anchor="middle")])
    parts.extend([svg_text(center, height-4, "SHAP value (change in P(C2))", 12, anchor="middle"),
                  '<circle cx="880" cy="58" r="5" fill="#3791d1"/>', svg_text(891, 62, "low feature value", 11),
                  '<circle cx="1015" cy="58" r="5" fill="#e84d37"/>', svg_text(1026, 62, "high feature value", 11), "</svg>"])
    path.write_text("\n".join(parts), encoding="utf-8")


def save_dependence_svg(path: Path, feature: str, values: np.ndarray,
                        matrix: pd.DataFrame, title: str) -> None:
    width, height, left, right, top, bottom = 1000, 650, 95, 45, 75, 85
    xval = matrix[feature].to_numpy(dtype=float)
    yval = values[:, matrix.columns.get_loc(feature)]
    xlo, xhi = np.nanpercentile(xval, [1, 99])
    ybound = float(np.nanpercentile(np.abs(yval), 99)) or 1e-6
    if xhi <= xlo:
        xhi = xlo + 1.0
    plot_w, plot_h = width-left-right, height-top-bottom
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             svg_text(width/2, 36, title, 20, weight="bold", anchor="middle"),
             f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="white" stroke="#687386"/>']
    rng = np.random.default_rng(SEED)
    for xv, yv in zip(xval, yval):
        px = left + np.clip((xv-xlo)/(xhi-xlo), 0, 1)*plot_w
        py = top + (1-np.clip((yv+ybound)/(2*ybound),0,1))*plot_h
        parts.append(f'<circle cx="{px:.1f}" cy="{py+rng.uniform(-2,2):.1f}" r="3.5" fill="#4056A1" fill-opacity="0.55"/>')
    zero_y = top + plot_h/2
    parts.append(f'<line x1="{left}" y1="{zero_y:.1f}" x2="{left+plot_w}" y2="{zero_y:.1f}" stroke="#d35353" stroke-dasharray="5,4"/>')
    parts.extend([svg_text(left+plot_w/2, height-30, feature, 13, anchor="middle"),
                  f'<text x="24" y="{top+plot_h/2}" font-family="Arial,sans-serif" font-size="13" fill="#202938" text-anchor="middle" transform="rotate(-90 24 {top+plot_h/2})">SHAP value (P(C2))</text>',
                  svg_text(left, height-8, f"{xlo:.3g}", 11), svg_text(left+plot_w, height-8, f"{xhi:.3g}", 11, anchor="end"), "</svg>"])
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p2", type=Path, required=True, help="P2 output directory")
    ap.add_argument("--p4", type=Path, required=True, help="P4 features_dns.parquet")
    ap.add_argument("--p5", type=Path, required=True, help="P5 output directory with TLS and sequence artifacts")
    ap.add_argument("--unified", type=Path, required=True, help="P3 sessions_unified.parquet")
    ap.add_argument("--output", type=Path, default=ROOT / "experiments" / "shap_results")
    ap.add_argument("--salt", type=Path, help="original P2 salt for exact Exp11 Virut/DoH perimeter")
    ap.add_argument("--binetflow", type=Path, help="CTU-13 binetflow directory used by Exp11")
    ap.add_argument("--background", type=int, default=80)
    ap.add_argument("--benign-per-fold", type=int, default=40)
    ap.add_argument("--max-display", type=int, default=20)
    args = ap.parse_args()

    data = load_salma_data(args.p2, args.p4, args.p5, args.unified)
    dns = data.loc[data.group.eq("dns")].copy().reset_index(drop=True)
    seq_cols = [c for c in dns.columns if c.startswith("seq_")]
    static_cols = feature_columns(data, "dns", with_p5=True)
    x_static = to_matrix(dns, static_cols).astype("float32")
    x_seq = dns[seq_cols].to_numpy("float32")
    x_seq = np.nan_to_num(x_seq, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.concatenate([x_static, x_seq], axis=1)
    feature_names = static_cols + seq_cols
    labels = dns.label.to_numpy(dtype=np.float32)
    folds = grouped_folds(dns)
    args.output.mkdir(parents=True, exist_ok=True)

    all_values: list[np.ndarray] = []
    all_x: list[pd.DataFrame] = []
    all_y: list[np.ndarray] = []
    fold_details = []
    for fold_idx, held_files in enumerate(folds, start=1):
        split, held = fold_split(dns, held_files)
        fit = (split == "train") | (split == "val")
        if len(np.unique(labels[fit])) != 2:
            raise ValueError(f"Fold {fold_idx} training rows do not contain both labels")
        model = HistGradientBoostingClassifier(random_state=SEED, **HGB_PARAMS)
        model.fit(x[fit], labels[fit].astype(int))

        # The held-out DNS attack capture(s) plus a fixed-size benign test sample.
        explained_rows = select_explained(dns, held, args.benign_per_fold)
        bg_idx = np.flatnonzero(fit & (labels == 0))
        rng = np.random.default_rng(SEED + fold_idx)
        if len(bg_idx) > args.background:
            bg_idx = np.sort(rng.choice(bg_idx, size=args.background, replace=False))
        explainer = shap.TreeExplainer(
            model,
            data=x[bg_idx],
            feature_perturbation="interventional",
            model_output="probability",
        )
        explanation = explainer(x[explained_rows], check_additivity=True)
        values = normalize_values(explanation.values, len(explained_rows), len(feature_names))
        all_values.append(values)
        all_x.append(pd.DataFrame(x[explained_rows], columns=feature_names))
        all_y.append(labels[explained_rows].astype(int))
        fold_details.append({
            "fold": fold_idx,
            "held_out_positive_files": [str(v) for v in held_files],
            "fit_sessions": int(fit.sum()),
            "explained_positive": int(labels[explained_rows].sum()),
            "explained_benign": int((labels[explained_rows] == 0).sum()),
            "estimator_iterations": int(model.n_iter_),
            "explainer": "TreeExplainer",
            "output_scale": "positive-class probability",
        })
        print(f"fold {fold_idx}/6: SHAP {len(explained_rows)} lignes; C2={int(labels[explained_rows].sum())}")

    values = np.concatenate(all_values, axis=0)
    x_display = pd.concat(all_x, ignore_index=True)
    y_display = np.concatenate(all_y)
    mean_abs = np.abs(values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    ranked = [
        {"rank": rank, "feature": feature_names[idx], "mean_abs_shap": float(mean_abs[idx]),
         "mean_shap": float(values[:, idx].mean())}
        for rank, idx in enumerate(order, start=1)
    ]
    rank_by_name = {row["feature"]: row for row in ranked}
    groups = target_groups(feature_names)
    jitter_features = [f for f in feature_names if "jitter" in f.lower()]
    target_results = {}
    for group, names in groups.items():
        target_results[group] = {
            "available": bool(names),
            "features": [rank_by_name[name] for name in names],
            "best_rank": min((rank_by_name[name]["rank"] for name in names), default=None),
            "best_feature": min(names, key=lambda n: rank_by_name[n]["rank"]) if names else None,
            "explicit_jitter_feature_present": bool(jitter_features),
            "explicit_jitter_features": jitter_features,
        }

    # SVG charts are rendered locally without adding matplotlib to this environment.
    save_bar_svg(args.output / "shap_global_bar.svg", ranked, args.max_display,
                 "Feature importance — SHAP (DNS, HGB grouped CV)")
    save_beeswarm_svg(args.output / "shap_beeswarm.svg", values, x_display, ranked,
                      args.max_display, "SHAP beeswarm (DNS, held-out capture groups)")

    plot_features = {
        "dns_entropy": groups["dns_entropy"],
        "inter_arrival": groups["inter_arrival"],
        "periodicity_jitter": groups["periodicity_jitter"],
    }
    for category, names in plot_features.items():
        if not names:
            continue
        best = min(names, key=lambda n: rank_by_name[n]["rank"])
        save_dependence_svg(args.output / f"shap_{category}.svg", best, values,
                            x_display, f"SHAP dependence — {best} (DNS, contribution à P(C2))")

    pd.DataFrame(ranked).to_csv(args.output / "shap_feature_importance.csv", index=False)
    session_shap = pd.DataFrame(values, columns=[f"shap__{c}" for c in feature_names])
    session_shap.insert(0, "label", y_display)
    session_shap.to_csv(args.output / "shap_heldout_values.csv", index=False)
    report = {
        "model": "HistGradientBoostingClassifier from Exp5 score('gbm'), reconstructed per DNS capture-group fold",
        "branch_base": "origin/feature/salma-experiments at 52eca00",
        "reconstruction_note": "No fitted Salma HGB estimator was saved; exact script parameters and six DNS file folds were refit for offline XAI. This does not alter the saved evaluation results.",
        "explainer": "TreeExplainer interventional; SHAP values sum to positive-class predict_proba",
        "samples_explained": int(len(values)),
        "positive_samples": int(y_display.sum()),
        "benign_samples": int((y_display == 0).sum()),
        "features": feature_names,
        "top_features": ranked[:10],
        "feature_rankings": ranked,
        "target_features": target_results,
        "folds": fold_details,
        "web_final": {
            "status": "NOT_EXPLAINED_EXACTLY",
            "pipeline_from_exp11": [
                "five HistGradientBoosting pair models averaged after train-score normalization",
                "five HistGradientBoosting DoH models averaged after train-score normalization",
                "known-C2 destination intelligence rule",
            ],
            "saved_estimators_found": False,
            "missing_for_exact_reconstruction": [
                "original P2 salt used to join hashed endpoints to CTU-13 binetflow Virut CC annotations and hash public DoH resolver IPs",
                "the Exp11 fitted model objects/checkpoints (the script does not save them)",
            ],
        },
        "dns_final_rule": {
            "status": "RULE_OUTSIDE_SHAP_MODEL",
            "description": "RESULTATS_SALMA.md states that the 42/42 DNS result uses same-domain blocking; SHAP below explains the HGB component only, not that deterministic rule.",
        },
        "limitations": [
            "This explains the DNS HGB component, not the separate deterministic same-domain block rule described in RESULTATS_SALMA.md.",
            "The final web Exp11 decision is a union of pair-HGB, DoH-HGB and known-C2 intelligence; its trained estimators were not persisted.",
            "Exact Virut relabeling and public-DoH resolver matching require the original P2 salt, which was not found locally; therefore no exact final-web SHAP claim is made.",
            "Global mean absolute SHAP importance is an association with this fitted model and dataset, not causal evidence.",
        ],
    }
    if (args.salt is None) != (args.binetflow is None):
        raise ValueError("Pass both --salt and --binetflow to explain the exact Exp11 web components.")
    if args.salt is not None:
        if not args.salt.is_file() or not args.binetflow.is_dir():
            raise FileNotFoundError("Salt file or binetflow directory does not exist.")
        report["web_final"] = explain_web_final(data, args.salt, args.binetflow,
                                                args.output, args.background)
        (args.output / "shap_web_report.json").write_text(
            json.dumps(report["web_final"], indent=2, ensure_ascii=False), encoding="utf-8"
        )
        report["limitations"] = [
            "The web SHAP results explain Exp11's two learned score components; the known-C2 destination intelligence is a separate deterministic rule, listed separately.",
            "The Exp11 estimators were not persisted; the exact code, seeds, scope, features and train/validation masks were refit for offline XAI.",
            "Global mean absolute SHAP importance describes these fitted models and available captures; it is not causal evidence or proof of generalization.",
            "The DNS same-domain block rule remains outside the HGB SHAP explanation.",
        ]
    (args.output / "shap_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Top 10 SHAP DNS:")
    for row in ranked[:10]:
        print(f"{row['rank']:2}. {row['feature']}: mean|SHAP|={row['mean_abs_shap']:.6f}; mean SHAP={row['mean_shap']:+.6f}")
    print("Targets:", json.dumps(target_results, ensure_ascii=False))
    if "web_final" in report:
        print("Web pair top 10:", json.dumps(report["web_final"]["pair_model"]["top_features"], ensure_ascii=False))
        print("Web DoH top 10:", json.dumps(report["web_final"]["doh_model"]["top_features"], ensure_ascii=False))
        print("Known-C2 rule:", json.dumps(report["web_final"]["known_c2_rule"], ensure_ascii=False))
    print("Output:", args.output)


if __name__ == "__main__":
    main()
