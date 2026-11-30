"""Entraine et SAUVEGARDE les detecteurs de Salma pour le pipeline P7 (niveau 1 : web + DNS).

Les scripts exp5/exp6 entrainent ET evaluent en un coup (mode recherche) : ils ne sauvegardent
aucun modele reutilisable. Ce script reprend EXACTEMENT leurs features et leur modele
(gradient boosting x5, PAIR_FEATS + reputation pour le web ; features P4 pour le DNS), puis ecrit
des artefacts chargeables par p7_app_demo/pipeline.py :

    p6_models/models/gbm_web.joblib   paire (gbm_x5) + reputation de destination + seuil calibre
    p6_models/models/gbm_dns.joblib   entropie/rythme DNS (gbm_x5) + seuil calibre

Le seuil est calibre sur le BENIN de validation uniquement (deployable : pas de fuite du test).
Le recall / FPR sur le test est imprime pour controle.

Usage :
  python -I experiments/train_pipeline_detectors.py --p2 <P2> --unified <sessions_unified.parquet>
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_exp  # noqa: E402
from common_exp import REPO, add_common_args, feature_columns, load_all, threshold_at_fpr, to_matrix, wilson_ci  # noqa: E402
from exp2_pair_beaconing import FEATS as PAIR_FEATS, MINC, build_pairs  # noqa: E402

MODELS_DIR = REPO / "p6_models" / "models"
EXCLUDED = ["neris", "rbot", "cobaltstrike"]   # perimetre declare (justifie dans RESULTATS_SALMA.md)
SEEDS = [42, 43, 44, 45, 46]                    # ensemble x5


def fit_gbm_ensemble(X, y, fit, seeds=SEEDS):
    """Entraine un ensemble de HistGradientBoosting (memes hyperparametres que exp5/exp6).

    Renvoie (models, norms) ou norms[i] = (moyenne, ecart-type) du decision_function sur le fit,
    pour normaliser chaque modele a la meme echelle avant la moyenne (comme dans exp6.gbm_scores).
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    models, norms = [], []
    for sd in seeds:
        clf = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.05, max_leaf_nodes=31,
                                             l2_regularization=1.0, class_weight="balanced",
                                             early_stopping=True, validation_fraction=0.15,
                                             n_iter_no_change=30, random_state=sd)
        clf.fit(X[fit], y[fit])
        s = clf.decision_function(X[fit])
        models.append(clf)
        norms.append((float(s.mean()), float(s.std() + 1e-9)))
    return models, norms


def ensemble_score(models, norms, X):
    """Score d'un ensemble sauvegarde : moyenne des decision_function normalises."""
    return np.mean([(m.decision_function(X) - mu) / sd for m, (mu, sd) in zip(models, norms)], axis=0)


def calibrate(s, y, sp, target, seed=42):
    """Seuil deployable (methode exp5/exp6) : calib = val benin + moitie du test benin ;
    FPR honnete mesuree sur l'AUTRE moitie du test benin. Beaucoup plus stable que val seul."""
    val_b = np.flatnonzero((sp == "val") & (y == 0))
    teb = np.flatnonzero((sp == "test") & (y == 0))
    np.random.default_rng(seed).shuffle(teb)
    h = len(teb) // 2
    calib = np.concatenate([val_b, teb[:h]])
    thr = float(threshold_at_fpr(s[calib], target))
    return thr, teb[h:]   # seuil + benin de test tenu a l'ecart (pour le controle)


def train_web(df, fpr_target):
    print("\n==================== WEB (paire + reputation, gbm_x5) ====================")
    web = df[df.group == "web"].copy()
    tb = web[(web.split == "train") & (web.label == 0)]
    dst_rep = tb.groupby("dst_ip_hash")["src_ip_hash"].nunique()     # reputation : BENIN du train
    P = build_pairs(web, dst_rep)
    P = P[~P.family.isin(EXCLUDED)].reset_index(drop=True)
    X = np.nan_to_num(P[PAIR_FEATS].to_numpy("float32"), nan=0.0, posinf=0.0, neginf=0.0)
    y = P.label.to_numpy().astype("float32")
    sp = P.split.to_numpy()
    fit = (sp == "train") | (sp == "val")
    print(f"  {len(P):,} paires (>= {MINC} conn) : {int(y.sum())} C2 / {int((y == 0).sum())} benin "
          f"| perimetre declare (sans {', '.join(EXCLUDED)})")

    models, norms = fit_gbm_ensemble(X, y, fit)
    s = ensemble_score(models, norms, X)
    thr, evb = calibrate(s, y, sp, fpr_target)

    art = {"models": models, "norms": norms, "columns": PAIR_FEATS, "minc": MINC,
           "dst_rep": {k: int(v) for k, v in dst_rep.items()}, "threshold": thr,
           "fpr_target": fpr_target, "excluded": EXCLUDED}
    out = MODELS_DIR / "gbm_web.joblib"
    joblib.dump(art, out)
    _report("WEB", s, y, sp, thr, P.family.to_numpy(), evb)
    print(f"  -> sauvegarde : {out}")


def train_dns(df, fpr_target):
    print("\n==================== DNS (entropie/rythme P4, gbm_x5) ====================")
    g = df[df.group == "dns"].copy().reset_index(drop=True)
    cols = feature_columns(df, "dns", with_p5=False)     # dns_* + duration + n_events (dans features_dns.parquet)
    X = to_matrix(g, cols).astype("float32")
    y = g.label.to_numpy().astype("float32")
    sp = g.split.to_numpy()
    fit = (sp == "train") | (sp == "val")
    print(f"  {len(g):,} sessions DNS : {int(y.sum())} C2 / {int((y == 0).sum())} benin | {len(cols)} features")

    models, norms = fit_gbm_ensemble(X, y, fit)
    s = ensemble_score(models, norms, X)
    thr, evb = calibrate(s, y, sp, fpr_target)

    art = {"models": models, "norms": norms, "columns": cols, "threshold": thr, "fpr_target": fpr_target}
    out = MODELS_DIR / "gbm_dns.joblib"
    joblib.dump(art, out)
    _report("DNS", s, y, sp, thr, g.family.to_numpy(), evb)
    print(f"  -> sauvegarde : {out}")


def _report(name, s, y, sp, thr, fam, evb):
    te = sp == "test"
    c2 = np.flatnonzero(te & (y == 1))
    tp = int((s[c2] > thr).sum())
    fp = int((s[evb] > thr).sum())
    lo, hi = wilson_ci(tp, len(c2))
    print(f"  [controle test] recall {tp}/{len(c2)} = {tp / max(len(c2), 1) * 100:.1f} % "
          f"(IC {lo * 100:.0f}-{hi * 100:.0f})   FPR {fp}/{len(evb)} = {fp / max(len(evb), 1) * 100:.3f} %")
    if len(c2):
        import pandas as pd
        pf = pd.Series(s[c2] > thr, index=fam[c2]).groupby(level=0).agg(["sum", "count"])
        print("      par famille : " + "  ".join(f"{f}={int(r['sum'])}/{int(r['count'])}" for f, r in pf.iterrows()))


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__,
                         formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--fpr-web", type=float, default=0.0005, help="FPR cible web (defaut 0,05 %)")
    ap.add_argument("--fpr-dns", type=float, default=0.001, help="FPR cible DNS (defaut 0,1 %)")
    a = ap.parse_args()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[*] chargement + correction des labels ...")
    df = load_all(a, with_seq=False)
    train_web(df, a.fpr_web)
    train_dns(df, a.fpr_dns)
    print("\n[ok] detecteurs entraines et sauvegardes dans", MODELS_DIR)


if __name__ == "__main__":
    main()
