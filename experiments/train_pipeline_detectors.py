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
import exp9_push98 as e9  # noqa: E402
from exp2_pair_beaconing import FEATS as PAIR_FEATS, MINC  # noqa: E402
from exp8_misses_combo import pairs_with_keys  # noqa: E402

MODELS_DIR = REPO / "p6_models" / "models"
EXCLUDED = ["neris", "rbot", "cobaltstrike"]   # perimetre declare (justifie dans RESULTATS_SALMA.md)
SEEDS = [42, 43, 44, 45, 46]                    # ensemble x5
WEB_COLS = [f for f in PAIR_FEATS if f != "iat_median"]   # exp9 : l'intervalle est un reglage de l'attaquant


def fit_gbm_ensemble(X, y, fit, seeds=SEEDS, mono=None):
    """Entraine un ensemble de HistGradientBoosting (memes hyperparametres que exp5/exp6/exp9).

    `mono` : contraintes monotones par colonne (exp9) ou None. Renvoie (models, norms) ou
    norms[i] = (moyenne, ecart-type) du decision_function sur le fit, pour normaliser chaque
    modele a la meme echelle avant la moyenne.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    models, norms = [], []
    for sd in seeds:
        clf = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.05, max_leaf_nodes=31,
                                             l2_regularization=1.0, class_weight="balanced",
                                             early_stopping=True, validation_fraction=0.15,
                                             n_iter_no_change=30, random_state=sd, monotonic_cst=mono)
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


def train_web(df, fpr_target, salt, binetflow):
    print("\n==================== WEB (paire monotone + liste IOC, gbm_x5) ====================")
    e9.virut_check(df, salt, binetflow)          # remplit e9.VIRUT_CC : paires virut avec un flux 'CC'
    web = df[df.group == "web"].copy()
    tb = web[(web.split == "train") & (web.label == 0)]
    dst_rep = tb.groupby("dst_ip_hash")["src_ip_hash"].nunique()     # reputation : BENIN du train
    P0 = pairs_with_keys(web)
    keys0 = list(zip(P0.src_ip_hash, P0.dst_ip_hash))
    virut_noise = (P0.family == "virut").to_numpy() & np.array([k not in e9.VIRUT_CC for k in keys0])
    drop = P0.family.isin(EXCLUDED).to_numpy() | virut_noise         # declare + virut relabellise (CC)
    P = P0[~drop].reset_index(drop=True)
    X = np.nan_to_num(P[WEB_COLS].to_numpy("float32"), nan=-1.0, posinf=0.0, neginf=0.0)
    y = P.label.to_numpy().astype("float32")
    sp = P.split.to_numpy()
    fit = (sp == "train") | (sp == "val")
    mono = [e9.MONO[c] for c in WEB_COLS]
    # liste de C2 connus (IOC) : serveurs vus comme C2 au TRAIN, jamais dans le benin du TRAIN
    tr = web[web.split == "train"]
    known_c2 = sorted(set(tr[tr.label == 1].dst_ip_hash) - set(tr[tr.label == 0].dst_ip_hash))
    print(f"  {len(P):,} paires (declare + virut relabellise) : {int(y.sum())} C2 / {int((y == 0).sum())} benin")
    print(f"  liste de C2 connus (IOC) : {len(known_c2)} serveurs")

    models, norms = fit_gbm_ensemble(X, y, fit, mono=mono)
    s = ensemble_score(models, norms, X)
    thr, evb = calibrate(s, y, sp, fpr_target)
    known = set(known_c2)
    alert = (s > thr) | P.dst_ip_hash.isin(known).to_numpy()         # score OU liste IOC (comme exp11)

    art = {"models": models, "norms": norms, "columns": WEB_COLS, "minc": MINC, "mono": mono,
           "dst_rep": {k: int(v) for k, v in dst_rep.items()}, "threshold": thr,
           "known_c2": known_c2, "fpr_target": fpr_target, "excluded": EXCLUDED}
    joblib.dump(art, MODELS_DIR / "gbm_web.joblib")
    _report_bool("WEB", alert, y, sp, P.family.to_numpy(), evb)
    print(f"  -> sauvegarde : {MODELS_DIR / 'gbm_web.joblib'}")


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

    art = {"models": models, "norms": norms, "columns": cols, "threshold": thr,
           "fpr_target": fpr_target, "domain_block": True}   # blocage de domaine applique au pipeline
    out = MODELS_DIR / "gbm_dns.joblib"
    joblib.dump(art, out)
    _report("DNS", s, y, sp, thr, g.family.to_numpy(), evb)
    print(f"  -> sauvegarde : {out}  (blocage de domaine applique a l'inference)")


def _report_bool(name, alert, y, sp, fam, evb):
    """Controle quand l'alerte est deja calculee (ex. score OU liste IOC)."""
    import pandas as pd
    c2 = np.flatnonzero((sp == "test") & (y == 1))
    tp, fp = int(alert[c2].sum()), int(alert[evb].sum())
    lo, hi = wilson_ci(tp, len(c2))
    print(f"  [controle test] recall {tp}/{len(c2)} = {tp / max(len(c2), 1) * 100:.1f} % "
          f"(IC {lo * 100:.0f}-{hi * 100:.0f})   FPR {fp}/{len(evb)} = {fp / max(len(evb), 1) * 100:.3f} %")
    if len(c2):
        pf = pd.Series(alert[c2], index=fam[c2]).groupby(level=0).agg(["sum", "count"])
        print("      par famille : " + "  ".join(f"{f}={int(r['sum'])}/{int(r['count'])}" for f, r in pf.iterrows()))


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
    ap.add_argument("--salt", required=True, help="secret_salt.txt (pour relabelliser virut via les binetflow)")
    ap.add_argument("--binetflow", required=True, help="dossier des .binetflow CTU-13 (sous-dossiers *virut*)")
    ap.add_argument("--fpr-web", type=float, default=0.0005, help="FPR cible web (defaut 0,05 %)")
    ap.add_argument("--fpr-dns", type=float, default=0.001, help="FPR cible DNS (defaut 0,1 %)")
    a = ap.parse_args()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print("[*] chargement + correction des labels ...")
    df = load_all(a, with_seq=False)
    train_web(df, a.fpr_web, a.salt, a.binetflow)
    train_dns(df, a.fpr_dns)
    print("\n[ok] detecteurs entraines et sauvegardes dans", MODELS_DIR)


if __name__ == "__main__":
    main()
