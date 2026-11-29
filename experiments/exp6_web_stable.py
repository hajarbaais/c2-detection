"""Experience 6 - Web par paire : seuil stable, ensemble de gradient boosting, features TLS par paire.

Ameliorations testees sur le detecteur par paire (exp2) :
  - gbm     : gradient boosting (1 graine)
  - gbm_x5  : moyenne de 5 gradient boosting (graines differentes) -> moins de variance
  - features TLS agregees par paire (rarete JA3/JA4, reputation du domaine, rapport montant/descendant,
    taille moyenne des paquets). EXCLUES car raccourcis connus du dataset (README) : p5_has_ja3,
    p5_tls_version, et p5_cert_self_signed (captures C2 interceptees par mitmproxy).

Evaluation stable : le modele est entraine une fois ; le seuil est recalcule sur 30 tirages aleatoires
(val benin + une moitie du benin de test) et la FPR mesuree sur l'autre moitie. On rapporte la moyenne,
le minimum du recall, la FPR moyenne et la part des tirages ou la FPR reelle reste <= 0,1 %.

Usage :
  python -I experiments/exp6_web_stable.py --p2 <P2> --unified <sessions_unified.parquet>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_exp import add_common_args, load_all, threshold_at_fpr  # noqa: E402
from exp2_pair_beaconing import FEATS as PAIR_FEATS, MINC, build_pairs  # noqa: E402

TLS_SAFE = ["p5_ja3_rarity", "p5_ja4_rarity", "p5_log_domain_reputation", "p5_up_down_ratio", "p5_avg_pkt_size"]
EXCLUDED = ["neris", "rbot", "cobaltstrike"]
REPEATS = 30


def gbm_scores(X, y, fit, seeds):
    from sklearn.ensemble import HistGradientBoostingClassifier
    out = []
    for sd in seeds:
        clf = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.05, max_leaf_nodes=31,
                                             l2_regularization=1.0, class_weight="balanced",
                                             early_stopping=True, validation_fraction=0.15,
                                             n_iter_no_change=30, random_state=sd)
        clf.fit(X[fit], y[fit])
        s = clf.decision_function(X)
        out.append((s - s[fit].mean()) / (s[fit].std() + 1e-9))
    return np.mean(out, axis=0)


def mlp_scores(X, y, sp, seeds):
    """Modele d'origine de exp2 (MLP PyTorch, memes hyperparametres), moyenne sur les graines."""
    import common_exp
    from common_exp import train_mlp
    out = []
    for sd in seeds:
        common_exp.RANDOM_STATE = sd
        s = train_mlp(X, y, sp == "train", sp == "val", hidden=(64,), epochs=200, patience=15, batch=256)
        tr = sp == "train"
        out.append((s - s[tr].mean()) / (s[tr].std() + 1e-9))
    common_exp.RANDOM_STATE = 42
    return np.mean(out, axis=0)


def auc(pos, neg):
    allv = np.concatenate([pos, neg])
    ranks = pd.Series(allv).rank().to_numpy()
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def repeated_eval(s, y, sp, fam, target):
    va, te = sp == "val", sp == "test"
    teb_all = np.flatnonzero(te & (y == 0))
    c2 = np.flatnonzero(te & (y == 1))
    rec, fpr, hits = [], [], np.zeros(len(c2))
    for r in range(REPEATS):
        teb = teb_all.copy()
        np.random.default_rng(1000 + r).shuffle(teb)
        h = len(teb) // 2
        thr = threshold_at_fpr(s[np.concatenate([np.flatnonzero(va & (y == 0)), teb[:h]])], target)
        det = s[c2] > thr
        hits += det
        rec.append(det.mean())
        fpr.append((s[teb[h:]] > thr).mean())
    rec, fpr = np.array(rec) * 100, np.array(fpr) * 100
    per_fam = pd.Series(hits / REPEATS, index=fam[c2]).groupby(level=0).agg(["mean", "count"])
    return rec, fpr, per_fam


def main():
    a = add_common_args(argparse.ArgumentParser(description=__doc__,
                        formatter_class=argparse.RawDescriptionHelpFormatter)).parse_args()
    df = load_all(a, with_seq=False)
    web = df[df.group == "web"].copy()
    tb = web[(web.split == "train") & (web.label == 0)]
    P0 = build_pairs(web, tb.groupby("dst_ip_hash")["src_ip_hash"].nunique())

    # features TLS agregees par paire (meme ordre que build_pairs : groupby trie, paires >= MINC)
    g = web.groupby(["src_ip_hash", "dst_ip_hash"])
    agg = g[TLS_SAFE].mean()[g.size() >= MINC].reset_index(drop=True)
    assert len(agg) == len(P0), "alignement paires / features TLS"
    P0 = pd.concat([P0, agg.add_prefix("pair_")], axis=1)
    tls_cols = ["pair_" + c for c in TLS_SAFE]

    for scope, excl in (("perimetre declare", EXCLUDED), ("toutes familles", [])):
        P = P0[~P0.family.isin(excl)].reset_index(drop=True)
        y = P.label.to_numpy().astype("float32")
        sp = P.split.to_numpy()
        fam = P.family.to_numpy()
        fit = (sp == "train") | (sp == "val")
        te = sp == "test"
        print(f"\n================ {scope} : {int((te & (y == 1)).sum())} paires C2 de test, "
              f"{int((te & (y == 0)).sum())} paires benignes de test ({REPEATS} tirages de calibration)")

        Xt = np.nan_to_num(P[tls_cols].to_numpy("float32"), nan=-1.0)
        st = gbm_scores(Xt, y, fit, [42])
        print(f"  [controle raccourci] TLS seules : AUC test {auc(st[te & (y == 1)], st[te & (y == 0)]):.3f} "
              "(proche de 1 = suspect)")

        for fname, cols in (("beaconing + reputation", PAIR_FEATS), ("+ TLS par paire", PAIR_FEATS + tls_cols)):
            X = np.nan_to_num(P[cols].to_numpy("float32"), nan=-1.0, posinf=0.0, neginf=0.0)
            models = [("gbm", [42]), ("gbm_x5", [42, 43, 44, 45, 46])]
            if fname.startswith("beaconing"):          # modele d'origine (exp2), meme protocole
                models = [("mlp", [42]), ("mlp_x5", [42, 43, 44, 45, 46])] + models
            for mname, seeds in models:
                s = mlp_scores(X, y, sp, seeds) if mname.startswith("mlp") else gbm_scores(X, y, fit, seeds)
                for target in (0.001, 0.0005):
                    rec, fpr, pf = repeated_eval(s, y, sp, fam, target)
                    print(f"  {fname:24} {mname:6} calib {target * 100:.2f} % : recall moy {rec.mean():5.1f} % "
                          f"(min {rec.min():5.1f})  FPR moy {fpr.mean():.3f} %  FPR<=0,1 % dans "
                          f"{(fpr <= 0.1).mean() * 100:3.0f} % des tirages")
                    if mname in ("gbm_x5", "mlp") and target == 0.0005:
                        print("      par famille : " + "  ".join(
                            f"{f}={r['mean'] * 100:.0f}%(n={int(r['count'])})" for f, r in pf.iterrows()))


if __name__ == "__main__":
    main()
