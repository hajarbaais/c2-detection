"""Audit des experiences (P6.7) : couverture, raccourci de reputation, taille des jeux de test.

Mesure trois risques avant d'ameliorer les resultats :
  A. Couverture : part des sessions C2 de test vraiment evaluees par le detecteur par paire
     (les paires < 3 connexions sont ignorees, donc ni detectees ni comptees comme ratees).
  B. Raccourci de reputation : la reputation de destination (sources benignes du train) separe-t-elle
     le C2 du benin seulement parce que les captures sont differentes ?
  C. Taille des jeux : nombre de C2 / benins de test par perimetre (regle des trois, IC de Wilson).

Usage :
  python -I experiments/diag_audit.py --p2 <P2> --unified <sessions_unified.parquet>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_exp import RANDOM_STATE, add_common_args, load_all, threshold_at_fpr, train_mlp, wilson_ci  # noqa: E402
from exp2_pair_beaconing import FEATS, MINC, build_pairs  # noqa: E402


def pct(a, b):
    return f"{a}/{b} ({a / b * 100:.1f} %)" if b else f"{a}/0"


def fit_eval(P, feats, label):
    X = np.nan_to_num(P[feats].to_numpy("float32"), nan=0.0, posinf=0.0, neginf=0.0)
    y = P.label.to_numpy().astype("float32")
    sp = P.split.to_numpy()
    tr, va, te = sp == "train", sp == "val", sp == "test"
    s = train_mlp(X, y, tr, va, hidden=(64,), epochs=200, patience=15, batch=256)
    teb = np.flatnonzero(te & (y == 0))
    rng = np.random.default_rng(RANDOM_STATE)
    rng.shuffle(teb)
    h = len(teb) // 2
    calib = np.concatenate([np.flatnonzero(va & (y == 0)), teb[:h]])
    evb, c2 = teb[h:], np.flatnonzero(te & (y == 1))
    thr = threshold_at_fpr(s[calib], 0.001)
    tp, fp = int((s[c2] > thr).sum()), int((s[evb] > thr).sum())
    lo, hi = wilson_ci(tp, len(c2))
    print(f"  {label:38} recall {tp / len(c2) * 100:5.1f} % (IC {lo * 100:.0f}-{hi * 100:.0f})  "
          f"FPR {fp / len(evb) * 100:.3f} %")
    return s, thr, evb, c2


def main():
    a = add_common_args(argparse.ArgumentParser(description=__doc__,
                        formatter_class=argparse.RawDescriptionHelpFormatter)).parse_args()
    df = load_all(a, with_seq=False)
    web = df[df.group == "web"].copy()

    # ------------------------------------------------------------ C. tailles
    print("\n== C. Taille des jeux de test (apres correction des labels)")
    for g in ("dns", "web"):
        d = df[(df.group == g) & (df.split == "test")]
        n1, n0 = int(d.label.sum()), int((d.label == 0).sum())
        print(f"  {g}: {n1} C2 / {n0} benins de test ; FPR minimale mesurable (regle des trois) ~ {3 / max(n0 // 2, 1) * 100:.3f} %")

    # ------------------------------------------------------------ A. couverture
    print(f"\n== A. Couverture du detecteur par paire (paires >= {MINC} connexions)")
    sz = web.groupby(["src_ip_hash", "dst_ip_hash"]).size().rename("n").reset_index()
    w = web.merge(sz, on=["src_ip_hash", "dst_ip_hash"])
    tc2 = w[(w.split == "test") & (w.label == 1)]
    print("  sessions C2 de test couvertes :", pct(int((tc2.n >= MINC).sum()), len(tc2)))
    cov = tc2.assign(cov=tc2.n >= MINC).groupby("family")["cov"].agg(["sum", "count"])
    for f, r in cov.iterrows():
        print(f"    {f:14} {pct(int(r['sum']), int(r['count']))}")

    # ------------------------------------------------------------ B. reputation
    print("\n== B. Raccourci de reputation de destination")
    tb = web[(web.split == "train") & (web.label == 0)]
    dst_rep = tb.groupby("dst_ip_hash")["src_ip_hash"].nunique()
    P = build_pairs(web, dst_rep)
    te = P[P.split == "test"]
    for lab, name in ((0, "benin"), (1, "C2")):
        t = te[te.label == lab]
        print(f"  paires {name:5} de test avec reputation = 0 : {pct(int((t.dst_rep == 0).sum()), len(t))}")
    c2_train_dst = set(web[(web.split == "train") & (web.label == 1)].dst_ip_hash)
    t2 = web[(web.split == "test") & (web.label == 1)]
    print("  sessions C2 de test vers un serveur C2 deja vu au train :",
          pct(int(t2.dst_ip_hash.isin(c2_train_dst).sum()), len(t2)))

    print("\n  Modele avec / sans reputation (meme protocole, toutes familles) :")
    s, thr, evb, c2 = fit_eval(P, FEATS, "avec reputation (exp2)")
    ev = P.iloc[evb]
    new = ev.dst_rep == 0
    print(f"    benins held-out vers un serveur JAMAIS vu au train : {int(new.sum())} ; "
          f"alertes parmi eux : {pct(int((s[evb][new.to_numpy()] > thr).sum()), int(new.sum()))}")
    fit_eval(P, [f for f in FEATS if f != "dst_rep"], "sans reputation")


if __name__ == "__main__":
    main()
