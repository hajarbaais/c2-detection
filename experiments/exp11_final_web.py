"""Experience 11 - Detecteur web final : paire (gbm_x5 monotone) OU DoH OU liste de C2 connus.

Les 2 paires virut C&C ratees (exp10) vont vers des serveurs DEJA vus comme C2 pendant la periode
d'entrainement (plus tot dans le temps) et jamais vus dans le benin. On ajoute donc un 3e detecteur,
comme le renseignement de menace : alerte si le serveur a ete vu comme C2 dans le TRAIN et jamais vu
dans le benin du TRAIN. Rien n'est appris sur le test.

Perimetre : declare (sans neris / rbot / cobaltstrike) + virut relabellise avec les flux 'CC'.
Evaluation : 30 tirages de calibration ; on rapporte recall, FPR moyenne / max, part des tirages <= 0,1 %.

Usage :
  python -I experiments/exp11_final_web.py --p2 <P2> --unified <...> --salt <secret_salt.txt> --binetflow <...>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_exp import add_common_args, load_all, threshold_at_fpr  # noqa: E402
from exp2_pair_beaconing import FEATS as PAIR_FEATS  # noqa: E402
from exp7_doh_realiste import doh_perimeter, features as doh_features, hashed_public_doh  # noqa: E402
from exp8_misses_combo import calib_split, pairs_with_keys  # noqa: E402
import exp9_push98 as e9  # noqa: E402

REPEATS = 30


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__,
                         formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--salt", required=True)
    ap.add_argument("--binetflow", required=True)
    a = ap.parse_args()
    df = load_all(a, with_seq=True)
    e9.virut_check(df, a.salt, a.binetflow)
    web = df[df.group == "web"].copy()

    P0 = pairs_with_keys(web)
    keys = pd.Series(list(zip(P0.src_ip_hash, P0.dst_ip_hash)), index=P0.index)
    drop = P0.family.isin(e9.EXCLUDED) | ((P0.family == "virut") & ~keys.isin(e9.VIRUT_CC))
    P = P0[~drop].reset_index(drop=True)
    y, sp = P.label.to_numpy().astype("float32"), P.split.to_numpy()

    # 1) detecteur par paire : sans iat_median + contraintes monotones, moyenne de 5
    cols = [f for f in PAIR_FEATS if f != "iat_median"]
    X = np.nan_to_num(P[cols].to_numpy("float32"), nan=-1.0, posinf=0.0, neginf=0.0)
    s = e9.gbm(X, y, (sp == "train") | (sp == "val"), e9.SEEDS, [e9.MONO[c] for c in cols])

    # 2) detecteur DoH (exp7)
    d = doh_perimeter(df, hashed_public_doh(a.salt)).reset_index(drop=True)
    yd, spd = d.label.to_numpy().astype("float32"), d.split.to_numpy()
    d["doh_score"] = e9.gbm(np.nan_to_num(doh_features(d).to_numpy("float32"), nan=-1.0, posinf=0.0, neginf=0.0),
                            yd, (spd == "train") | (spd == "val"), e9.SEEDS)
    doh_max = np.nan_to_num(P.set_index(["src_ip_hash", "dst_ip_hash"]).index.map(
        d.groupby(["src_ip_hash", "dst_ip_hash"]).doh_score.max()).to_numpy(float), nan=-np.inf)

    # 3) liste de C2 connus : serveurs vus comme C2 au TRAIN, jamais vus dans le benin du TRAIN
    tr = web[web.split == "train"]
    known_c2 = set(tr[tr.label == 1].dst_ip_hash) - set(tr[tr.label == 0].dst_ip_hash)
    intel = P.dst_ip_hash.isin(known_c2).to_numpy()
    te = sp == "test"
    print(f"\nliste de C2 connus : {len(known_c2)} serveurs ; paires de test touchees : "
          f"C2 {int((intel & te & (y == 1)).sum())}/{int((te & (y == 1)).sum())}, "
          f"benin {int((intel & te & (y == 0)).sum())}/{int((te & (y == 0)).sum())}")

    print(f"\n================ WEB declare + virut relabellise : {int((te & (y == 1)).sum())} paires C2 de test")
    for tgt in (0.0005, 0.0003, 0.0002):
        out = {k: [] for k in ("paire", "paire+DoH", "paire+DoH+C2 connus")}
        for r in range(REPEATS):
            cal, evb, c2 = calib_split(y, sp, r)
            thr = threshold_at_fpr(s[cal], tgt)
            calb = np.flatnonzero(((spd == "val") | (spd == "test")) & (yd == 0))
            np.random.default_rng(2000 + r).shuffle(calb)
            a1 = s > thr
            a2 = a1 | (doh_max > d.doh_score.to_numpy()[calb[: len(calb) // 2]].max())
            a3 = a2 | intel
            for k, al in zip(out, (a1, a2, a3)):
                out[k].append((al[c2].mean() * 100, al[evb].mean() * 100))
        print(f"-- calibration {tgt * 100:.2f} %")
        for k, v in out.items():
            v = np.array(v)
            print(f"  {k:22} recall moy {v[:, 0].mean():5.1f} % (min {v[:, 0].min():5.1f})   "
                  f"FPR moy {v[:, 1].mean():.3f} % (max {v[:, 1].max():.3f})   "
                  f"FPR <= 0,1 % dans {(v[:, 1] <= 0.1).mean() * 100:3.0f} % des tirages")


if __name__ == "__main__":
    main()
