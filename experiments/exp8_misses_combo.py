"""Experience 8 - Quelles attaques sont ratees, et pourquoi ? + combinaison paire OU DoH (web).

1. Web (perimetre declare) : liste des paires C2 de test ratees par gbm_x5 (seuil calibre a 0,05 %),
   avec leurs features de beaconing et leur reputation.
2. Combinaison : une paire est alertee si le detecteur par paire OU le detecteur DoH (exp7, perimetre
   realiste + liste publique) alerte sur au moins une de ses sessions.
3. DNS : liste des sessions d'exfiltration ratees en validation croisee groupee par fichier.

Usage :
  python -I experiments/exp8_misses_combo.py --p2 <P2> --unified <...> --salt <secret_salt.txt>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_exp import add_common_args, feature_columns, load_all, threshold_at_fpr, to_matrix  # noqa: E402
from exp2_pair_beaconing import FEATS as PAIR_FEATS, MINC, build_pairs  # noqa: E402
from exp6_web_stable import gbm_scores  # noqa: E402
from exp7_doh_realiste import doh_perimeter, features as doh_features, hashed_public_doh  # noqa: E402

EXCLUDED = ["neris", "rbot", "cobaltstrike"]
SEEDS = [42, 43, 44, 45, 46]
REPEATS = 30


def pairs_with_keys(web):
    tb = web[(web.split == "train") & (web.label == 0)]
    P = build_pairs(web, tb.groupby("dst_ip_hash")["src_ip_hash"].nunique())
    g = web.groupby(["src_ip_hash", "dst_ip_hash"]).size()
    keys = g[g >= MINC].reset_index()[["src_ip_hash", "dst_ip_hash"]]
    assert len(keys) == len(P)
    return pd.concat([P, keys], axis=1)


def calib_split(y, sp, r):
    va, te = sp == "val", sp == "test"
    teb = np.flatnonzero(te & (y == 0))
    np.random.default_rng(1000 + r).shuffle(teb)
    h = len(teb) // 2
    return np.concatenate([np.flatnonzero(va & (y == 0)), teb[:h]]), teb[h:], np.flatnonzero(te & (y == 1))


def web_part(df, salt):
    web = df[df.group == "web"].copy()
    P = pairs_with_keys(web)
    P = P[~P.family.isin(EXCLUDED)].reset_index(drop=True)
    y, sp = P.label.to_numpy().astype("float32"), P.split.to_numpy()
    X = np.nan_to_num(P[PAIR_FEATS].to_numpy("float32"), nan=-1.0, posinf=0.0, neginf=0.0)
    s = gbm_scores(X, y, (sp == "train") | (sp == "val"), SEEDS)

    # detecteur DoH (sessions) -> alerte par paire
    d = doh_perimeter(df, hashed_public_doh(salt)).reset_index(drop=True)
    yd, spd = d.label.to_numpy().astype("float32"), d.split.to_numpy()
    sd = gbm_scores(np.nan_to_num(doh_features(d).to_numpy("float32"), nan=-1.0, posinf=0.0, neginf=0.0),
                    yd, (spd == "train") | (spd == "val"), SEEDS)
    d["doh_score"] = sd
    pair_doh = d.groupby(["src_ip_hash", "dst_ip_hash"]).doh_score.max()
    P["doh_max"] = P.set_index(["src_ip_hash", "dst_ip_hash"]).index.map(pair_doh).to_numpy(dtype=float)

    miss_count = np.zeros(len(P))
    res = {"pair": [], "pair OU doh": []}
    for r in range(REPEATS):
        cal, evb, c2 = calib_split(y, sp, r)
        thr = threshold_at_fpr(s[cal], 0.0005)
        calb = np.flatnonzero(((spd == "val") | (spd == "test")) & (yd == 0))
        np.random.default_rng(2000 + r).shuffle(calb)
        thr_d = sd[calb[: len(calb) // 2]].max()                 # 0 FP sur la calibration DoH
        a_pair = s > thr
        a_or = a_pair | (np.nan_to_num(P.doh_max.to_numpy(), nan=-np.inf) > thr_d)
        for name, a in (("pair", a_pair), ("pair OU doh", a_or)):
            res[name].append((a[c2].mean() * 100, a[evb].mean() * 100))
        miss_count[c2] += ~a_pair[c2]

    print(f"\n================ WEB perimetre declare : {int(((sp == 'test') & (y == 1)).sum())} paires C2 de test")
    for name, v in res.items():
        v = np.array(v)
        print(f"  {name:12} recall moy {v[:, 0].mean():5.1f} % (min {v[:, 0].min():5.1f})   FPR moy {v[:, 1].mean():.3f} % "
              f"(max {v[:, 1].max():.3f})")
    te_c2 = np.flatnonzero((sp == "test") & (y == 1))
    m = P.iloc[te_c2].assign(rate_miss=miss_count[te_c2] / REPEATS, score=s[te_c2])
    m = m[m.rate_miss > 0].sort_values("rate_miss", ascending=False)
    print(f"\n  paires C2 ratees au moins une fois (detecteur par paire) : {len(m)}")
    cols = ["family", "rate_miss", "n_conn", "iat_cv", "iat_median", "beacon_score", "span_h", "dst_rep", "doh_max"]
    print(m[cols].round(3).to_string(index=False))


def dns_part(df):
    seq_cols = [c for c in df.columns if c.startswith("seq_")]
    g = df[df.group == "dns"].copy().reset_index(drop=True)
    X = np.concatenate([to_matrix(g, feature_columns(df, "dns", with_p5=True)).astype("float32"),
                        np.nan_to_num(g[seq_cols].to_numpy("float32"), nan=0.0, posinf=0.0, neginf=0.0)], 1)
    y, sp = g.label.to_numpy().astype("float32"), g.split.to_numpy()
    files = np.array(sorted(g.loc[y == 1, "file"].unique()))
    np.random.default_rng(42).shuffle(files)
    rows = []
    for fold in np.array_split(files, 6):
        sp2 = sp.copy()
        c2 = y == 1
        infold = c2 & g.file.isin(fold).to_numpy()
        sp2[c2 & ~infold] = np.where(sp[c2 & ~infold] == "test", "train", sp[c2 & ~infold])
        sp2[infold] = "test"
        s = gbm_scores(X, y, (sp2 == "train") | (sp2 == "val"), [42])
        cal, evb, c2i = calib_split(y, sp2, 0)
        thr = threshold_at_fpr(s[cal], 0.001)
        for i in c2i:
            rows.append(dict(i=i, score=s[i], thr=thr, detected=s[i] > thr))
    R = pd.DataFrame(rows)
    print(f"\n================ DNS (6 plis) : {int(R.detected.sum())}/{len(R)} detectees")
    miss = R[~R.detected]
    show = ["family", "file", "n_events", "duration", "dns_entropy_mean", "dns_qname_len_mean", "dns_unique_ratio",
            "dns_iat_cv"]
    for _, r in miss.iterrows():
        print("  RATEE :", g.loc[int(r.i), show].to_dict(), f"score {r.score:.2f} < seuil {r.thr:.2f}")
    print("  pour comparaison, sessions detectees (mediane) :",
          g.loc[R[R.detected].i.astype(int), show[2:]].median().round(2).to_dict())


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__,
                         formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--salt", default="")
    a = ap.parse_args()
    df = load_all(a, with_seq=True)
    web_part(df, a.salt)
    dns_part(df)


if __name__ == "__main__":
    main()
