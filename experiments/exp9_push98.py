"""Experience 9 - Corriger les causes des attaques ratees (exp8).

A. Web : trickbot rate quand son intervalle (~4 h) est plus long qu'a l'entrainement.
   - sans `iat_median` (la duree de l'intervalle est un reglage de l'attaquant, pas un comportement general)
   - contraintes monotones (bon sens metier) : plus regulier / plus periodique / plus persistant /
     reputation plus faible => plus suspect
   - + combinaison avec le detecteur DoH (exp7)
B. virut : ses paires sont-elles du vrai C&C ? Comparaison avec les flux etiquetes « CC » des
   fichiers .binetflow de CTU-13 (IP hachees avec le sel de P2, jamais affiche).
C. DNS : ensemble de 5 gradient boosting en validation croisee groupee par fichier.

Usage :
  python -I experiments/exp9_push98.py --p2 <P2> --unified <...> --salt <secret_salt.txt> --binetflow <dossier ctu13/binetflow>
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_exp import add_common_args, feature_columns, load_all, threshold_at_fpr, to_matrix  # noqa: E402
from exp2_pair_beaconing import FEATS as PAIR_FEATS  # noqa: E402
from exp7_doh_realiste import doh_perimeter, features as doh_features, hashed_public_doh  # noqa: E402
from exp8_misses_combo import calib_split, pairs_with_keys  # noqa: E402

EXCLUDED = ["neris", "rbot", "cobaltstrike"]
SEEDS = [42, 43, 44, 45, 46]
VIRUT_CC = set()        # rempli par virut_check : paires (src, dst) avec au moins un flux 'CC'
SCOPES = []             # filtre optionnel des perimetres (--scopes)
DNS_TARGETS = (0.001, 0.0005)   # cible de calibration ; la FPR reelle est mesuree a part
REPEATS = 30
# +1 : plus la valeur monte, plus c'est suspect ; -1 : l'inverse ; 0 : libre
MONO = {"n_conn": 1, "iat_cv": -1, "iat_median": 0, "beacon_score": 1, "size_cv": -1, "size_mean": 0,
        "dur_cv": -1, "span_h": 1, "dst_rep": -1}


def gbm(X, y, fit, seeds, mono=None):
    from sklearn.ensemble import HistGradientBoostingClassifier
    out = []
    for sd in seeds:
        clf = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.05, max_leaf_nodes=31,
                                             l2_regularization=1.0, class_weight="balanced",
                                             early_stopping=True, validation_fraction=0.15,
                                             n_iter_no_change=30, random_state=sd, monotonic_cst=mono)
        clf.fit(X[fit], y[fit])
        s = clf.decision_function(X)
        out.append((s - s[fit].mean()) / (s[fit].std() + 1e-9))
    return np.mean(out, axis=0)


def web_part(df, salt):
    web = df[df.group == "web"].copy()
    P0 = pairs_with_keys(web)
    d = doh_perimeter(df, hashed_public_doh(salt)).reset_index(drop=True)
    yd, spd = d.label.to_numpy().astype("float32"), d.split.to_numpy()
    d["doh_score"] = gbm(np.nan_to_num(doh_features(d).to_numpy("float32"), nan=-1.0, posinf=0.0, neginf=0.0),
                         yd, (spd == "train") | (spd == "val"), SEEDS)
    pair_doh = d.groupby(["src_ip_hash", "dst_ip_hash"]).doh_score.max()

    variants = {
        "A0 base (exp6)": (PAIR_FEATS, False),
        "A1 sans iat_median": ([f for f in PAIR_FEATS if f != "iat_median"], False),
        "A2 sans iat_median + monotone": ([f for f in PAIR_FEATS if f != "iat_median"], True),
        "A3 sans iat_median/size_mean + monotone": ([f for f in PAIR_FEATS if f not in ("iat_median", "size_mean")], True),
    }
    keys0 = pd.Series(list(zip(P0.src_ip_hash, P0.dst_ip_hash)), index=P0.index)
    virut_noise = (P0.family == "virut") & ~keys0.isin(VIRUT_CC)        # paires virut sans aucun flux 'CC'
    scopes = [("perimetre declare", P0.family.isin(EXCLUDED)),
              ("declare + virut relabellise (CC)", P0.family.isin(EXCLUDED) | virut_noise),
              ("declare sans virut", P0.family.isin(EXCLUDED + ["virut"])),
              ("toutes familles", pd.Series(False, index=P0.index))]
    for scope, drop in scopes:
        if SCOPES and not any(scope.startswith(x) for x in SCOPES):
            continue
        P = P0[~drop].reset_index(drop=True)
        y, sp = P.label.to_numpy().astype("float32"), P.split.to_numpy()
        doh_max = np.nan_to_num(P.set_index(["src_ip_hash", "dst_ip_hash"]).index.map(pair_doh).to_numpy(float),
                                nan=-np.inf)
        print(f"\n================ WEB {scope} : {int(((sp == 'test') & (y == 1)).sum())} paires C2 de test")
        for vname, (cols, mono) in variants.items():
            X = np.nan_to_num(P[cols].to_numpy("float32"), nan=-1.0, posinf=0.0, neginf=0.0)
            s = gbm(X, y, (sp == "train") | (sp == "val"), SEEDS, [MONO[c] for c in cols] if mono else None)
            for tgt in (0.0005, 0.001):
                rp, ro, fp, fo, fam_hits = [], [], [], [], None
                for r in range(REPEATS):
                    cal, evb, c2 = calib_split(y, sp, r)
                    thr = threshold_at_fpr(s[cal], tgt)
                    calb = np.flatnonzero(((spd == "val") | (spd == "test")) & (yd == 0))
                    np.random.default_rng(2000 + r).shuffle(calb)
                    a = s > thr
                    ao = a | (doh_max > d.doh_score.to_numpy()[calb[: len(calb) // 2]].max())
                    rp.append(a[c2].mean()); ro.append(ao[c2].mean()); fp.append(a[evb].mean()); fo.append(ao[evb].mean())
                    h = pd.Series(ao[c2].astype(float), index=P.family.to_numpy()[c2]).groupby(level=0).agg(["sum", "count"])
                    fam_hits = h if fam_hits is None else fam_hits.add(h)
                rp, ro, fp, fo = (np.array(v) * 100 for v in (rp, ro, fp, fo))
                print(f"  {vname:40} calib {tgt * 100:.2f} %  paire : {rp.mean():5.1f} % (min {rp.min():5.1f}) FPR {fp.mean():.3f} %"
                      f"  |  paire OU DoH : {ro.mean():5.1f} % (min {ro.min():5.1f}) FPR {fo.mean():.3f} % (max {fo.max():.3f})")
                if tgt == 0.0005 and vname.startswith("A2"):
                    print("      par famille (OU DoH) : " + "  ".join(
                        f"{f}={r['sum'] / r['count'] * 100:.0f}%" for f, r in fam_hits.iterrows()))


def virut_check(df, salt_file, binet_dir):
    print("\n================ virut : vrai C&C ? (flux 'CC' des .binetflow)")
    salt = Path(salt_file).read_text(encoding="ascii").strip()
    h = lambda ip: hashlib.sha256((salt + str(ip)).encode()).hexdigest()[:16]  # noqa: E731
    cc, botnet = set(), set()
    for f in Path(binet_dir).glob("*virut*/*.binetflow"):
        b = pd.read_csv(f, usecols=["SrcAddr", "DstAddr", "Label"], dtype=str)
        b = b[b.Label.str.contains("Botnet", na=False)]
        keys = set(zip(b.SrcAddr.map(h), b.DstAddr.map(h)))
        botnet |= keys
        cc |= set(zip(b[b.Label.str.contains("-CC", na=False)].SrcAddr.map(h),
                      b[b.Label.str.contains("-CC", na=False)].DstAddr.map(h)))
    web = df[df.group == "web"].copy()
    P = pairs_with_keys(web)
    VIRUT_CC.update(cc)
    v = P[P.family == "virut"]
    k = list(zip(v.src_ip_hash, v.dst_ip_hash))
    print(f"  paires virut (>= 3 conn) : {len(v)} ; dont paires avec au moins un flux 'CC' : "
          f"{sum(x in cc for x in k)} ; avec un flux 'Botnet' (non CC) : {sum(x in botnet for x in k)}")
    vt = v[v.split == "test"]
    kt = list(zip(vt.src_ip_hash, vt.dst_ip_hash))
    print(f"  dont paires virut de TEST : {len(vt)} ; avec flux 'CC' : {sum(x in cc for x in kt)}")
    sess = web[web.family == "virut"]
    print(f"  sessions web virut : {len(sess)} ; sur une paire 'CC' : "
          f"{sum(x in cc for x in zip(sess.src_ip_hash, sess.dst_ip_hash))}")


def dns_part(df):
    seq_cols = [c for c in df.columns if c.startswith("seq_")]
    g = df[df.group == "dns"].copy().reset_index(drop=True)
    X = np.concatenate([to_matrix(g, feature_columns(df, "dns", with_p5=True)).astype("float32"),
                        np.nan_to_num(g[seq_cols].to_numpy("float32"), nan=0.0, posinf=0.0, neginf=0.0)], 1)
    y, sp = g.label.to_numpy().astype("float32"), g.split.to_numpy()
    files = np.array(sorted(g.loc[y == 1, "file"].unique()))
    np.random.default_rng(42).shuffle(files)
    folds = np.array_split(files, 6)
    print("\n================ DNS, validation croisee groupee par fichier (42 attaques)")
    for name, seeds in (("gbm", [42]),):
        for tgt in DNS_TARGETS:
            TP = N = FP = NB = 0
            TPb = FPb = 0      # + propagation par domaine (liste de blocage)
            for fold in folds:
                sp2 = sp.copy()
                c2 = y == 1
                infold = c2 & g.file.isin(fold).to_numpy()
                sp2[c2 & ~infold] = np.where(sp[c2 & ~infold] == "test", "train", sp[c2 & ~infold])
                sp2[infold] = "test"
                s = gbm(X, y, (sp2 == "train") | (sp2 == "val"), seeds)
                cal, evb, c2i = calib_split(y, sp2, 0)
                thr = threshold_at_fpr(s[cal], tgt)
                TP += int((s[c2i] > thr).sum()); N += len(c2i); FP += int((s[evb] > thr).sum()); NB += len(evb)
                # Propagation realiste : une session est aussi alertee si son domaine parent a deja ete
                # alerte PLUS TOT (ts_start anterieur) sur le trafic surveille (test : C2 + benin evalue).
                mon = np.concatenate([c2i, evb])
                m = g.loc[mon, ["parent_domain", "ts_start"]].assign(alert=s[mon] > thr, i=mon)
                first = m[m.alert & m.parent_domain.notna()].groupby("parent_domain").ts_start.min()
                prop = m.parent_domain.map(first).to_numpy(float)
                blocked = m.alert.to_numpy() | (m.ts_start.to_numpy(float) > np.nan_to_num(prop, nan=np.inf))
                ab = pd.Series(blocked, index=m.i.to_numpy())
                TPb += int(ab.loc[c2i].sum()); FPb += int(ab.loc[evb].sum())
            print(f"  {name:7} calib {tgt * 100:.2f} % : recall {TP / N * 100:5.1f} % ({TP}/{N})   FPR {FP / NB * 100:.3f} % ({FP}/{NB})"
                  f"   |  + blocage du domaine : recall {TPb / N * 100:5.1f} % ({TPb}/{N})   FPR {FPb / NB * 100:.3f} % ({FPb}/{NB})")


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__,
                         formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--salt", required=True)
    ap.add_argument("--binetflow", required=True)
    ap.add_argument("--parts", default="web,virut,dns")
    ap.add_argument("--scopes", default="", help="debut des noms de perimetres a garder, separes par |")
    a = ap.parse_args()
    parts = set(a.parts.split(","))
    SCOPES.extend(x for x in a.scopes.split("|") if x)
    df = load_all(a, with_seq=True)
    if "virut" in parts or "web" in parts:
        virut_check(df, a.salt, a.binetflow)
    if "web" in parts:
        web_part(df, a.salt)
    if "dns" in parts:
        dns_part(df)


if __name__ == "__main__":
    main()
