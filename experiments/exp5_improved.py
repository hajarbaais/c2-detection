"""Experience 5 - Ameliorations (Salma) : modele plus fort, ensemble, features DoH, evaluation honnete.

Reprend EXACTEMENT le protocole des experiences 1, 2 et 4 (memes features, memes splits, seuil
calibre a 0,1 % FPR sur val + moitie du benin de test, FPR mesuree sur l'autre moitie) et compare :
  - mlp      : le modele d'origine (PyTorch, 1 graine)
  - mlp_x5   : moyenne de 5 MLP (graines differentes) -> score plus stable aux seuils severes
  - gbm      : gradient boosting sur histogrammes (scikit-learn), souvent meilleur sur des tableaux

Ajouts :
  - DNS : validation croisee groupee par fichier de capture (6 plis) -> le recall est mesure sur les
    42 sessions d'exfiltration DNS (et pas seulement sur les 7 du split de test d'origine).
  - DoH : features enrichies (octets par evenement, rapport montant/descendant, debit, resume des
    paquets P5) en plus du volume.

Usage :
  python -I experiments/exp5_improved.py --p2 <P2> --unified <sessions_unified.parquet> [--parts dns,web,doh]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_exp  # noqa: E402
from common_exp import (add_common_args, feature_columns, load_all, threshold_at_fpr,  # noqa: E402
                        to_matrix, train_mlp, wilson_ci)
from exp2_pair_beaconing import FEATS as PAIR_FEATS, build_pairs  # noqa: E402

SEED = common_exp.RANDOM_STATE
MODELS = ("mlp", "mlp_x5", "gbm")


# ---------------------------------------------------------------- modeles
def score(model, X, y, tr, va, mlp_kw):
    if model == "mlp":
        common_exp.RANDOM_STATE = SEED
        return train_mlp(X, y, tr, va, **mlp_kw)
    if model == "mlp_x5":
        out = []
        for k in range(5):
            common_exp.RANDOM_STATE = SEED + k
            s = train_mlp(X, y, tr, va, **mlp_kw)
            out.append((s - s[tr].mean()) / (s[tr].std() + 1e-9))   # meme echelle avant moyenne
        common_exp.RANDOM_STATE = SEED
        return np.mean(out, axis=0)
    if model == "gbm":
        from sklearn.ensemble import HistGradientBoostingClassifier
        fit = tr | va
        clf = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.05, max_leaf_nodes=31,
                                             l2_regularization=1.0, class_weight="balanced",
                                             early_stopping=True, validation_fraction=0.15,
                                             n_iter_no_change=30, random_state=SEED)
        clf.fit(X[fit], y[fit])
        return clf.decision_function(X)   # score brut : moins d'egalites qu'une probabilite
    raise ValueError(model)


def evaluate(s, y, sp, target=0.001):
    """Protocole des experiences : calib = val benin + moitie du test benin ; FPR sur l'autre moitie."""
    tr, va, te = sp == "train", sp == "val", sp == "test"
    teb = np.flatnonzero(te & (y == 0))
    rng = np.random.default_rng(SEED)
    rng.shuffle(teb)
    h = len(teb) // 2
    calib = np.concatenate([np.flatnonzero(va & (y == 0)), teb[:h]])
    evb, c2 = teb[h:], np.flatnonzero(te & (y == 1))
    thr = threshold_at_fpr(s[calib], target)
    return int((s[c2] > thr).sum()), len(c2), int((s[evb] > thr).sum()), len(evb), thr, c2


def line(name, tp, n, fp, nb):
    lo, hi = wilson_ci(tp, n)
    return (f"  {name:28} recall {tp / max(n, 1) * 100:5.1f} % ({tp}/{n}, IC {lo * 100:.0f}-{hi * 100:.0f})"
            f"   FPR {fp / max(nb, 1) * 100:.3f} % ({fp}/{nb})")


# ---------------------------------------------------------------- DNS
def part_dns(df):
    print("\n================ DNS (fusion de features, labels corriges)")
    seq_cols = [c for c in df.columns if c.startswith("seq_")]
    g = df[df.group == "dns"].copy().reset_index(drop=True)
    X = np.concatenate([to_matrix(g, feature_columns(df, "dns", with_p5=True)).astype("float32"),
                        np.nan_to_num(g[seq_cols].to_numpy("float32"), nan=0.0, posinf=0.0, neginf=0.0)], 1)
    y = g.label.to_numpy().astype("float32")
    sp = g.split.to_numpy()
    kw = dict(hidden=(128, 64))

    print("-- split d'origine (7 C2 de test)")
    for m in MODELS:
        s = score(m, X, y, sp == "train", sp == "val", kw)
        tp, n, fp, nb, *_ = evaluate(s, y, sp)
        print(line(m, tp, n, fp, nb))

    print("-- validation croisee groupee par fichier (toutes les sessions d'exfiltration DNS)")
    files = np.array(sorted(g.loc[y == 1, "file"].unique()))
    rng = np.random.default_rng(SEED)
    rng.shuffle(files)
    folds = np.array_split(files, 6)
    for m in ("mlp", "gbm"):          # mlp_x5 trop long en 6 plis
        TP = N = FP = NB = 0
        for fold in folds:
            sp2 = sp.copy()
            c2 = y == 1
            infold = c2 & g.file.isin(fold).to_numpy()
            sp2[c2 & ~infold] = np.where(sp[c2 & ~infold] == "test", "train", sp[c2 & ~infold])
            sp2[infold] = "test"
            s = score(m, X, y, sp2 == "train", sp2 == "val", kw)
            tp, n, fp, nb, *_ = evaluate(s, y, sp2)
            TP, N, FP, NB = TP + tp, N + n, FP + fp, NB + nb
        print(line(m + " (6 plis)", TP, N, FP, NB))


# ---------------------------------------------------------------- WEB (paires)
def part_web(df):
    print("\n================ WEB : detection par paire + reputation")
    web = df[df.group == "web"].copy()
    tb = web[(web.split == "train") & (web.label == 0)]
    P0 = build_pairs(web, tb.groupby("dst_ip_hash")["src_ip_hash"].nunique())
    for scope, excl in (("toutes familles", []), ("perimetre declare", ["neris", "rbot", "cobaltstrike"])):
        P = P0[~P0.family.isin(excl)].reset_index(drop=True)
        X = np.nan_to_num(P[PAIR_FEATS].to_numpy("float32"), nan=0.0, posinf=0.0, neginf=0.0)
        y = P.label.to_numpy().astype("float32")
        sp = P.split.to_numpy()
        print(f"-- {scope}")
        kw = dict(hidden=(64,), epochs=200, patience=15, batch=256)
        for m in MODELS:
            s = score(m, X, y, sp == "train", sp == "val", kw)
            tp, n, fp, nb, thr, c2 = evaluate(s, y, sp)
            print(line(m, tp, n, fp, nb))
            fam = P.loc[c2].assign(pred=s[c2] > thr).groupby("family").pred.agg(["sum", "count"])
            print("      " + "  ".join(f"{f}={int(r['sum'])}/{int(r['count'])}" for f, r in fam.iterrows()))


# ---------------------------------------------------------------- DoH
DOH = ["benign_doh", "iodine", "dns2tcp", "dnscat2"]


def part_doh(df):
    print("\n================ DoH : tunnels (iodine, dns2tcp, dnscat2) vs DoH benin")
    d = df[df.family.isin(DOH)].copy().reset_index(drop=True)
    ob, rb = d.orig_bytes.astype(float), d.resp_bytes.astype(float)
    ev, du = d.n_events.astype(float).clip(lower=1), d.duration.astype(float)
    base = pd.DataFrame({"lb": np.log1p(ob), "lr": np.log1p(rb), "duration": du, "n_events": ev})
    rich = base.assign(
        b_per_ev=np.log1p(ob / ev), r_per_ev=np.log1p(rb / ev),
        up_down=np.log1p(ob) - np.log1p(rb),
        rate=np.log1p((ob + rb) / du.clip(lower=1e-3)),
        ev_rate=np.log1p(ev / du.clip(lower=1e-3)))
    seq = [c for c in d.columns if c.startswith("seq_")]
    rich_seq = pd.concat([rich, d[seq]], axis=1)
    y = d.label.to_numpy().astype("float32")
    sp = d.split.to_numpy()
    nb0 = int(((sp == "test") & (y == 0)).sum()) // 2
    print(f"  benin DoH evalue : {nb0} sessions -> une FPR de 0,1 % n'est PAS mesurable (il en faut >= 3 000)")
    print("  => on compare au seuil 1 % FPR et au seuil 'zero fausse alerte sur le benin de calibration'")
    kw = dict(hidden=(32,), epochs=200, patience=15, batch=256)
    for fname, F in (("volume (exp4)", base), ("volume + ratios", rich), ("volume + ratios + paquets", rich_seq)):
        X = np.nan_to_num(F.to_numpy("float32"), nan=0.0, posinf=0.0, neginf=0.0)
        print(f"-- features : {fname} ({X.shape[1]})")
        for m in MODELS:
            s = score(m, X, y, sp == "train", sp == "val", kw)
            for tgt, lab in ((0.01, "1 %"), (0.0, "0 FP")):
                tp, n, fp, nb, *_ = evaluate(s, y, sp, target=tgt) if tgt else _zero_fp(s, y, sp)
                print(line(f"{m} @ {lab}", tp, n, fp, nb))


def _zero_fp(s, y, sp):
    """Seuil = score max du benin de calibration (0 fausse alerte en calibration)."""
    tr, va, te = sp == "train", sp == "val", sp == "test"
    teb = np.flatnonzero(te & (y == 0))
    rng = np.random.default_rng(SEED)
    rng.shuffle(teb)
    h = len(teb) // 2
    calib = np.concatenate([np.flatnonzero(va & (y == 0)), teb[:h]])
    evb, c2 = teb[h:], np.flatnonzero(te & (y == 1))
    thr = s[calib].max()
    return int((s[c2] > thr).sum()), len(c2), int((s[evb] > thr).sum()), len(evb), thr, c2


def part_stability(df):
    """Le resultat depend-il de la graine aleatoire ? + seuil plus severe pour garder FPR <= 0,1 %."""
    print("\n================ STABILITE (web, perimetre declare) : 5 graines par modele")
    web = df[df.group == "web"].copy()
    tb = web[(web.split == "train") & (web.label == 0)]
    P = build_pairs(web, tb.groupby("dst_ip_hash")["src_ip_hash"].nunique())
    P = P[~P.family.isin(["neris", "rbot", "cobaltstrike"])].reset_index(drop=True)
    X = np.nan_to_num(P[PAIR_FEATS].to_numpy("float32"), nan=0.0, posinf=0.0, neginf=0.0)
    y = P.label.to_numpy().astype("float32")
    sp = P.split.to_numpy()
    global SEED
    for m in ("mlp", "gbm"):
        for tgt in (0.001, 0.0005):
            res = []
            for k in range(5):
                SEED = common_exp.RANDOM_STATE = 42 + k
                s = score(m, X, y, sp == "train", sp == "val", dict(hidden=(64,), epochs=200, patience=15, batch=256))
                tp, n, fp, nb, *_ = evaluate(s, y, sp, target=tgt)
                res.append((tp, n, fp, nb))
            SEED = common_exp.RANDOM_STATE = 42
            r = np.array([t / n for t, n, _, _ in res]) * 100
            f = np.array([fp / nb for _, _, fp, nb in res]) * 100
            print(f"  {m:4} calib {tgt * 100:.2f} % : recall par graine {np.round(r, 1).tolist()}  "
                  f"(moy {r.mean():.1f}, min {r.min():.1f})  FPR moy {f.mean():.3f} % max {f.max():.3f} %")


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__,
                         formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--parts", default="dns,web,doh")
    a = ap.parse_args()
    parts = {p.strip() for p in a.parts.split(",")}
    df = load_all(a, with_seq=True)
    if "dns" in parts:
        part_dns(df)
    if "web" in parts:
        part_web(df)
    if "doh" in parts:
        part_doh(df)
    if "stab" in parts:
        part_stability(df)


if __name__ == "__main__":
    main()
