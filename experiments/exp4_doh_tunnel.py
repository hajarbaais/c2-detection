"""Experience 4 - Detecteur de tunnel DoH par le VOLUME (iodine, dns2tcp, dnscat2).

Les tunnels DoH (DNS-over-HTTPS, chiffres) deplacent beaucoup de donnees vers un resolveur. Compares
UNIQUEMENT au DoH benin (requetes legitimes ~ qq Ko), ils ressortent par le volume.

Resultat : tunnels ~100 % a 1 % FPR, ~44 % a 0,1 % FPR. La limite au seuil severe vient du peu de
DoH benin (1036 sessions, calibration limitee) et de gros flux DoH benins qui chevauchent.

Usage : python -I experiments/exp4_doh_tunnel.py --p2 <P2> --unified <sessions_unified.parquet>
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_exp import RANDOM_STATE, add_common_args, load_all, threshold_at_fpr, train_mlp, wilson_ci

DOH = ["benign_doh", "iodine", "dns2tcp", "dnscat2"]


def main():
    a = add_common_args(argparse.ArgumentParser(description=__doc__,
                        formatter_class=argparse.RawDescriptionHelpFormatter)).parse_args()
    print("[*] chargement ...")
    df = load_all(a, with_seq=False)
    doh = df[df.family.isin(DOH)].copy().reset_index(drop=True)
    print(f"    perimetre DoH : {int((doh.label==0).sum())} benin DoH / {int((doh.label==1).sum())} tunnels")

    doh["lb"] = np.log1p(doh["orig_bytes"])
    doh["lr"] = np.log1p(doh["resp_bytes"])
    X = np.nan_to_num(doh[["lb", "lr", "duration", "n_events"]].to_numpy("float32"), nan=0.0)
    y = doh.label.to_numpy().astype("float32")
    sp = doh.split.to_numpy()
    tr, va, te = sp == "train", sp == "val", sp == "test"
    s = train_mlp(X, y, tr, va, hidden=(32,), epochs=200, patience=15, batch=256)

    teb = np.flatnonzero(te & (y == 0))
    rng = np.random.default_rng(RANDOM_STATE)
    rng.shuffle(teb)
    h = max(1, len(teb) // 2)
    calib = np.concatenate([np.flatnonzero(va & (y == 0)), teb[:h]])
    evb = teb[h:]
    c2 = np.flatnonzero(te & (y == 1))
    print(f"\ntunnels test {len(c2)}, benin DoH held-out {len(evb)}")
    for target in (0.001, 0.005, 0.01):
        thr = threshold_at_fpr(s[calib], target)
        tp, fp = int((s[c2] > thr).sum()), int((s[evb] > thr).sum())
        rlo, rhi = wilson_ci(tp, len(c2))
        print(f"[@ FPR {target*100:.1f}%] recall {tp/len(c2)*100:.1f}% (IC {rlo*100:.0f}-{rhi*100:.0f})  "
              f"FPR reelle {fp/max(len(evb),1)*100:.3f}%")


if __name__ == "__main__":
    main()
