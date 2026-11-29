"""Experience 7 - Detecteur de tunnel DoH avec un perimetre REALISTE (sans utiliser les labels).

exp4 / exp5 choisissent les sessions DoH avec la colonne `family` (benign_doh, iodine, dns2tcp, dnscat2) :
en conditions reelles, on ne connait pas la famille. Ici, une session est « DoH » si on peut le voir :
  - HTTPS (port 443) vers un nom DoH connu (SNI : dns.google, dns.adguard.com, cloudflare-dns.com...)
  - OU HTTPS vers une IP de resolveur DNS (destination vue en DNS port 53 dans le TRAIN).
Le benin de ce perimetre contient donc aussi d'autres sessions HTTPS vers ces serveurs.

Modele : gradient boosting (moyenne de 5), features volume + rapports + resume des paquets P5 (exp5).
Evaluation : 30 tirages de calibration (val + moitie du benin de test), FPR sur l'autre moitie.

Usage : python -I experiments/exp7_doh_realiste.py --p2 <P2> --unified <sessions_unified.parquet>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_exp import add_common_args, load_all, threshold_at_fpr, wilson_ci  # noqa: E402
from exp6_web_stable import gbm_scores  # noqa: E402

DOH_SNI = {"dns.google", "dns.adguard.com", "cloudflare-dns.com", "mozilla.cloudflare-dns.com",
           "dns.quad9.net", "doh.opendns.com", "dns.nextdns.io"}
TUNNELS = {"iodine", "dns2tcp", "dnscat2"}
REPEATS = 30
# Liste PUBLIQUE de resolveurs DoH (IPv4), comme les listes utilisees par les equipes de securite.
PUBLIC_DOH_IPS = [
    "8.8.8.8", "8.8.4.4",                                              # Google
    "1.1.1.1", "1.0.0.1", "104.16.248.249", "104.16.249.249",          # Cloudflare
    "94.140.14.14", "94.140.15.15", "176.103.130.130", "176.103.130.131",
    "176.103.130.132", "176.103.130.134",                              # AdGuard (actuel + 2020)
    "9.9.9.9", "149.112.112.112", "9.9.9.10", "9.9.9.11",              # Quad9
    "208.67.222.222", "208.67.220.220", "146.112.41.2",                # OpenDNS
    "45.90.28.0", "45.90.30.0",                                        # NextDNS
]


def hashed_public_doh(salt_file):
    """Meme anonymisation que P2 (sha256(sel + IP)[:16]). Le sel n'est jamais affiche ni ecrit."""
    import hashlib
    if not salt_file:
        return set()
    salt = Path(salt_file).read_text(encoding="ascii").strip()
    return {hashlib.sha256((salt + ip).encode()).hexdigest()[:16] for ip in PUBLIC_DOH_IPS}


def doh_perimeter(df, public_ips=frozenset()):
    resolvers = set(df[(df.split == "train") & (df.session_type == "dns")].dst_ip_hash)
    https = df.session_type == "https"
    seen = df.server_name.isin(DOH_SNI) | df.dst_ip_hash.isin(resolvers) | df.dst_ip_hash.isin(public_ips)
    return df[https & seen].copy()


def features(d):
    ob, rb = d.orig_bytes.astype(float), d.resp_bytes.astype(float)
    ev, du = d.n_events.astype(float).clip(lower=1), d.duration.astype(float)
    f = pd.DataFrame({"lb": np.log1p(ob), "lr": np.log1p(rb), "duration": du, "n_events": ev,
                      "b_per_ev": np.log1p(ob / ev), "r_per_ev": np.log1p(rb / ev),
                      "up_down": np.log1p(ob) - np.log1p(rb),
                      "rate": np.log1p((ob + rb) / du.clip(lower=1e-3)),
                      "ev_rate": np.log1p(ev / du.clip(lower=1e-3))}, index=d.index)
    return pd.concat([f, d[[c for c in d.columns if c.startswith("seq_")]]], axis=1)


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__,
                         formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--salt", default="", help="secret_salt.txt de P2 (pour reconnaitre les resolveurs DoH publics)")
    a = ap.parse_args()
    df = load_all(a, with_seq=True)
    pub = hashed_public_doh(a.salt)
    d = doh_perimeter(df, pub).reset_index(drop=True)
    print(f"Perimetre DoH realiste (sans labels) ; liste publique de resolveurs : "
          f"{'oui (' + str(len(pub)) + ' IP)' if pub else 'non'}")
    print(d.groupby(["family", "split"]).size().unstack(fill_value=0).to_string())
    missed = df[df.family.isin(TUNNELS) & ~df.session_id.isin(d.session_id)]
    print(f"tunnels hors perimetre (non vus par ce detecteur) : {len(missed)}")

    X = np.nan_to_num(features(d).to_numpy("float32"), nan=-1.0, posinf=0.0, neginf=0.0)
    y = d.label.to_numpy().astype("float32")
    sp = d.split.to_numpy()
    s = gbm_scores(X, y, (sp == "train") | (sp == "val"), [42, 43, 44, 45, 46])

    va, te = sp == "val", sp == "test"
    teb_all, c2 = np.flatnonzero(te & (y == 0)), np.flatnonzero(te & (y == 1))
    print(f"\ntest : {len(c2)} tunnels / {len(teb_all)} benins (moitie evaluee : {len(teb_all) // 2})")
    for target, lab in ((0.01, "1 %"), (0.005, "0,5 %"), (0.001, "0,1 %"), (0.0, "0 FP calib")):
        rec, fpr = [], []
        for r in range(REPEATS):
            teb = teb_all.copy()
            np.random.default_rng(1000 + r).shuffle(teb)
            h = len(teb) // 2
            cal = s[np.concatenate([np.flatnonzero(va & (y == 0)), teb[:h]])]
            thr = cal.max() if target == 0 else threshold_at_fpr(cal, target)
            rec.append((s[c2] > thr).mean())
            fpr.append((s[teb[h:]] > thr).mean())
        rec, fpr = np.array(rec) * 100, np.array(fpr) * 100
        lo, hi = wilson_ci(int(round(rec.mean() / 100 * len(c2))), len(c2))
        uns = np.flatnonzero((sp == "unseen") & (y == 1))
        extra = ""
        if len(uns):
            extra = f"   famille jamais vue (unseen, n={len(uns)}) : {(s[uns] > thr).mean() * 100:5.1f} % (dernier tirage)"
        print(f"  calib {lab:10} recall moy {rec.mean():5.1f} % (min {rec.min():5.1f}, IC ~{lo * 100:.0f}-{hi * 100:.0f})"
              f"   FPR moy {fpr.mean():.3f} % (max {fpr.max():.3f}){extra}")


if __name__ == "__main__":
    main()
