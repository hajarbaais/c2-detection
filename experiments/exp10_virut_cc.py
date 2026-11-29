"""Experience 10 - Les 2 paires virut C&C ratees : quels indices restent ?

Pour chaque paire virut de test qui a des flux 'CC' (.binetflow) : sessions, ports, volumes, serveur deja
vu comme C2 au train (renseignement de menace), autres paires de la meme machine, et comparaison au benin.

Usage :
  python -I experiments/exp10_virut_cc.py --p2 <P2> --unified <...> --salt <secret_salt.txt> --binetflow <...>
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_exp import add_common_args, load_all  # noqa: E402
from exp8_misses_combo import pairs_with_keys  # noqa: E402
import exp9_push98 as e9  # noqa: E402


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__,
                         formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--salt", required=True)
    ap.add_argument("--binetflow", required=True)
    a = ap.parse_args()
    df = load_all(a, with_seq=False)
    e9.virut_check(df, a.salt, a.binetflow)
    web = df[df.group == "web"].copy()
    P = pairs_with_keys(web)
    keys = pd.Series(list(zip(P.src_ip_hash, P.dst_ip_hash)), index=P.index)
    cc_test = P[(P.family == "virut") & keys.isin(e9.VIRUT_CC) & (P.split == "test")]

    train_c2_dst = set(web[(web.split == "train") & (web.label == 1)].dst_ip_hash)
    train_c2_dst_virut = set(web[(web.split == "train") & (web.family == "virut")].dst_ip_hash)
    benign_dst = set(web[web.label == 0].dst_ip_hash)
    cols = ["session_type", "dst_port", "server_name", "orig_bytes", "resp_bytes", "duration", "n_events", "ts_start", "split"]
    for _, p in cc_test.iterrows():
        s = web[(web.src_ip_hash == p.src_ip_hash) & (web.dst_ip_hash == p.dst_ip_hash)]
        print(f"\n=== paire virut C&C (test) : {len(s)} sessions")
        print(s[cols].to_string(index=False))
        print(f"  serveur deja vu comme C2 au train : {p.dst_ip_hash in train_c2_dst}"
              f" (virut : {p.dst_ip_hash in train_c2_dst_virut}) ; serveur vu dans le benin : {p.dst_ip_hash in benign_dst}")
        host = P[P.src_ip_hash == p.src_ip_hash]
        print(f"  autres paires de la meme machine : {len(host) - 1} "
              f"(labels C2 : {int(host.label.sum()) - 1}, splits : {host.split.value_counts().to_dict()})")
        port = s.dst_port.mode().iloc[0]
        bp = web[(web.label == 0) & (web.dst_port == port)]
        print(f"  port {port} : {len(bp)} sessions benignes web sur ce port ; "
              f"C2 sur ce port : {int(((web.label == 1) & (web.dst_port == port)).sum())}")


if __name__ == "__main__":
    main()
