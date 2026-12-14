"""P7.1 - Squelette du pipeline bout-en-bout : PCAP -> sessions -> features -> scores -> verdict.

Objectif du squelette (sprint 2) : figer les INTERFACES entre les lots pour que chacun branche
son morceau sans casser les autres. Chaque étape est une méthode avec une entrée / sortie fixe :

    extract(pcap)            -> dossier de journaux (conn/dns/ssl/pkts)         [P2, tshark]
    sessionize(logs)         -> sessions (DataFrame) + events + events_pkts      [P2]
    features(sessions, ...)  -> 1 ligne par session_id                           [P4 + P5]
    score(features)          -> 1 colonne de score par modèle                    [P6]
    verdict(scores)          -> alert (0/1) + score final                        [P6 fusion]
    alerts(verdicts)         -> liste de dicts (format JSON SIEM)                [P7.3]

Les modèles sont chargés UNE SEULE FOIS dans __init__ (contrainte < 5 s par alerte).
Chaque étape est chronométrée (self.timings) pour suivre la latence dès maintenant.

État actuel :
  OK      score() : règles P6.1 + Isolation Forest P6.2 + autoencodeur P5.6 (Oumaima)
          (chaque détecteur est utilisé si son fichier existe dans p6_models/models/)
  OK      features() : P4 (features_dns.parquet) + P5 (features_tls.parquet, groupe web) ; rareté JA3/JA4
          et réputation recalculées avec la référence du bénin du train (models/tls_reference.joblib)
  OK      run_from_p2_output() : rejoue le pipeline sur des sorties P2/P4/P5 déjà calculées
  À FAIRE extract / sessionize sur un PCAP live (réutiliser p2_01_extract / p2_02_sessions)
  À FAIRE features() en mémoire : Hajar/Imane exposent une fonction compute(sessions, events, pkts)
  OK      explications SHAP P7.2 sur les sessions alertées
  OK      LSTM et Transformer optionnels à partir des séquences P5
  À FAIRE fusion (Oumaima S3), JSON + MITRE (Salma)

Usage :
  python -I p7_app_demo/pipeline.py --p2 DOSSIER_OUTPUT_P2 [--p5 DOSSIER_P5_OUTPUT] [--limit 5000]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # dossier p7_app_demo
from alerts import build_alert  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "p6_models" / "scripts"))
from p6_common import GROUPS, MODELS_DIR, P4_FEATURES, p2_dir, to_matrix  # noqa: E402
from p6_01_rule_baselines import predict as rules_predict  # noqa: E402
from p6_01_rule_baselines import rule_scores, RULES  # noqa: E402
from p6_tls import apply_tls_reference, load_reference, merge_p5, read_parquet_safe  # noqa: E402
from p7_app_demo.shap_explanations import (  # noqa: E402
    BACKGROUND_SIZE, benign_training_rows, explain_alerts,
)
from p7_app_demo.sequence_explanations import SequenceExplanations  # noqa: E402
from p7_app_demo.live_features import compute_dns_features  # noqa: E402

sys.path.insert(0, str(REPO / "experiments"))      # build_pairs (detecteur web par paire de Salma)
sys.path.insert(0, str(REPO / "p4_features_dns_time" / "scripts"))  # periodicity (utilise par build_pairs)

P5_DIR = REPO / "p5_features_tls_seq" / "output"   # features_tls.parquet d'Imane (mode hors-ligne)
AE_FILE = "autoencoder.pt"
GBM_WEB_FILE = "gbm_web.joblib"                     # detecteur paire + reputation (Salma, gradient boosting)
GBM_DNS_FILE = "gbm_dns.joblib"                     # detecteur DNS entropie/rythme (Salma, gradient boosting)


class C2Pipeline:
    """Chaîne de détection. Instancier une fois, appeler run_*() pour chaque capture."""

    def __init__(self, models_dir: Path = MODELS_DIR, use_iforest: bool = True,
                 use_autoencoder: bool = True, use_gbm: bool = True, p5_dir: Path | None = P5_DIR,
                 shap_reference: pd.DataFrame | None = None, lstm_path: Path | None = None,
                 transformer_path: Path | None = None):
        self.timings: dict[str, float] = {}
        self._live_events = None          # events DNS en mémoire (mode PCAP live) ; None = mode P2 parquet
        self.p5_dir = Path(p5_dir) if p5_dir else None
        self.shap_reference = (benign_training_rows(shap_reference)
                               if shap_reference is not None else None)
        with self._timer("load_models"):
            self.models = self._load_models(models_dir) if use_iforest else {}
            self.rule_thresholds = self._load_rule_thresholds(models_dir)
            self.tls_reference = load_reference(models_dir)
            self.autoencoder = self._load_autoencoder(models_dir) if use_autoencoder else None
            self.gbm = self._load_gbm(models_dir) if use_gbm else {}
            self.sequence_models = None
            if lstm_path or transformer_path:
                if self.p5_dir is None:
                    raise ValueError("The sequence models require a P5 output directory")
                self.sequence_models = SequenceExplanations(self.p5_dir, lstm_path, transformer_path)

    def warm_up_shap(self) -> float:
        """Prépare SHAP une fois au démarrage (import de la bibliothèque ~2 s, références des séquences).

        Ajouté au temps « load_models » : ce coût n'est payé qu'une fois, pas à chaque alerte."""
        t0 = time.perf_counter()
        try:
            import shap  # noqa: F401
        except ImportError:
            pass
        if self.sequence_models:
            self.sequence_models.prepare_references()
        elapsed = time.perf_counter() - t0
        self.timings["load_models"] = self.timings.get("load_models", 0.0) + elapsed
        return elapsed

    # ------------------------------------------------------------------ utilitaires
    @contextmanager
    def _timer(self, step: str):
        t0 = time.perf_counter()
        yield
        self.timings[step] = time.perf_counter() - t0

    @staticmethod
    def _load_rule_thresholds(models_dir: Path) -> dict:
        """Seuils calibrés de P6.1 (rules_thresholds.json) sinon seuils experts."""
        path = Path(models_dir) / "rules_thresholds.json"
        if path.exists():
            return json.loads(path.read_text())
        return {name: thr for name, _, _, thr in RULES}

    @staticmethod
    def _load_models(models_dir: Path) -> dict:
        import joblib
        models = {}
        for group in GROUPS:
            path = Path(models_dir) / f"iforest_{group}.joblib"
            if path.exists():
                models[group] = joblib.load(path)
        if not models:
            print(f"[pipeline] aucun modèle dans {models_dir} : lancer p6_02_isolation_forest.py "
                  "(seules les règles seront utilisées)")
        return models

    @staticmethod
    def _load_gbm(models_dir: Path) -> dict:
        """Detecteurs gradient boosting de Salma (gbm_web/gbm_dns.joblib) : paire+reputation et DNS.

        Les entrainer + sauvegarder : python -I experiments/train_pipeline_detectors.py --p2 ... --unified ...
        """
        import joblib
        gbm = {}
        for key, fn in (("web", GBM_WEB_FILE), ("dns", GBM_DNS_FILE)):
            path = Path(models_dir) / fn
            if path.exists():
                try:
                    gbm[key] = joblib.load(path)
                except Exception as e:                       # sklearn cassé, version, etc.
                    print(f"[pipeline] {fn} present mais non charge ({e})")
        if gbm:
            print(f"[pipeline] detecteur gradient boosting (Salma) actif : {sorted(gbm)} "
                  "(prime sur l'Isolation Forest)")
        return gbm

    @staticmethod
    def _gbm_ensemble_score(art: dict, X) -> np.ndarray:
        """Moyenne des decision_function normalises (meme echelle qu'a l'entrainement)."""
        return np.mean([(m.decision_function(X) - mu) / sd
                        for m, (mu, sd) in zip(art["models"], art["norms"])], axis=0)

    @staticmethod
    def _load_autoencoder(models_dir: Path):
        """autoencoder.pt (Oumaima, P5.6b) : modèle + prétraitement + seuil de chaque groupe."""
        path = Path(models_dir) / AE_FILE
        if not path.exists():
            print(f"[pipeline] {path.name} absent (à récupérer sur le Drive) : autoencodeur désactivé")
            return None
        try:
            from p5_6b_autoencoder_train import load_autoencoder, score_autoencoder
        except ImportError as e:   # torch non installé
            print(f"[pipeline] autoencodeur désactivé ({e})")
            return None
        return {"groups": load_autoencoder(path), "score": score_autoencoder}

    @staticmethod
    def _usable(df: pd.DataFrame, cols: list[str], name: str, group: str) -> bool:
        """Un détecteur n'est appliqué que si toutes ses colonnes sont présentes (sinon : NaN + message)."""
        missing = [c for c in cols if c not in df.columns]
        if missing:
            print(f"[pipeline] {name}/{group} ignoré : colonnes absentes {missing[:3]}"
                  f"{'...' if len(missing) > 3 else ''} (features P5 non chargées ?)")
        return not missing

    # ------------------------------------------------------------------ étapes
    def extract(self, pcap: Path) -> dict:
        """PCAP -> journaux en mémoire (conn / dns / ssl / x509 / pkts), via tshark (code P2 réutilisé)."""
        import os
        import tempfile
        sys.path.insert(0, str(REPO / "p2_ingestion" / "scripts"))
        import p2_01_extract as ex
        from p2_common import HTTP_PORTS, HTTPS_PORTS, TSHARK
        if not Path(TSHARK).exists():
            raise FileNotFoundError(
                f"tshark introuvable ({TSHARK}). Installer Wireshark pour le mode PCAP live.")
        tsv = Path(tempfile.gettempdir()) / f"c2live_{os.getpid()}_{abs(hash(str(pcap)))}.tsv"
        try:
            rc, err = ex.run_tshark(Path(pcap), tsv)
            raw, pk = ex.load_packets(tsv)
            raw = raw.reset_index(drop=True)
            pk = pk.reset_index(drop=True)
            conn, tcp = ex.build_conn(pk)
            dns = ex.build_dns(raw, pk)
            ssl, x5 = ex.build_ssl_x509(raw, pk)
            if not tcp.empty:
                web_uids = set(conn.loc[conn["resp_p"].isin(HTTPS_PORTS | HTTP_PORTS), "uid"])
                if not ssl.empty:
                    web_uids |= set(ssl["uid"])
                pk_web = tcp[(tcp["tcplen"] > 0) & tcp["stream"].isin(web_uids)]
                pkts = pk_web[["stream", "ts", "is_orig", "tcplen"]].rename(columns={"stream": "uid"})
            else:
                pkts = pd.DataFrame(columns=["uid", "ts", "is_orig", "tcplen"])
        finally:
            tsv.unlink(missing_ok=True)
        return {"conn": conn, "dns": dns, "ssl": ssl, "x509": x5, "pkts": pkts}

    def sessionize(self, logs: dict):
        """Journaux -> (sessions, events, events_pkts) sans labels (mode live), code P2 réutilisé."""
        sys.path.insert(0, str(REPO / "p2_ingestion" / "scripts"))
        import p2_02_sessions as se
        # sel fixe en mémoire : l'anonymisation doit seulement être cohérente À L'INTÉRIEUR de la
        # capture (groupement par paire). On n'écrit pas le secret_salt.txt du projet.
        salt = "c2-live-demo-salt"
        window, rel = 3600.0, "live"
        parts_s, parts_e, parts_p = [], [], []
        dns = logs["dns"]
        if not dns.empty:
            s, e = se.dns_sessions(dns, rel, "live", window)
            if s is not None:
                parts_s.append(s); parts_e.append(e)
        conn = logs["conn"]
        if not conn.empty:
            s, e, p = se.web_sessions(conn, logs["ssl"], logs["x509"], logs["pkts"], rel, window)
            if s is not None:
                parts_s.append(s); parts_e.append(e); parts_p.append(p)
        if not parts_s:
            empty = pd.DataFrame()
            return empty, empty, empty
        S = pd.concat(parts_s).reset_index(names="session_id")
        # colonnes absentes en mode live (pas de catalogue ni de labels)
        S["file"] = rel
        S["label"], S["family"], S["split"] = 0, "live", "live"
        S["duration"] = S["ts_end"] - S["ts_start"]
        # anonymisation des IP (cohérente à l'intérieur de la capture)
        S["src_ip_hash"] = se.anon(S["src_ip"], salt)
        S["dst_ip_hash"] = se.anon(S["dst_ip"], salt)
        S["session_key"] = se.anon(S["session_key"], salt)
        S = S.drop(columns=["src_ip", "dst_ip"])
        E = pd.concat(parts_e, ignore_index=True).sort_values(["session_id", "ts"], kind="stable")
        E["seq"] = E.groupby("session_id").cumcount().astype("int32")
        start = S.set_index("session_id")["ts_start"]
        E["t_rel"] = E["ts"] - E["session_id"].map(start)
        if parts_p:
            P = pd.concat(parts_p, ignore_index=True).sort_values(["session_id", "ts"], kind="stable")
            P["seq"] = P.groupby("session_id").cumcount().astype("int32")
            P["direction"] = np.where(P["is_orig"], "up", "down")
        else:
            P = pd.DataFrame(columns=["session_id", "ts", "direction", "size"])
        return S, E, P

    def features(self, sessions: pd.DataFrame, features_path: Path = P4_FEATURES) -> pd.DataFrame:
        """Sessions -> features. Pour l'instant : relit features_dns.parquet produit par les scripts P4.

        Contrat : renvoie EXACTEMENT les lignes de `sessions` (jointure gauche sur session_id),
        avec une colonne `group` (dns / web). Les sessions sans features gardent des NaN.
        """
        # mode PCAP live : features DNS calculées en mémoire (P4 reproduit), pas de parquet P4/P5
        if self._live_events is not None:
            df = sessions.copy()
            df["group"] = df["session_type"].map({t: g for g, ts in GROUPS.items() for t in ts})
            dns_feat = compute_dns_features(sessions, self._live_events)
            return df.merge(dns_feat, on="session_id", how="left")
        feats = read_parquet_safe(features_path) if Path(features_path).exists() else pd.DataFrame(
            {"session_id": pd.Series(dtype=str)})
        df = sessions.merge(feats, on="session_id", how="left")
        df["group"] = df["session_type"].map({t: g for g, ts in GROUPS.items() for t in ts})
        # features P5 (TLS, Imane) : groupe web seulement, puis référence « bénin du train »
        if self.p5_dir and (self.p5_dir / "features_tls.parquet").exists():
            df = merge_p5(df, self.p5_dir)
            if self.tls_reference is not None:
                df = apply_tls_reference(df, self.tls_reference)
            else:
                print("[pipeline] tls_reference.joblib absent : rareté/réputation P5 d'origine "
                      "(lancer p6_02_isolation_forest.py --p5 ...)")
        return df

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Features -> scores (1 colonne par détecteur, élevé = suspect) + alertes par détecteur."""
        out = pd.DataFrame({"session_id": df["session_id"].to_numpy()}, index=df.index)
        rs = rule_scores(df)
        out["rules_alert"] = rules_predict(rs, self.rule_thresholds)["R_any"].to_numpy()
        out["iforest_score"] = np.nan
        out["iforest_alert"] = False
        for group, b in self.models.items():
            m = (df["group"] == group).to_numpy()
            if m.any() and self._usable(df, b["columns"], "iforest", group):
                s = self._iforest_score(b, df[m])
                out.loc[m, "iforest_score"] = s
                out.loc[m, "iforest_alert"] = s > b["threshold"]
        if self.autoencoder:
            groups = {g: b for g, b in self.autoencoder["groups"].items()
                      if self._usable(df, b["cols"], "autoencoder", g)}
            ae = self.autoencoder["score"](groups, df)
            out["ae_score"] = ae["ae_score"].to_numpy()
            out["ae_alert"] = ae["ae_alert"].astype(bool).to_numpy()
        # detecteur gradient boosting de Salma (web par paire + DNS) : plus precis que l'Isolation Forest
        out["gbm_score"] = np.nan
        out["gbm_alert"] = False
        out["gbm_conf"] = np.nan    # score / seuil (>1 = au-dessus de la frontiere de decision)
        out["ioc_hit"] = False      # destination/domaine deja connu comme C2 (liste d'IOC / blocage de domaine)
        if self.gbm:
            self._score_gbm(df, out)
        if self.sequence_models:
            self.sequence_models.add_scores(out, df)
        return out

    @staticmethod
    def _iforest_score(bundle: dict, rows: pd.DataFrame) -> np.ndarray:
        return -bundle["model"].score_samples(to_matrix(rows, bundle["columns"]))

    def _score_gbm(self, df: pd.DataFrame, out: pd.DataFrame) -> None:
        """Remplit gbm_score / gbm_alert : DNS au niveau session, web au niveau PAIRE (re-mappe)."""
        self._pairs = None   # reinitialise les paires conservees (SHAP web en direct)
        gd = self.gbm.get("dns")
        if gd is not None:
            m = (df["group"] == "dns").to_numpy()
            if m.any() and self._usable(df, gd["columns"], "gbm", "dns"):
                s = self._gbm_ensemble_score(gd, to_matrix(df[m], gd["columns"]))
                base = s > gd["threshold"]
                out.loc[m, "gbm_score"] = s
                out.loc[m, "gbm_conf"] = s / gd["threshold"] if gd["threshold"] else np.nan
                # Blocage de domaine (exp9) DESACTIVE : il propageait l'alerte a toutes les sessions
                # partageant un domaine deja flagge. Mesure sur le split test : il ajoutait 81 faux positifs
                # (dont des sessions benignes) pour ne gagner que 9 detections de trafic DNS banal (neris/virut/
                # rbot, labellise C2 par convention). Mauvais compromis -> on ne garde que le score propre.
                # L'exfiltration DNS reste detectee a 100 % (par son propre score, pas par la propagation).
                out.loc[m, "gbm_alert"] = base
        gw = self.gbm.get("web")
        if gw is not None:
            web = df[df["group"] == "web"]
            if not len(web):
                return
            try:
                from exp2_pair_beaconing import build_pairs   # paires machine<->serveur
            except Exception as e:                            # torch/sklearn absent : on saute le web
                print(f"[pipeline] gbm web ignore ({e})")
                return
            try:
                P = build_pairs(web, gw["dst_rep"])            # dst_rep = reputation du benin de train (dict)
            except KeyError as e:                             # colonnes label/family/split absentes (pcap live)
                print(f"[pipeline] gbm web ignore (colonne manquante {e})")
                return
            if not len(P):
                return
            # attacher les cles (src, dst) de chaque paire (meme logique que pairs_with_keys d'exp8)
            g = web.groupby(["src_ip_hash", "dst_ip_hash"]).size()
            keys = g[g >= gw["minc"]].reset_index()[["src_ip_hash", "dst_ip_hash"]]
            P = pd.concat([P.reset_index(drop=True), keys.reset_index(drop=True)], axis=1)
            self._pairs = P   # conserve les paires (features + cles + label) pour le SHAP web en direct
            X = np.nan_to_num(P[gw["columns"]].to_numpy("float32"), nan=-1.0, posinf=0.0, neginf=0.0)
            s = self._gbm_ensemble_score(gw, X)
            known = set(gw.get("known_c2", []))   # liste d'IOC : serveurs deja vus comme C2 au train
            thr = gw["threshold"]
            # par paire : (score, alerte, confiance = score/seuil, IOC = destination deja connue comme C2)
            by_pair = {(r.src_ip_hash, r.dst_ip_hash):
                       (sc, bool(sc > thr or r.dst_ip_hash in known),
                        sc / thr if thr else np.nan, bool(r.dst_ip_hash in known))
                       for r, sc in zip(P.itertuples(), s)}
            keys = list(zip(web["src_ip_hash"], web["dst_ip_hash"]))
            miss = (np.nan, False, np.nan, False)
            out.loc[web.index, "gbm_score"] = [by_pair.get(k, miss)[0] for k in keys]
            out.loc[web.index, "gbm_alert"] = [by_pair.get(k, miss)[1] for k in keys]
            out.loc[web.index, "gbm_conf"] = [by_pair.get(k, miss)[2] for k in keys]
            out.loc[web.index, "ioc_hit"] = [by_pair.get(k, miss)[3] for k in keys]

    def verdict(self, scores: pd.DataFrame) -> pd.DataFrame:
        """Scores -> verdict final. Provisoire : alerte si AU MOINS un détecteur alerte.

        TODO S3 (Oumaima, P6.6) : remplacer par la fusion calibrée AE + séquentiel.
        """
        v = scores.copy()
        if self.gbm and "gbm_alert" in v.columns:
            # le detecteur de Salma prime : on n'utilise PAS l'Isolation Forest dans le verdict
            # (il sur-alerte le trafic automatique benin : pub, CDN, telemetrie)
            alert_cols = [c for c in ("gbm_alert", "rules_alert") if c in v.columns]
        else:
            alert_cols = [c for c in v.columns if c.endswith("_alert")]
        v["alert"] = v[alert_cols].any(axis=1).astype("int8")
        v["detectors"] = v[alert_cols].apply(lambda r: ",".join(c[:-6] for c in alert_cols if r[c]), axis=1)
        v["severity"] = self._confidence_severity(v)
        return v

    # seuil de confiance : score >= 1.25 x seuil de decision = marge nette au-dessus de la frontiere
    STRONG_CONF = 1.25

    @classmethod
    def _confidence_severity(cls, v: pd.DataFrame) -> np.ndarray:
        """Severite par CONFIANCE que c'est vraiment du C2 (on n'a pas la criticite des machines) :
        high   = destination/domaine deja connu comme C2 (IOC) OU modele + regles d'accord ;
        medium = modele (gbm) seul avec une marge nette au-dessus du seuil (score >= 1.25 x seuil) ;
        low    = modele juste au-dessus du seuil, ou regles seules."""
        n = len(v)
        alert = (v["alert"] == 1).to_numpy() if "alert" in v else np.zeros(n, bool)
        ioc = v["ioc_hit"].fillna(False).to_numpy(bool) if "ioc_hit" in v else np.zeros(n, bool)
        gbm = v["gbm_alert"].fillna(False).to_numpy(bool) if "gbm_alert" in v else np.zeros(n, bool)
        rules = v["rules_alert"].fillna(False).to_numpy(bool) if "rules_alert" in v else np.zeros(n, bool)
        conf = v["gbm_conf"].to_numpy(float) if "gbm_conf" in v else np.full(n, np.nan)
        high = alert & (ioc | (gbm & rules))
        medium = alert & ~high & gbm & (conf >= cls.STRONG_CONF)   # NaN >= x -> False
        low = alert & ~high & ~medium
        return np.where(high, "high", np.where(medium, "medium", np.where(low, "low", "")))

    def _shap_scorers(self, group: str):
        """Yield triggering scores in order of priority for the three JSON slots."""
        gd = self.gbm.get("dns")
        if group == "dns" and gd is not None:   # detecteur de Salma : SHAP sur les features DNS par session
            def gbm_dns_score(rows):
                return self._gbm_ensemble_score(gd, to_matrix(rows, gd["columns"]))
            yield "gbm_alert", gd["columns"], gbm_dns_score
        if self.autoencoder and group in self.autoencoder["groups"]:
            bundle = self.autoencoder["groups"][group]

            def ae_score(rows):
                return self.autoencoder["score"]({group: bundle}, rows.assign(group=group))["ae_score"].to_numpy()

            yield "ae_alert", bundle["cols"], ae_score
        if group in self.models:
            forest = self.models[group]

            def iforest_score(rows):
                return self._iforest_score(forest, rows)

            yield "iforest_alert", forest["columns"], iforest_score

    @staticmethod
    def alerts(df: pd.DataFrame, verdicts: pd.DataFrame) -> list[dict]:
        """Verdicts -> alertes JSON. Format PROVISOIRE ; schéma final + MITRE : Salma (P7.3)."""
        alerted = verdicts[verdicts["alert"] == 1].join(
            df[["session_type", "src_ip_hash", "parent_domain", "server_name", "ts_start"]])
        return [build_alert(r) for r in alerted.itertuples()]

    # ------------------------------------------------------------------ points d'entrée
    def run_from_p2_output(self, p2: Path, limit: int | None = None,
                           session_ids: list[str] | None = None, explain: bool = True) -> dict:
        """Rejoue le pipeline à partir des sorties P2 + P4 déjà calculées (mode hors-ligne).

        explain=False : détection seule (objectif < 5 s) ; le SHAP se calcule ensuite alerte
        par alerte avec explain(res, [session_id]) (tableau de bord : au clic)."""
        t0 = time.perf_counter()
        self._live_events = None          # mode parquet P2
        with self._timer("load_sessions"):
            sessions = read_parquet_safe(Path(p2) / "sessions_pcap.parquet")
            reference_sessions = benign_training_rows(sessions) if limit or session_ids else None
            if session_ids:
                if limit:
                    raise ValueError("limit and session_ids are mutually exclusive")
                sessions = sessions.loc[sessions["session_id"].isin(session_ids)]
                missing = set(session_ids) - set(sessions["session_id"])
                if missing:
                    raise ValueError(f"Unknown session IDs: {', '.join(sorted(missing))}")
            elif limit:
                sessions = sessions.sample(min(limit, len(sessions)), random_state=0)
            sessions = sessions.reset_index(drop=True)
        return self._run(sessions, t0, reference_sessions, explain=explain)

    def run_pcap(self, pcap: Path, explain: bool = True) -> dict:
        """Mode live : dépôt d'un PCAP -> extraction tshark -> sessionisation -> features en mémoire -> scoring."""
        t0 = time.perf_counter()
        with self._timer("extract"):
            logs = self.extract(pcap)
        with self._timer("sessionize"):
            sessions, events, _pkts = self.sessionize(logs)
        if not len(sessions):
            raise ValueError("Aucune session exploitable dans ce PCAP (ni DNS, ni web TLS/HTTP).")
        self._live_events = events        # active le calcul des features DNS en mémoire
        try:
            return self._run(sessions, t0, explain=explain)
        finally:
            self._live_events = None

    def _run(self, sessions: pd.DataFrame, t0: float,
             reference_sessions: pd.DataFrame | None = None, explain: bool = True) -> dict:
        self.timings.pop("shap", None)
        with self._timer("features"):
            df = self.features(sessions)
        with self._timer("score"):
            scores = self.score(df)
        with self._timer("verdict"):
            verdicts = self.verdict(scores)
        with self._timer("alerts"):
            alerts = self.alerts(df, verdicts)
            for alert in alerts:
                alert["top_features"] = []
            sequence_scores = verdicts.columns.intersection(["lstm_score", "transformer_score"])
            if sequence_scores.size:
                scores_by_id = verdicts.set_index("session_id")[sequence_scores]
                for alert in alerts:
                    row = scores_by_id.loc[alert["session_id"]]
                    alert["scores"].update({name: round(float(value), 4) for name, value in row.items()
                                            if pd.notna(value)})
        res = {"verdicts": verdicts, "alerts": alerts, "data": df, "explained": set(),
               "_pairs": getattr(self, "_pairs", None),   # paires web (pour le SHAP web en direct au clic)
               "_shap": {"reference_sessions": reference_sessions, "reference": None}}
        if explain:
            with self._timer("shap"):
                self.explain(res)
        self.timings["total"] = time.perf_counter() - t0
        res["timings"] = dict(self.timings)
        return res

    def explain(self, res: dict, session_ids: list[str] | None = None) -> float:
        """SHAP (P7.2) des alertes de `res` : toutes, ou seulement `session_ids`.

        Remplit alert["top_features"] et res["explained"] ; renvoie la durée en secondes, SANS la
        préparation de la référence bénigne (faite une fois par analyse, notée à part dans
        res["timings"]["shap_reference"]). Une alerte déjà expliquée n'est pas recalculée."""
        t0 = time.perf_counter()
        prep = 0.0
        verdicts, df, alerts = res["verdicts"], res["data"], res["alerts"]
        explained = res.setdefault("explained", set())
        ids = verdicts["session_id"].astype(str)
        wanted = verdicts["alert"].eq(1) & ~ids.isin(explained)
        if session_ids is not None:
            wanted &= ids.isin([str(s) for s in session_ids])
        if not wanted.any():
            return time.perf_counter() - t0
        targets = verdicts.assign(alert=wanted.astype("int8"))
        sequence_explanations = self.sequence_models.explain(targets) if self.sequence_models else {}
        model_flags = targets.columns.intersection(["gbm_alert", "ae_alert", "iforest_alert"])
        explainable = wanted & targets[model_flags].any(axis=1)
        explainable &= ~ids.isin(sequence_explanations)
        explanations = {}
        if explainable.any():
            if res.get("_shap", {}).get("reference") is None:
                t_ref = time.perf_counter()
                self._shap_reference(res)
                prep = time.perf_counter() - t_ref
                if "timings" in res:
                    res["timings"]["shap_reference"] = prep
            explanations = explain_alerts(df, targets.assign(alert=explainable),
                                          self._shap_reference(res), self._shap_scorers)
        explanations.update(sequence_explanations)
        done = set(ids[wanted])
        for alert in alerts:
            sid = str(alert["session_id"])
            if sid in done:
                alert["top_features"] = explanations.get(sid, [])
        explained |= done
        return time.perf_counter() - t0 - prep

    def explain_gbm(self, res: dict, session_id) -> list[dict]:
        """SHAP EN DIRECT du detecteur gbm pour UNE session : DNS par session, web par PAIRE.

        Sert de dernier recours quand le SHAP standard est vide (alerte DNS par regles, alerte web
        hors du perimetre precalcule). Renvoie [{name, value, impact}, ...] (max 3)."""
        from shap_explanations import BACKGROUND_SIZE, explain_top_features  # noqa: E402
        df = res["data"]
        row = df[df["session_id"].astype(str) == str(session_id)]
        if row.empty:
            return []
        group = row["group"].iloc[0]
        try:
            if group == "dns" and self.gbm.get("dns"):
                art = self.gbm["dns"]
                lbl = df["label"] if "label" in df else pd.Series(0, index=df.index)
                benign = df[(df["group"] == "dns") & (lbl == 0)]
                if benign.empty:
                    return []
                bg = benign.sample(min(len(benign), BACKGROUND_SIZE), random_state=0)
                score = lambda r: self._gbm_ensemble_score(art, to_matrix(r, art["columns"]))  # noqa: E731
                return explain_top_features(score, row, bg, art["columns"])[0]
            if group == "web" and self.gbm.get("web"):
                P = res.get("_pairs")
                if P is None or not len(P):
                    return []
                pr = P[(P["src_ip_hash"] == row["src_ip_hash"].iloc[0])
                       & (P["dst_ip_hash"] == row["dst_ip_hash"].iloc[0])]
                benign = P[P["label"] == 0]
                if pr.empty or benign.empty:
                    return []
                art = self.gbm["web"]
                bg = benign.sample(min(len(benign), BACKGROUND_SIZE), random_state=0)
                def score(r):
                    x = np.nan_to_num(r[art["columns"]].to_numpy("float32"), nan=-1.0, posinf=0.0, neginf=0.0)
                    return self._gbm_ensemble_score(art, x)
                return explain_top_features(score, pr, bg, art["columns"])[0]
        except Exception as e:                               # SHAP indispo : on degrade proprement
            print(f"[pipeline] SHAP gbm en direct indisponible ({e})")
        return []

    def _shap_reference(self, res: dict) -> pd.DataFrame:
        """Sessions bénignes d'entraînement servant de référence SHAP (calculées une fois par résultat)."""
        cache = res.setdefault("_shap", {"reference_sessions": None, "reference": None})
        if cache["reference"] is None:
            reference = self.shap_reference
            reference_sessions = cache["reference_sessions"]
            if reference is None and reference_sessions is not None:
                groups = {t: g for g, types in GROUPS.items() for t in types}
                samples = [rows.sample(min(len(rows), BACKGROUND_SIZE), random_state=0)
                           for _, rows in reference_sessions.groupby(reference_sessions["session_type"].map(groups))]
                if samples:
                    reference = self.features(pd.concat(samples))
            if reference is None:
                reference = benign_training_rows(res["data"])
            cache["reference"] = reference
        return cache["reference"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p2", help="dossier output de P2")
    ap.add_argument("--p5", help="dossier p5_output (features_tls.parquet) ; défaut : "
                                 "p5_features_tls_seq/output")
    ap.add_argument("--lstm", type=Path, help="checkpoint P6.3 du LSTM")
    ap.add_argument("--transformer", type=Path, help="checkpoint P6.5 du Transformer")
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int, help="nb de sessions tirées au hasard (test rapide)")
    selection.add_argument("--session-id", action="append", help="session précise, option répétable")
    args = ap.parse_args()

    pipe = C2Pipeline(p5_dir=Path(args.p5) if args.p5 else P5_DIR,
                      lstm_path=args.lstm, transformer_path=args.transformer)
    res = pipe.run_from_p2_output(p2_dir(args.p2), limit=args.limit, session_ids=args.session_id)
    v, df = res["verdicts"], res["data"]
    n_alert = int(v["alert"].sum())
    print(f"[pipeline] {len(v):,} sessions -> {n_alert:,} alertes")
    if "label" in df:
        tp = int(((v["alert"] == 1) & (df["label"] == 1)).sum())
        print(f"           dont {tp:,} vrais C2 sur {int((df['label'] == 1).sum()):,} C2 présents")
        for col in [c for c in v.columns if c.endswith("_alert")]:
            print(f"           {col:<14} {int(v[col].sum()):>7,} alertes")
    print("[pipeline] chronométrage (s) :", {k: round(t, 3) for k, t in res["timings"].items()})
    if res["alerts"]:
        print("[pipeline] exemple d'alerte :", res["alerts"][0])


if __name__ == "__main__":
    main()
