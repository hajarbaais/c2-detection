# P7 — Tableau de bord Streamlit (Aicha, Sprint 3)

Dépôt d'un PCAP → tableau des sessions (alertes en rouge) → détail + graphe SHAP → chronomètre.

| Fichier | Rôle |
|---|---|
| `app.py` | La page Streamlit (affichage uniquement, aucune détection recodée) |
| `dashboard_lib.py` | Fonctions sans Streamlit : mise en forme, contrôle du fichier déposé, données simulées |
| `../../tests/test_p7_dashboard.py` | 16 tests (pytest) |

## Lancer

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/Mac : source .venv/bin/activate)
pip install streamlit pandas numpy pyarrow   # mode démo
pip install scikit-learn==1.9.1 joblib shap torch   # vrais modèles + SHAP (Isolation Forest entraînés avec sklearn 1.9.1)
streamlit run p7_app_demo/app/app.py
```

La page s'ouvre sur <http://localhost:8501>.

## Fichiers de l'équipe à placer (hors Git, partagés par Drive)

| Fichier | Dossier |
|---|---|
| `sessions_pcap.parquet` (P2) | celui de votre choix, à saisir dans la barre latérale (défaut : variable `C2_P2_DIR`, sinon `~/Desktop/P2_livrables_v3/P2_livrables_v3/output`) |
| `features_dns.parquet` (P4) | `p4_features_dns_time/output/` |
| `features_tls.parquet`, `features_seq.npz` (P5) | `p5_features_tls_seq/output/` |
| `rules_thresholds.json`, `iforest_dns.joblib`, `iforest_web.joblib`, `tls_reference.joblib` (Wassima), `autoencoder.pt` (Oumaima) | `p6_models/models/` |
| `lstm_web_anomaly_packets.pt`, `tf_web_anomaly_packets.pt` (LSTM / Transformer, optionnels) | `p6_models/models/` — chargés seulement si `features_seq.npz` est présent |

Un fichier manquant désactive le détecteur concerné, sans erreur. Seul `sessions_pcap.parquet` est obligatoire.

## Les 3 sources de données

| Source | Ce qui est appelé | État |
|---|---|---|
| **Démo (données simulées)** | `dashboard_lib.demo_result()` | ✅ Marche sans données ni modèles. Bandeau « Données simulées » toujours affiché |
| **Sorties P2 déjà calculées** | `C2Pipeline.run_from_p2_output()` | ✅ Code prêt. Nécessite `sessions_pcap.parquet` (P2), `features_dns.parquet` (P4) et les modèles de `p6_models/models/` (Drive) |
| **Déposer un PCAP** | `C2Pipeline.run_pcap()` | ⏳ L'interface est prête, mais `extract` / `sessionize` lèvent encore `NotImplementedError` (P7.1). Un message clair s'affiche en attendant |

## Les 4 éléments de la tâche

| Élément | Comment |
|---|---|
| **Upload PCAP** | `st.file_uploader` (pcap, pcapng, cap ; 200 Mo max). Signature du fichier vérifiée. Le fichier est enregistré sous un **nom généré** (le nom donné par l'utilisateur n'est jamais réutilisé dans un chemin ou une commande), **jamais exécuté**, puis **supprimé** après l'analyse |
| **Tableau des sessions** | Une ligne par session, **alertes en rouge** et en tête. Filtres : alertes seulement, type, recherche. Cliquer une ligne ouvre le détail |
| **Détail + graphe SHAP** | Infos de la session, MITRE ATT&CK, alerte JSON (format P7.3). Graphe à partir de `top_features` (`name`, `value`, `impact`) : rouge = pousse vers C2, bleu = vers normal. SHAP calculé par le pipeline (P7.2, Farah) ; message explicatif si l'alerte vient seulement des règles |
| **Chronomètre** | `res["timings"]` du pipeline : une barre par étape (dont SHAP), temps total comparé à l'objectif **< 5 s**. Le chargement des modèles (une seule fois, grâce à `st.cache_resource`) est affiché à part |

## Dépendances avec l'équipe

| Qui | Quoi | Effet sur le tableau de bord |
|---|---|---|
| Wassima / Hajar (P7.1) | Brancher `extract` et `sessionize` dans `pipeline.py` | Le mode « Déposer un PCAP » fonctionnera sans changer `app.py` |
| Farah (P7.2) | ✅ SHAP intégré dans cette branche (`feature/farah-p7.2-shap`) | Le graphe s'affiche avec les vraies contributions |
| Salma (P7.3) | ✅ Intégré dans cette branche (`feature/p7.3-alert-json`) | Sévérité et MITRE réels |
| Oumaima (P7.6) | Ajouter `streamlit` (et `altair`) à `requirements-docker.txt` et activer le service `dashboard` de `docker-compose.yml` avec `streamlit run p7_app_demo/app/app.py` | Démo dans Docker |

## Sécurité

- Aucune vraie IP : seul `src_ip_hash` est affiché.
- Mode démo : domaines réservés `.example` / `.test` uniquement.
- Aucun fichier déposé ne reste sur le disque.
