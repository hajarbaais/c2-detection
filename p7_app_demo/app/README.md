# P7 — Tableau de bord Streamlit (Aicha, Sprint 3)

Dépôt d'un PCAP → tableau des sessions (alertes en rouge) → détail + graphe SHAP → chronomètre.

📘 **Guide d'utilisation pour le groupe (chaque élément expliqué, avec captures) :** [`GUIDE_TABLEAU_DE_BORD.md`](GUIDE_TABLEAU_DE_BORD.md)

| Fichier | Rôle |
|---|---|
| `app.py` | La page Streamlit (affichage uniquement, aucune détection recodée) |
| `dashboard_lib.py` | Fonctions sans Streamlit : mise en forme, contrôle du fichier déposé, données simulées |
| `../../tests/test_p7_dashboard.py` | 21 tests (pytest) ; SHAP au clic : `tests/test_p7_shap.py` |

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
| **Détail + graphe SHAP** | Infos de la session, MITRE ATT&CK, alerte JSON (format P7.3). Graphe à partir de `top_features` (`name`, `value`, `impact`) : rouge = pousse vers C2, bleu = vers normal. SHAP de Farah (P7.2), **calculé au clic** sur l'alerte (`C2Pipeline.explain(res, [session_id])`), une seule fois par alerte ; message explicatif si l'alerte vient seulement des règles |
| **Chronomètre** | `res["timings"]` du pipeline : une barre par étape, temps de détection comparé à l'objectif **< 5 s**. Pour chaque alerte ouverte : détection + explication SHAP, comparé à 5 s. Le chargement des modèles (une seule fois, grâce à `st.cache_resource`) est affiché à part |

## Objectif « alerte < 5 s » : mesures

Le SHAP coûte cher s'il est calculé pour toutes les alertes d'un coup (9,4 s pour les 72 alertes de 5 000 sessions,
204 s pour les 2 340 alertes des 184 979 sessions). Le tableau de bord lance donc la **détection seule**
(`explain=False`), puis calcule le SHAP **de l'alerte ouverte**. La ligne de commande `pipeline.py` garde
le comportement d'origine (SHAP de toutes les alertes).

Mesures du 30/11/2026 (CPU, 5 000 sessions tirées au hasard, données P2 v3, **tous les détecteurs** :
règles, Isolation Forest, autoencodeur d'Oumaima, LSTM de Wassima) :

| Mesure | Temps |
|---|---|
| Chargement des modèles + préparation SHAP (une fois au démarrage, `warm_up_shap()`) | 7,2 s |
| Détection (lecture, features, scores, verdict, alertes JSON) | 0,99 s |
| Référence SHAP bénigne (une fois par analyse) | 0,24 s |
| SHAP d'une alerte : médiane / max (autoencodeur et IF ~0,10 s, LSTM ~0,01 s) | 0,10 s / 0,13 s |
| **Pire alerte : détection + explication** | **1,12 s ✅** (0 alerte sur 185 au-dessus de 5 s) |

L'import de la bibliothèque `shap` coûte ~1,9 s : il est fait au démarrage (`warm_up_shap()`), avec le
chargement des modèles, et n'est donc pas compté dans une alerte. L'onglet Performance l'affiche en gris.

Sur les 184 979 sessions d'un coup, la détection seule prend ~28 s (dont 22,5 s pour le LSTM) : c'est un
rejeu hors ligne du jeu complet (6 513 alertes, dont 2 825 vrais C2 sur 8 965), pas le cas « temps réel ». Pour la démo, garder 5 000 sessions.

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
