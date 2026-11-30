# Analyse SHAP — branche `feature/farah-shap`

## Portée et audit du modèle

La branche analysée est basée sur `origin/feature/salma-experiments` au commit `52eca00` (résultats Exp11 Salma). Aucun checkpoint HistGradientBoosting n'est sauvegardé sur cette branche : `p6_models/models` ne contient que `.gitkeep`. Les résultats Salma sont générés par des scripts qui réentraînent les estimateurs à chaque exécution.

Le calcul a donc **reconstruit les estimateurs HistGradientBoosting** avec les paramètres, graines et masques d'entraînement des scripts Salma. Pour le DNS, les six plis par fichier d'Exp5 sont reproduits. Pour le web, les cinq HGB de chaque composant Exp11 sont refaits avec les annotations Virut obtenues via le sel fourni. Les estimateurs servent uniquement à l'analyse XAI hors ligne; aucun modèle applicatif, seuil ni résultat historique n'a été remplacé.

Le classifieur DNS HGB reçoit `dns_*` P4, `duration`, `n_events` et les résumés `seq_*` de P5. Le prétraitement `to_matrix` et les filtres de labels proviennent des modules P6/Exp5 de la branche. P2/P4/P5 contiennent les mêmes 184 979 identifiants de session. Le calcul explique 42 sessions C2 tenues à l'écart dans les plis, plus 240 sessions bénignes du split de comparaison échantillonnées à raison de 40 par pli. Le fond SHAP est échantillonné parmi les bénignes du train+validation de chaque pli.

Empreintes SHA-256 des entrées lues : P2 `sessions_pcap.parquet` = `528D15BD125D96C583FB13CCC82CB419411DB86DA9673389603491540C9ADCAC`; P4 `features_dns.parquet` = `2302895E29DB5DD3DFA5CC1BEEB13E6E913461FFADA47879A08BBFEF0C6E1855`; P5 `features_seq.npz` = `AE132FA61BC06008F87A7EA00EF08B61F4765512518D6C2CB794638E2DD362AD`.

Explainer : `shap.TreeExplainer`, perturbation interventional. DNS : contributions sur `predict_proba` de la classe C2. Web : contributions à la moyenne des scores `decision_function` normalisés comme dans Exp11. SHAP a vérifié l'additivité; l'erreur maximale observée sur les membres des ensembles web est inférieure à 1,4e-8. Les graphiques SVG sont produits hors ligne sans dépendance supplémentaire à Matplotlib. Cette couche n'est pas appelée par le pipeline Streamlit ni par la prédiction en temps réel.

## Résultats DNS calculés

| Rang | Feature | Mean |SHAP| en probabilité | Lecture |
|---:|---|---:|---|
| 1 | `dns_events_per_hour` | 0,052631 | Feature la plus influente du HGB analysé |
| 2 | `dns_entropy_max` | 0,047308 | Deuxième; l'entropie maximale contribue réellement fortement dans ces plis |
| 3 | `dns_qname_len_max` | 0,036450 | Troisième |
| 4 | `dns_periodicity_score` | 0,007569 | Présente et contributive, mais loin derrière les trois premières |
| 6 | `dns_iat_mean` | 0,000000195 | Contribution pratiquement nulle malgré son rang numérique (égalité/ties proches de zéro) |
| 32–35 | `dns_iat_median`, `dns_iat_std`, `dns_iat_cv` et autre IAT | 0 | Pas de contribution détectable dans ces explications |

**Conclusion XAI :** l'entropie DNS (`dns_entropy_max`) est un facteur majeur pour ce composant HGB (rang 2). Le score de périodicité est présent (rang 4), mais moins important. Les IAT DNS ne sont pas des facteurs prédictifs clés ici : leurs contributions SHAP sont nulles ou quasi nulles. Le principal facteur est `dns_events_per_hour`. Aucune feature explicitement nommée `jitter` n'est fournie à ce modèle; `dns_period_dominant` et `dns_periodicity_score` sont présentes.

Ces importances décrivent le comportement appris sur les données et les plis disponibles; elles ne démontrent ni causalité ni généralisation au-delà de ces captures.

## Limite du résultat final DNS

`RESULTATS_SALMA.md` indique que la détection DNS 42/42 ajoute une règle de blocage du domaine commun aux sessions C2 du jeu étudié. Cette règle déterministe n'est pas une feature du HGB et n'est pas expliquée par la figure SHAP. Le rapport ne doit donc pas attribuer au HGB seul le résultat 42/42.

## Limite du résultat final web

Le dernier Exp11 web est une décision composée : moyenne de cinq HGB sur les paires, moyenne de cinq HGB DoH, puis une règle de renseignement sur les destinations C2 connues. Les estimateurs n'étant pas persistés, leurs scores ont été reconstruits à partir du code source, des entrées alignées et du sel que tu as fourni. Les explications SHAP portent séparément sur les deux sorties HGB; la règle C2 connue reste expliquée comme un motif logique distinct.

| Composant web | Rang | Feature | Mean |SHAP| |
|---|---:|---|---:|
| Paires | 1 | `dst_rep` | 0,663857 |
| Paires | 2 | `span_h` | 0,251076 |
| Paires | 5 | `iat_cv` | 0,135904 |
| Paires | 7 | `beacon_score` | 0,092129 |
| DoH | 1 | `seq_log_size_max` | 0,398747 |
| DoH | 2 | `ev_rate` | 0,303080 |
| DoH | 5 | `seq_log_dt_mean` | 0,092004 |
| DoH | 13 | `seq_log_dt_max` | 0,009105 |
| DoH | 16 | `seq_log_dt_std` | 0,003315 |

Le modèle de paires utilise effectivement la variabilité des intervalles (`iat_cv`, rang 5), la durée couverte (`span_h`, rang 2) et le score de balisage (`beacon_score`, rang 7). Dans le détecteur DoH, le délai moyen entre paquets est 5e; sa dispersion (`seq_log_dt_std`, proxy de variabilité/jitter) est 16e et son effet global est plus faible. Exp11 retire `iat_median` du modèle de paires.

L'explication globale utilise toutes les 44 paires C2 de test et un échantillon de 200 paires bénignes sur 6 776 paires de test. Pour DoH, elle utilise les 39 sessions C2 et 200 bénignes échantillonnées parmi 1 038 sessions. Ces échantillons équilibrés sont utilisés pour expliquer et comparer les features, pas pour ajuster le modèle ou les seuils.

La règle des destinations C2 connues est distincte de SHAP : sur le lot de test reconstruit, elle marque 4 paires C2 et 0 paire bénigne. Ce constat décrit la règle dans cet échantillon; ce n'est pas une attribution SHAP ni une preuve de généralisation.

## Fichiers produits

- `shap_report.json` : modèle, échantillons, rangs, moyennes SHAP et éléments manquants.
- `shap_feature_importance.csv` : importance globale complète.
- `shap_heldout_values.csv` : contributions par ligne expliquée, sans identifiants de session.
- `shap_global_bar.svg` : importance globale.
- `shap_beeswarm.svg` : direction et dispersion des contributions.
- `shap_dns_entropy.svg` : dépendance de l'entropie DNS.
- `shap_inter_arrival.svg` : dépendance IAT.
- `shap_periodicity_jitter.svg` : dépendance du score de périodicité.
- `shap_web_report.json` : explications des deux sous-modèles web et comptage de la règle C2 connue.
- `shap_web_pair_global_bar.svg`, `shap_web_pair_beeswarm.svg`, `shap_web_pair_inter_arrival.svg`, `shap_web_pair_beacon.svg`.
- `shap_web_doh_global_bar.svg`, `shap_web_doh_beeswarm.svg`.
- CSV d'importances et contributions web par session expliquée, sans identifiants de session.

## Reproduction

Depuis la racine du dépôt, avec l'environnement contenant SHAP/scikit-learn/PyArrow :

```powershell
$env:PYTHONPATH = "C:\Users\pc\Documents\c2-detection\.venv\p7-test-deps"
python .worktrees/farah-shap/experiments/shap_analysis.py `
  --p2 new/P2_output `
  --p4 new/P4_output/features_dns.parquet `
  --p5 C:\Users\pc\Downloads\c2-experiments\c2-experiments\p5_features_tls_seq\output `
  --unified new/P2_output/sessions_unified.parquet `
  --salt C:\Users\pc\Downloads\secret_salt.txt `
  --binetflow C:\Users\pc\Downloads\projet-c2-zip\projet-c2-P2\data\extracted\ctu13\binetflow `
  --output .worktrees/farah-shap/experiments/shap_results
```

Versions observées : SHAP 0.48.0. L'avertissement joblib sur la détection des cœurs physiques Windows n'empêche pas l'exécution. Aucun paquet n'a été installé.
