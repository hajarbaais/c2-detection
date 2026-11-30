# Exp11 — Explications SHAP locales au niveau paire

## Résultat

L'unité du détecteur beaconing est la paire machine–serveur. Ce rapport calcule une explication locale pour chaque paire du lot de comparaison, puis rattache toutes ses sessions. Pour le détecteur DoH, il calcule une explication par session et sélectionne, pour chaque paire, la session qui fournit réellement le score maximum utilisé par Exp11.

- Paires du split comparaison expliquées : 6 776 (44 C2, 6 732 bénignes).
- Sessions DoH expliquées : 1 336 au total; 1 038 dans le split comparaison.
- Paires comparaison associées à une session du périmètre DoH : 12.
- Règle destinations C2 connues : 4 paires déclenchent ce motif (4 C2, 0 bénigne).
- Erreur maximale d'additivité SHAP : paire 1,67e-8; DoH 1,27e-8.

## Comment lire une explication

- `shap_pair_alert_explanations.csv` contient une ligne par paire. `pair_score_normalized` est le score de l'ensemble pair-level. Les colonnes `feature__*` donnent les valeurs utilisées par le modèle; `shap__*` donne leurs contributions signées; `pair_top*` résume les cinq plus fortes.
- `doh_max_session_id`, `doh_max_session_split` et `doh_pair_max_score_normalized` identifient la session DoH maximale et son origine. Les colonnes `doh_top*` donnent ses facteurs SHAP locaux. Le maximum est recherché parmi toutes les partitions, comme dans le code Exp11; le split source est donc affiché.
- `known_c2_destination_rule` est une raison déterministe distincte. Aucune contribution SHAP artificielle ne lui est attribuée.
- Exp11 rapporte 30 calibrations aléatoires et plusieurs cibles FPR, sans seuil de déploiement unique sauvegardé. Les sorties donnent donc des scores et des contributions; elles n'inventent pas un verdict binaire par paire.
- Les SVG `shap_pair_example_1..3.svg` illustrent les trois paires C2 de comparaison ayant les scores de modèle les plus élevés. Elles ne sont pas présentées comme des alertes fixes.

Le fichier `shap_pair_session_map.csv` relie les `session_id` à leur `pair_key`. Les IP ne sont pas exposées dans les livrables; `pair_key` est un identifiant dérivé des empreintes pseudonymisées P2.

## Reproduction

Depuis la racine du dépôt :

```powershell
$env:PYTHONPATH = "C:\Users\pc\Documents\c2-detection\.venv\p7-test-deps"
python .worktrees\farah-shap-alerts\experiments\shap_pair_alerts.py `
  --p2 new/P2_output `
  --p4 new/P4_output/features_dns.parquet `
  --p5 C:\Users\pc\Downloads\c2-experiments\c2-experiments\p5_features_tls_seq\output `
  --unified new/P2_output/sessions_unified.parquet `
  --salt C:\Users\pc\Downloads\secret_salt.txt `
  --binetflow C:\Users\pc\Downloads\projet-c2-zip\projet-c2-P2\data\extracted\ctu13\binetflow `
  --output .worktrees\farah-shap-alerts\experiments\shap_pair_local
```

Le calcul est hors ligne et n'est pas appelé par Streamlit. Aucun modèle, seuil, label ou split n'est modifié.
