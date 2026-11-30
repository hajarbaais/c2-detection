# Vérification et amélioration des expériences P6.7 (Salma)

Base : branche `feature/hajar-experiments` (exp1 à exp4), relancée sur le même jeu de sessions
(184 979 sessions P2 v3). Toutes les sorties sont dans `experiments/results/`.

## 1. Reproduction
Les résultats du rapport sont reproduits à l'identique (`results/01` à `04`) :
web 76,6 % (périmètre déclaré), 48,6 % (toutes familles), DoH 43,6 %, DNS 7/7.
`sessions_unified.parquet` (P3) se régénère avec `p3_data_understanding/scripts/quality.py`
lancé depuis le dossier P2 (colonne `ctu13_broad_label`).

## 2. Problèmes trouvés (`results/05_audit.log`, `08`, `09`)
| Problème | Mesure |
|---|---|
| **Le 76,6 % web dépend de la graine** | MLP d'origine : 57 à 77 % selon la graine ; sur 30 tirages de calibration, 76,0 % en moyenne avec une FPR réelle de **0,106 %** (au-dessus de la cible) |
| **Avec un seuil qui respecte vraiment 0,1 %**, le MLP s'effondre | 49,8 % en moyenne, **0 %** dans certains tirages |
| **DNS : FPR au-dessus de la cible** | MLP : 0,139 % sur le split d'origine, 0,112 % en validation croisée |
| **DNS : 7 C2 de test seulement** | IC 65-100 % ; la correction des labels retire 2 260 des 2 302 sessions DNS C2 |
| **DoH : FPR non mesurable à 0,1 %** | 500 sessions DoH bénignes évaluées (règle des trois : il en faut ≥ 3 000) |
| **Labels CTU-13 (web)** | dans les `.binetflow` : ~160 flux C&C sur ~15 500 flux « botnet » ; neris : 0 flux C&C. Le drapeau P3 ne corrige que le DNS |

Vérifié et **non problématique** : la réputation de destination n'est pas un raccourci de capture
(54,5 % des paires bénignes de test ont aussi une réputation nulle ; 2 alertes sur 1 825 bénins
vers des serveurs jamais vus) ; 93 % des sessions C2 de test sont couvertes par les paires ≥ 3 connexions.

## 3. Améliorations
- **Gradient boosting** (`HistGradientBoostingClassifier`) au lieu du MLP, mêmes features, même protocole.
- **Ensemble de 5 modèles** (graines différentes) et **seuil calibré à 0,05 %** pour que la FPR réelle reste ≤ 0,1 %.
- **Évaluation honnête** : 30 tirages de calibration (web) ; validation croisée groupée par fichier sur les
  42 sessions d'exfiltration DNS (6 plis).
- **DoH** : features de rapport (octets par événement, montant/descendant, débit) + résumé des paquets P5.

## 4. Résultats (même protocole pour l'ancien et le nouveau modèle)
| Périmètre | Avant (MLP) | Après | Fichier |
|---|---|---|---|
| **Web, périmètre déclaré** | 76,0 %, FPR 0,106 % ❌ | **80,4 %** (min 76,6 %), FPR **0,062 %** ✅ — `gbm_x5`, calib 0,05 % | `09`, ligne `gbm_x5 calib 0.05` |
| **Web, toutes familles** | 48,6 %, FPR 0,102 % | **62,2 %** (min 58,1 %), FPR **0,065 %** | `09` |
| **DNS, 42 attaques (6 plis)** | 95,2 %, FPR 0,112 % ❌ | **97,6 %** (41/42), FPR **0,018 %** ✅ | `06` |
| **DNS, split d'origine (7)** | 7/7, FPR 0,139 % ❌ | **7/7**, FPR **0,026 %** ✅ | `06` |
| DoH (tunnels), périmètre choisi **avec les labels** | 43,6 % | 100 % (39/39) ; 1/500 en évaluation — ⚠️ non réaliste, voir ci-dessous | `07` |
| DoH, périmètre réaliste (SNI + résolveurs vus en DNS) | — | 65 %, FPR 0,36 % ❌ ; 159 tunnels sur 300 hors périmètre | `10` |
| **DoH, périmètre réaliste + liste publique de résolveurs DoH** | 43,6 % | **100 %** (39/39, les 30 tirages), FPR **0,25 %** (~1/499) ⚠️ ; famille jamais vue (dnscat2) : **73 %** | `11` |

⚠️ **Correction DoH** : exp4 et exp5 choisissent les sessions DoH avec la colonne `family`, ce qui est
impossible en conditions réelles. `exp7_doh_realiste.py` définit le périmètre uniquement avec ce qui est
visible sur le réseau : HTTPS vers un SNI DoH connu, vers une IP de résolveur vue en DNS, ou vers une IP
d'une **liste publique de résolveurs DoH** (Google, Cloudflare, AdGuard, Quad9, OpenDNS, NextDNS), hachée
avec le sel de P2 (option `--salt`, le sel n'est jamais affiché ni écrit). Avec la liste, le périmètre
retrouve les 300 tunnels et les 1 036 sessions DoH bénignes sans utiliser les labels. La FPR (0,25 %)
reste au-dessus de 0,1 % et n'est mesurée que sur 499 sessions bénignes : il faut plus de DoH bénin.

Par famille (web, périmètre déclaré) : trickbot 90 %, dridex 100 %, dnscat2 100 %, iodine 100 %,
dns2tcp 53 %, virut 0 %.

## 5. Piste rejetée : features TLS par paire
Elles semblent améliorer (jusqu'à 93 %), mais **seules elles donnent une AUC de 0,997** et font passer neris
(labels de convention, 0 flux C&C) de 24 % à 74 % : le modèle reconnaît la capture, pas le C2.
`p5_has_ja3`, `p5_tls_version` et `p5_cert_self_signed` sont exclues dès le départ (raccourcis connus, README).

## 6. Limites
- Petits jeux de test (47 paires C2 web, 42 sessions DNS C2) : chaque chiffre varie de ±5 à 10 points.
- Un seul jeu de données (copie partielle) : à relancer sur les données complètes de l'équipe.
- Le gradient boosting demande **scikit-learn** (bloqué sur certaines machines de l'équipe).
- neris / rbot / virut restent bas à cause des labels CTU-13 ; la vraie correction : relabelliser en P2
  avec les flux « CC » des fichiers `.binetflow` (à décider en équipe).

## 7. Relancer
```powershell
$P2="<dossier P2>\output" ; $UNI="<dossier P2>\p3_output\sessions_unified.parquet"
python -I experiments/diag_audit.py     --p2 $P2 --unified $UNI
python -I experiments/exp5_improved.py  --p2 $P2 --unified $UNI --parts dns      # ~5 min
python -I experiments/exp5_improved.py  --p2 $P2 --unified $UNI --parts web,doh
python -I experiments/exp5_improved.py  --p2 $P2 --unified $UNI --parts stab
python -I experiments/exp6_web_stable.py --p2 $P2 --unified $UNI                 # ~3 min
python -I experiments/exp7_doh_realiste.py --p2 $P2 --unified $UNI --salt "<dossier P2>\secret_salt.txt"
```
Prérequis : `pip install torch pandas pyarrow numpy scikit-learn`.
