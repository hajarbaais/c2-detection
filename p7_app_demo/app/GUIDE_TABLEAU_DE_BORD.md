# Guide du tableau de bord C2 Sentinel (P7)

**Pour qui ?** Tous les membres du groupe : pour lancer la démo, la comprendre et la présenter.
**Auteure :** Aicha (P7, sprint 3). **Code :** `p7_app_demo/app/` (branche `feature/aicha-p7-dashboard`).

> Les captures de ce guide sont faites en **mode démo** : les domaines (`*.c2-demo.test`), les scores et les
> explications sont **inventés**. Avec les vraies données, l'écran est identique, mais les chiffres sont réels.

---

## 1. À quoi sert le tableau de bord ?

C'est la **vitrine du projet** : il montre, sur une seule page, tout ce que fait la chaîne de détection.

```
PCAP → P2 sessions → P4/P5 features → P6 détecteurs → P7.3 alertes + MITRE → P7.2 explications SHAP → tableau de bord
```

Il répond à quatre questions :

| Question | Où regarder |
|---|---|
| Combien de sessions, combien d'alertes ? | les **chiffres clés** en haut |
| Quelles sessions sont suspectes ? | le **tableau des sessions** (alertes en rouge) |
| **Pourquoi** cette session est-elle une alerte ? | le **détail** et le **graphe SHAP** |
| Est-ce assez rapide (objectif **< 5 s par alerte**) ? | le **chronomètre** et l'onglet **Performance** |

Le tableau de bord **ne recode aucune détection** : il affiche ce que renvoie `C2Pipeline` (`p7_app_demo/pipeline.py`).

![Vue générale](docs/img/01_vue_generale.png)

---

## 2. Lancer le tableau de bord

### 2.1 Installer (une fois)

```bash
python -m venv .venv
.venv\Scripts\activate                       # Windows   (Linux/Mac : source .venv/bin/activate)
pip install streamlit pandas numpy pyarrow altair            # suffit pour le mode démo
pip install scikit-learn==1.9.1 joblib shap torch            # vrais modèles + SHAP
```

### 2.2 Placer les fichiers de l'équipe (hors Git, partagés par Drive)

| Fichier | Qui | Dossier |
|---|---|---|
| `sessions_pcap.parquet` (+ `events*.parquet`, `splits/`) | P2 | au choix, ex. `data/extracted/P2_output/` |
| `features_dns.parquet` | P4 (Hajar) | `p4_features_dns_time/output/` |
| `features_tls.parquet`, `features_seq.npz`, `seq_scaler.pkl` | P5 (zip de Wassima) | `p5_features_tls_seq/output/` |
| `iforest_dns.joblib`, `iforest_web.joblib`, `tls_reference.joblib`, `lstm_web_anomaly_packets.pt` | Wassima | `p6_models/models/` |
| `rules_thresholds.json` | à recréer : `python -I p6_models/scripts/p6_01_rule_baselines.py --p2 <dossier P2>` | `p6_models/models/` |
| `autoencoder.pt` | Oumaima | `p6_models/models/` |
| `tf_web_anomaly_packets.pt` (facultatif) | Imane | `p6_models/models/` |

Tous ces chemins sont dans le `.gitignore` : rien ne partira sur GitHub. Un fichier manquant **désactive seulement
le détecteur concerné** (message dans le terminal, pas d'erreur). Seul `sessions_pcap.parquet` est obligatoire.

### 2.3 Démarrer

**Depuis la racine du dépôt** (sinon le thème `.streamlit/config.toml` n'est pas chargé) :

```bash
streamlit run p7_app_demo/app/app.py
```

La page s'ouvre sur <http://localhost:8501>. Le premier lancement prend ~7 s (chargement des modèles et de SHAP,
**une seule fois** par serveur).

---

## 3. La barre latérale (à gauche)

![Barre latérale](docs/img/02_barre_laterale.png)

| Élément | Rôle |
|---|---|
| **Source des données** | trois modes, voir ci-dessous |
| **Dossier des sessions** / **Sessions** | mode « Sessions déjà calculées » : le dossier qui contient `sessions_pcap.parquet`, et le nombre de sessions tirées au hasard (**5 000 par défaut** ; 0 = toutes) |
| **Analyser** / **Générer** | lance l'analyse |
| **Lecture** | légende des couleurs : sévérité et sens des barres SHAP |
| **Chaîne de traitement** | rappel du pipeline P2 → P7 |
| **Télécharger les alertes (JSON)** | exporte toutes les alertes au format SIEM de P7.3 |

**Les trois sources de données :**

| Mode | Ce qu'il fait | Quand l'utiliser |
|---|---|---|
| **Démo (données simulées)** | données inventées, aucun fichier ni modèle nécessaire. Bandeau « Données simulées » | développement, **secours en soutenance** si un fichier manque |
| **Sessions déjà calculées** | rejoue la vraie chaîne sur les sorties P2/P4/P5 avec les vrais modèles | **la démo principale** |
| **Déposer un PCAP** | dépôt d'une capture (200 Mo max, signature vérifiée, nom généré, jamais exécutée, supprimée après) | ⏳ attend `extract` / `sessionize` de **P7.1** (Wassima / Hajar). En attendant, un message clair s'affiche |

---

## 4. L'en-tête

![En-tête](docs/img/03_entete.png)

- Le **point vert** et « Surveillance réseau · métadonnées uniquement, aucun déchiffrement » rappellent le principe
  du projet : on ne lit jamais le contenu chiffré.
- Les **étapes numérotées** (01 Sessions → … → 05 Explications SHAP) montrent la chaîne de traitement.
- La **pastille** du bas indique la source analysée (ex. « Sessions calculées (P2_output) » ou « Données simulées »).

---

## 5. Les chiffres clés

![Chiffres clés](docs/img/04_chiffres_cles.png)

| Carte | Signification |
|---|---|
| **Sessions analysées** | nombre de sessions (DNS et web) passées dans les détecteurs |
| **Alertes C2** | sessions signalées par **au moins un** détecteur ; la jauge montre leur part |
| **Sévérité haute** | alertes confirmées par **3 détecteurs ou plus** ; en dessous, le nombre de moyennes et faibles |
| **Temps de détection** | lecture + features + scores + verdict + alertes JSON. Vert si **< 5 s**. La jauge se remplit vers 5 s |

**Règle de sévérité** (identique à P7.3, `alerts.py`) : 1 détecteur = 🟡 faible, 2 = 🟠 moyenne, 3 ou plus = 🔴 haute.

---

## 6. Onglet « Investigation » : le tableau des sessions

![Tableau des sessions](docs/img/05_tableau_sessions.png)

**Filtres** au-dessus du tableau : *Alertes seulement*, *Type* (dns, http, https), *Rechercher* (destination ou
identifiant de session).

| Colonne | Signification |
|---|---|
| **Alerte** | coché = au moins un détecteur a alerté. Les lignes en **rouge** sont les alertes, placées **en tête** |
| **Sévérité** | faible / moyenne / haute (voir § 5) |
| **Type** | `dns`, `http` ou `https` |
| **Destination** | domaine DNS ou nom du serveur TLS (`—` s'il est inconnu, par exemple TLS sans SNI) |
| **Détecteurs** | qui a alerté : `rules` (règles P6.1), `iforest` (Isolation Forest P6.2), `ae` (autoencodeur P5.6), `lstm` (P6.3), `transformer` (P6.5) |
| **Score IF / AE / LSTM / Transformer** | score de chaque modèle : **plus il est élevé, plus la session est anormale**. Chaque modèle a son propre seuil (fixé sur la validation à 0,1 % de FPR) ; les scores ne se comparent pas d'un modèle à l'autre. `—` = le modèle ne s'applique pas à cette session (ex. le LSTM web ne note pas les sessions DNS) |
| **Session** | identifiant de la session (P2) |

👉 **Cliquer sur une ligne** (case à gauche) ouvre son détail juste en dessous.

---

## 7. Le détail d'une session et l'explication SHAP

![Détail et SHAP](docs/img/06_detail_shap.png)

**À gauche :**
- le **verdict** : cadre rouge « Alerte C2 » avec la sévérité et les détecteurs, ou cadre vert « Session normale » ;
- la **fiche** : session, type, destination, détecteurs, scores, **IP source hachée** (SHA-256 + sel : aucune vraie IP
  n'est affichée, loi 09-08 / RGPD), début de la session (UTC).

**À droite : « Pourquoi ? Explication SHAP »** (P7.2, Farah)
- une **phrase** résume la raison principale, par exemple « Part de requêtes DNS TXT (valeur 0.545) pousse la décision
  vers une alerte C2 » ;
- le **graphe** montre jusqu'à **3 mesures** (5 en démo) qui ont le plus pesé :
  - **barre rouge** : cette valeur pousse vers **C2** ;
  - **barre bleue** : elle pousse vers **normal** ;
  - **longueur** de la barre : la force de l'influence. Survoler une barre affiche la valeur exacte.
- Le modèle expliqué est le premier qui a alerté dans l'ordre **LSTM → Transformer → autoencodeur → Isolation
  Forest**. Une alerte venue **seulement des règles** n'a pas de graphe (un message l'indique).

**Le chronomètre de l'alerte** (sous le graphe) :
« ⏱️ Détection 0,99 s + explication 0,10 s = 1,09 s ✅ objectif < 5 s par alerte ».

> Le SHAP est calculé **au clic**, seulement pour l'alerte ouverte, puis gardé en mémoire. Le calculer pour toutes
> les alertes d'un coup prendrait trop de temps : 9 s pour 5 000 sessions, plus de 9 min pour les 184 979.

### MITRE ATT&CK et alerte JSON

![MITRE et JSON](docs/img/07_mitre_json.png)

- **MITRE ATT&CK** : la technique associée (ex. `T1071.004` *Application Layer Protocol: DNS*, `T1071.001` pour le
  web). Le code est un lien vers la page MITRE.
- **Alerte JSON (format SIEM)** : l'alerte complète telle qu'elle serait envoyée à un SIEM (schéma
  `p7_app_demo/alert_schema.json`, Salma).

---

## 8. Onglet « Vue d'ensemble »

![Vue d'ensemble](docs/img/08_vue_ensemble.png)

| Graphe | Lecture |
|---|---|
| **Sessions par type** | pour chaque type, la part d'alertes (rouge) et de sessions normales (bleu) |
| **Alertes par sévérité** | répartition haute / moyenne / faible |
| **Destinations les plus alertées** | les 8 domaines avec le plus d'alertes (« (inconnue) » = sans nom de serveur) |
| **Quels détecteurs ont alerté ?** | nombre d'alertes par détecteur. Une alerte peut venir de plusieurs détecteurs à la fois |

---

## 9. Onglet « Performance »

![Performance](docs/img/09_performance.png)

| Élément | Signification |
|---|---|
| **Temps de détection** | le temps de l'analyse (hors préparation), comparé à 5 s |
| **Chargement des modèles** | fait **une seule fois** au démarrage du serveur (modèles + bibliothèque SHAP) |
| **Explication SHAP (au clic)** | temps moyen d'une explication, et **pire alerte + explication** comparé à 5 s |
| **Graphe des étapes** | une barre par étape. **En gris** : préparation faite une seule fois (non comptée dans la latence) |

**Mesures réelles** (30/11/2026, CPU, 5 000 sessions, tous les détecteurs : règles, Isolation Forest,
autoencodeur, LSTM) :

| Mesure | Temps |
|---|---|
| Chargement des modèles + SHAP (une fois) | 7,2 s |
| Détection | 0,99 s |
| SHAP d'une alerte : médiane / max | 0,10 s / 0,13 s |
| **Pire alerte : détection + explication** | **1,12 s ✅** (0 alerte sur 185 au-dessus de 5 s) |

---

## 10. Présenter la démo (soutenance)

1. Lancer le serveur **avant** la présentation (le premier chargement prend ~7 s).
2. Choisir **« Sessions déjà calculées »**, garder **5 000 sessions**, cliquer **Analyser**.
3. Montrer les **chiffres clés** et le **temps de détection** (vert, < 5 s).
4. **Cas suspect** : activer « Alertes seulement », cliquer une alerte de sévérité **moyenne ou haute**, lire la
   phrase SHAP, montrer la technique **MITRE** et le **chronomètre** de l'alerte.
5. **Cas normal** : désactiver le filtre, cliquer une ligne non rouge → cadre vert « Session normale ».
6. Finir sur l'onglet **Performance**.
7. **Plan B** : si un fichier manque, passer en **mode Démo** (aucune dépendance).

---

## 11. Limites connues et questions fréquentes

| Situation | Explication |
|---|---|
| « Déposer un PCAP » affiche un avertissement | normal : `extract` / `sessionize` (P7.1) ne sont pas encore branchés. Aucun changement du tableau de bord ne sera nécessaire quand ils le seront |
| Analyser **toutes** les sessions (0) dépasse 5 s | 184 979 sessions d'un coup prennent ~28 s (surtout le LSTM). C'est un rejeu de tout le jeu de données, pas le cas temps réel : garder **5 000** pour la démo |
| Un détecteur n'apparaît pas | son fichier manque dans `p6_models/models/` (voir le message dans le terminal) |
| Avertissement « features_dns.parquet (P4) absent » | placer le fichier de Hajar dans `p4_features_dns_time/output/`. Sans lui, l'analyse marche mais les règles DNS et les détecteurs qui en dépendent sont désactivés |
| Le thème est clair au lieu de sombre | lancer `streamlit run` **depuis la racine du dépôt** |
| « Début (UTC) » affiche une date en 1970 | l'horodatage de cette session dans `sessions_pcap.parquet` est proche de zéro (~3,4 % des sessions, ex. `ts_start = 747`) : c'est la donnée P2, pas un bug d'affichage |
| Pas de graphe SHAP sur une alerte | l'alerte vient seulement des règles, ou aucune session bénigne de référence n'existe pour ce groupe |

---

## 12. Fichiers du tableau de bord

| Fichier | Rôle |
|---|---|
| `p7_app_demo/app/app.py` | la page Streamlit (affichage uniquement) |
| `p7_app_demo/app/dashboard_lib.py` | fonctions testables : tableau, SHAP, chronomètre, contrôle du fichier déposé, données simulées |
| `p7_app_demo/pipeline.py` | `C2Pipeline` : détection (`explain=False`) et SHAP au clic (`explain()`), préparation au démarrage (`warm_up_shap()`) |
| `.streamlit/config.toml` | thème de l'application |
| `tests/test_p7_dashboard.py`, `tests/test_p7_shap.py` | tests (`python -m pytest tests/test_p7_dashboard.py tests/test_p7_shap.py`) |
| `p7_app_demo/app/README.md` | notes techniques et mesures détaillées |
