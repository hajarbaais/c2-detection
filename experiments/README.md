# Experiences (Hajar) - ameliorations P6/P6.7

Branche **non mergee dans main**. Experiences autour de la detection C2 :
correction des labels, fusion de features, detection au niveau paire + reputation, detecteur DoH,
regle des trois. Tout tourne en **PyTorch pur** (pas besoin de scikit-learn, bloque sur certaines machines).

Rapport complet : **`Rapport_Detection_C2.pdf`** (modeles de l'equipe, problemes, ameliorations, modele final).

## Prerequis

### 1. Donnees (gitignorees - a recuperer sur le Drive)
| Fichier | Livrable | Ou le mettre |
|---|---|---|
| `sessions_pcap.parquet`, `events.parquet`, `events_pkts.parquet`, `splits/` | **P2** | un dossier, ex. `~/Desktop/P2_output` |
| `sessions_unified.parquet` (colonne `ctu13_broad_label`) | **P3** | n'importe ou, chemin en argument |
| `features_dns.parquet` | **P4** | `p4_features_dns_time/output/` (ou regenerer avec les scripts P4) |

### 2. Generer les features de sequences (une fois)
```bash
python p5_features_tls_seq/scripts/p5_features.py --p2 <P2_output> --out p5_features_tls_seq/output --seq-len 64
```

### 3. Environnement
```bash
pip install torch pandas pyarrow numpy
```

## Lancer les experiences

```bash
P2=<P2_output> ; UNI=<chemin>/sessions_unified.parquet

# 1) Fusion de features + correction des labels (DNS ~100 %)
python -I experiments/exp1_label_fix_fusion.py --p2 $P2 --unified $UNI

# 2) Detection par paire + reputation (trickbot/dridex 100 %) ; --exclude = perimetre declare
python -I experiments/exp2_pair_beaconing.py --p2 $P2 --unified $UNI --exclude neris,rbot,cobaltstrike

# 3) Regle des trois (taille du jeu de test benin)
python -I experiments/exp3_regle_des_trois.py --p2 $P2

# 4) Detecteur de tunnel DoH par le volume
python -I experiments/exp4_doh_tunnel.py --p2 $P2 --unified $UNI
```
Windows PowerShell : remplacer `$P2` / `$UNI` par les chemins complets.

## Resultats finaux (seuil calibre sur grand ensemble benin)

| Perimetre | Recall | FPR |
|---|---|---|
| **DNS (en clair)** | **100 %** | 0,09 % |
| **Web - beaconing (trickbot, dridex)** | **100 %** | 0,06 % |
| **Web global (perimetre declare), 0,1 % FPR** | **76,6 %** | 0,06 % |
| Web global (perimetre declare), 0,5 % FPR | 89,4 % | 0,39 % |

Perimetre web declare : trickbot, dridex, iodine, dns2tcp, dnscat2, virut.
Exclus (justifie) : neris (labels de convention), rbot (botnet IRC), cobaltstrike (5 sessions, non evaluable).

## Idees clefs
- **Labels** : CTU-13 marque "C2" tout le trafic d'une machine infectee. Le drapeau `ctu13_broad_label`
  (P3) permet de retirer ce bruit -> DNS a 100 %.
- **Niveau paire** : le C2 chiffre se detecte sur la paire (machine <-> serveur) qui balise longtemps,
  pas sur une session isolee.
- **Reputation de destination** : un serveur vu avec beaucoup de sources benignes = de confiance ;
  nul = suspect. Apprise sur le train uniquement. C'est le declic qui amene trickbot a 100 % a 0,1 % FPR.
- **Regle des trois** : il faut >= 3 000 benins (~30 000 confortable) pour calibrer un seuil a 0,1 %.
- **Tunnels DoH** : chiffres, ils chevauchent le DoH benin a gros volume -> durs a 0,1 % FPR.
