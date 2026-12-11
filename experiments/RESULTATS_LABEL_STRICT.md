# Résultats — LABEL STRICT (vrai C2 seulement)

C2 strict = vrai C2 actif (trickbot, dridex, cobaltstrike, tunnels dns2tcp/dnscat2/iodine, exfiltration DNS). Les botnets CTU-13 banals (neris, virut, rbot...) sont **exclus** : labellisés C2 par convention, sans signal distinctif ; une alerte dessus n'est pas un vrai faux positif. Mesure par session.

### Split TEST

| Canal | C2 strict | Recall | IC 95% | Bénins | FP | FPR |
|---|---|---|---|---|---|---|
| WEB | 2113 | **100.0%** (2113/2113) | [99.8-100.0] | 77591 | 344 | **0.443%** |
| DNS | 7 | **100.0%** (7/7) | [64.6-100.0] | 30312 | 18 | **0.059%** |

### Tous les splits (dénominateur complet, plus robuste)

| Canal | C2 strict | Recall | IC 95% | Bénins | FP | FPR |
|---|---|---|---|---|---|---|
| WEB | 4017 | **99.9%** (4011/4017) | [99.7-99.9] | 88695 | 362 | **0.408%** |
| DNS | 42 | **100.0%** (42/42) | [91.6-100.0] | 87319 | 143 | **0.164%** |

### Volume de C2 strict détecté par famille (tous splits)

| Famille | Canal | Sessions | Détectées | Recall |
|---|---|---|---|---|
| trickbot | WEB | 2626 | 2622 | 99.8% |
| dridex | WEB | 1086 | 1086 | 100.0% |
| dnscat2 | WEB | 100 | 99 | 99.0% |
| dns2tcp | WEB | 100 | 100 | 100.0% |
| iodine | WEB | 100 | 99 | 99.0% |
| dns_exfil_heavy_video | DNS | 7 | 7 | 100.0% |
| dns_exfil_heavy_image | DNS | 6 | 6 | 100.0% |
| dns_exfil_heavy_audio | DNS | 6 | 6 | 100.0% |
| dns_exfil_heavy_exe | DNS | 6 | 6 | 100.0% |
| cobaltstrike | WEB | 5 | 5 | 100.0% |
| dns_exfil_heavy_text | DNS | 5 | 5 | 100.0% |
| dns_exfil_heavy_compressed | DNS | 5 | 5 | 100.0% |
| dns_exfil_light_compressed | DNS | 2 | 2 | 100.0% |
| dns_exfil_light_audio | DNS | 1 | 1 | 100.0% |
| dns_exfil_light_video | DNS | 1 | 1 | 100.0% |
| dns_exfil_light_text | DNS | 1 | 1 | 100.0% |
| dns_exfil_light_image | DNS | 1 | 1 | 100.0% |
| dns_exfil_light_exe | DNS | 1 | 1 | 100.0% |