# Résultats du modèle final (gradient boosting) — split TEST

Mesures par **session**, sur le **split test** (jamais vu à l'entraînement). Modèle : ensemble de 5 GBM (web par paire + DNS), blocage de domaine retiré.

## Synthèse par canal

| Canal | Sessions C2 (familles ciblées) | Recall | IC 95% | Bénins | FP | FPR |
|---|---|---|---|---|---|---|
| WEB | 2113 | **100.0%** (2113/2113) | [99.8–100.0] | 77591 | 344 | **0.443%** |
| DNS | 7 | **100.0%** (7/7) | [64.6–100.0] | 30312 | 18 | **0.059%** |

*Familles ciblées = vrai C2 actif : WEB = trickbot, dridex, cobaltstrike, dns2tcp, dnscat2, iodine ; DNS = exfiltration (dns_exfil_*).*

## Recall par famille (test)


**WEB**

| Famille | Sessions C2 | Détectées | Recall |
|---|---|---|---|
| trickbot | 1469 | 1469 | 100.0% |
| dridex | 600 | 600 | 100.0% |
| neris | 184 | 43 | 23.4% |
| iodine | 20 | 20 | 100.0% |
| dns2tcp | 19 | 19 | 100.0% |
| virut | 37 | 17 | 45.9% |
| cobaltstrike | 5 | 5 | 100.0% |
| rbot | 12 | 3 | 25.0% |

**DNS**

| Famille | Sessions C2 | Détectées | Recall |
|---|---|---|---|
| neris | 1251 | 13 | 1.0% |
| dns_exfil_heavy_exe | 6 | 6 | 100.0% |
| virut | 541 | 5 | 0.9% |
| dns_exfil_light_video | 1 | 1 | 100.0% |
| rbot | 12 | 0 | 0.0% |