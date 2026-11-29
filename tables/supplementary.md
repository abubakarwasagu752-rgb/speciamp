# Supplementary material



Speciation-aware modelling of pH- and ionic-strength-dependent interactions between antimicrobial peptides and food-relevant organic acids



Supplementary figures S1 to S3 are supplied as separate files. Supplementary tables follow.



**Table S1.** Parameters recovered from the same synthetic data under each speciation treatment, with 95% intervals from the t distribution on 670 residual degrees of freedom (672 observations). Goodness-of-fit is indistinguishable between the two (R-squared 0.968 against 0.966), so no diagnostic available to a reader of the fit would reveal the difference in the parameters.

| Parameter | True value | Corrected (95% CI) | Naive (95% CI) | Naive CI excludes truth |
|---|---|---|---|---|
| gamma_syn | 15.00 | 15.05 [14.66, 15.43] | 12.57 [12.25, 12.90] | yes |
| gamma_ant | 0.5000 | 0.499 [0.485, 0.514] | 0.519 [0.504, 0.534] | yes |


**Table S2.** Overestimate of undissociated acid at representative food conditions. All entries lie inside the inhibitory window, within which a relative error is bounded; values outside it are excluded because the ratio grows without limit as the undissociated fraction approaches zero.

| matrix | acid | pH | ionic_strength_M | pka1_thermo | pka1_conditional | undissoc_corrected_mM | undissoc_naive_mM | overestimate_pct | inhibitory_range |
|---|---|---|---|---|---|---|---|---|---|
| cooked poultry, marinated | acetic | 6.40 | 0.250 | 4.76 | 4.47 | 0.781 | 1.11 | 42.1 | True |
| fermented sausage | lactic | 5.00 | 0.350 | 3.86 | 3.58 | 2.45 | 3.38 | 38.0 | True |
| fresh / soft cheese | lactic | 5.20 | 0.150 | 3.86 | 3.60 | 1.63 | 2.19 | 34.2 | True |
| fruit juice | citric | 3.50 | 0.0300 | 3.13 | 2.93 | 11.7 | 14.3 | 22.7 | True |
| brined / fermented vegetables | lactic | 3.80 | 0.500 | 3.86 | 3.58 | 22.4 | 26.7 | 19.1 | True |
| bakery filling | sorbic | 4.50 | 0.100 | 4.76 | 4.51 | 28.7 | 32.3 | 12.5 | True |
| carbonated soft drink | citric | 3.00 | 0.0200 | 3.13 | 2.96 | 25.9 | 28.4 | 9.73 | True |
| acidified dressing / mayonnaise | acetic | 3.80 | 0.120 | 4.76 | 4.52 | 43.6 | 45.0 | 3.27 | True |
| processed cheese | citric | 5.70 | 0.300 | 3.13 | 2.86 | 0.00230 | 0.0117 | 420 | False |
| cured / RTE meat | lactic | 6.20 | 0.300 | 3.86 | 3.58 | 0.163 | 0.228 | 39.9 | False |


**Table S3.** Experimental conditions recorded alongside activity measurements in DBAASP. The last four rows are the same quantity counted four ways, and the gap between them is not noise: each step admits one further source of inferred pH, and only the last rests on a value a curator entered.

| Quantity | Count |
|---|---|
| Activity records | 185,713 |
| Unique peptides | 19,925 |
| Stating pH at all | 2,336 |
| pH from the curator-entered field | 1,565 |
| pH parsed from free text | 2,115 |
| pH inferred from the medium name | 144,802 |
| Stating ionic strength | 5,251 |
| Stating both a curator pH and ionic strength | 108 |
| Peptides at >1 pH, medium-inferred included | 2,985 |
| Peptides at >1 pH, note ranges included | 198 |
| Peptides at >1 pH, note-derived discrete included | 163 |
| Peptides at >1 pH, curator field only | 116 |

