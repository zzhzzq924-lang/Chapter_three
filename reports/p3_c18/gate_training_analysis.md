# P3-C18 Gate Training Analysis

The raw P3-C17 sample file contains 1665 unique decision rows from 150 events. 160 rows were excluded because at least one counterfactual branch was infeasible or truncated. The remaining 1505 rows were split by event identity using five-fold StratifiedGroupKFold. Benefit, harm and gain models were trained independently and refit as a five-member ExtraTrees ensemble with 5/5 consensus.

The selected OOF rule accepted 62 OOF rows, all 62 beneficial and zero harmful. This OOF result did not translate into extra development-set interventions: the frozen P3-C18 Gate rejected every development proposal and exactly reproduced IG.

