# CASMI 2026 — e2e standalone r18r-r5m4p = d24m3polint-r18r (LB 0.536) with only two weight files swapped (12-11)

**Pipeline / parameters / code**: byte-identical to r18r below (rule 18, seed 0, all weight coefficients unchanged); only swapped:
- **Main model (MODEL12 slot, dreams24)**: r4prod (sha 6b5dee93) → **r5lprod** (wuliaokaola/casmi26-e2e-dreams08b-r5lprod, sha 5d189d43; continued training from clean r5l ckpt-71057 for 1 epoch on r5l production data, val 0.3003). The two datasets are byte-identical except for model.safetensors (config / code / tokenizer / formula_prior).
- **mix4 → production version** (wuliaokaola/casmi26-e2e-mix4prod overwrites mix4's model.safetensors + config.json, sha a2dc0cb9; from mix4 ckpt-78556, 1 epoch / 1,998,717 rows, including A/B real spectra).

**Scoring formula (moved here from the retired header of the old fusion d24m3pi-opt6)**

**e2e internal candidate ranking** (from d24m3polint; unchanged in r18r, r18r-r5m4p and the final own2 / ownnmr9 e2e part. In those versions the `dreams24` slot holds r5lprod and the mix4 slot holds mix4prod)

    key = 12.5·share′ + 2·[in database] + 0.25·pop + 1.5·z(lp dreams24) + 0.75·z(lp mix4) + 0.75·z(lp mix5) + 1.5·z(lp cont2)
          + 1.5·z(GLACIER cos) + 1.0·z(FPNet f·z) (only for molecules whose e2e rank-1 share ≤ 0.3)

- share′: the share of in-database candidates raised to the power 0.5 and then rescaled to the original total; lp: joint log P (formula + SMILES | prompt without formula), HF prefix sharing; z: standardised within the molecule, missing values take the minimum

**Expected LB**: cannot be evaluated locally (both production versions have seen A/B). References: r5l as 5th model + GLACIER bpi^0.5 = 0.534 (≈ level with 0.536); clean r5l on group A vs r4 only slightly better → **0.530–0.545 (centre ~0.537)**; < 0.530 means swapping the main model or the mix4 production version is harmful (cannot tell which). The smoke version is submitted directly (rule 3).

---
