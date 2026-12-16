# GLACIER: fine-tuning and simulation manual

This is the team's working manual for GLACIER, written in chronological order (main part 11-07, dated addenda up to 12-02). Words such as "current" or "best" refer to the date of the section they are in. The model used by the final submissions is the production fine-tune `ft_C_prod` (sha256 4f347c4e…); its full training lineage, data and commands are in [REPRODUCE_GLACIER.md](REPRODUCE_GLACIER.md), which is the reproduction reference.

Sections that still define how data and models were made: "Training workflow", "Simulation notes", "Annotation rules", "Label filtering layer 1 / layer 2", "Training pool pool5", "Three decisions before training and e6", "Simulation plan v2" and "Precursor + 1.00783 Da false peak". The data generation contract, which applies to all training data, is now in [DATA_CONTRACT.md](DATA_CONTRACT.md). The other sections record experiments, many of them negative, and are kept as the record behind those choices.

Path convention: `B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles`.

## Model

- Single-stage `JointModel`: Graphormer 5 layers, fragment decoder 4 layers, intensity encoder 3 layers, intensity decoder 4 layers, hidden 256, 15.1M parameters.
- Input: SMILES, adduct, CE, instrument. Output: a set of m/z values and intensities, about 100 peaks. Intensity is √(I/max).
- The base model comes from MassSpecGym and has seen nitrogen-free molecules.
- Base model training (from the checkpoint's `source` and `hyper_parameters`, checked 2026-11-09): the MassSpecGym `best.ckpt` published by ms-pred, **epoch 23 (best validation point of the 24th epoch), global_step 74,352**, about 3,100 steps/epoch; LR 4e-4, warmup 2,000 steps, then decay by 0.9, weight decay 0, cosine loss, frag_weight 0.1. The checkpoint does not record the batch size; assuming batch 64 gives about 198k spectra per epoch, consistent with the MassSpecGym training fold (full MassSpecGym is about 230k spectra and 32k molecules, positive ions only [M+H]+ / [M+Na]+, Orbitrap and QTOF, no timsTOF; these figures are from memory and were not checked locally).
- Compare our fine-tune: base4 is 1.4M spectra, 1 epoch, batch 32, LR 1.4e-5 (about 30x lower), only a small adjustment of the base model. The new data is already about 7x the base model's training set; "retrain with high LR and many epochs" has not been tried yet (base2's test set barely improved after about 35k steps; verify with a small experiment first).
- Code is in `public_backup/.../casmi26-glacier` (`gl_runner.py`); the public config lists only [M+H]+, but the model has slots for all 10 test adducts. Aliases: `[M+CH2O2-H]-` = `[M+CHO2]-`, `[M-2H2O+H]+` = `[M+H-2H2O]+`.

## Training workflow

### 1. MAGMA annotation

Rule-based, CPU only, does not use instrument information. Put only one spectrum per file, otherwise spectra with the same CE overwrite each other. Use a 10 ppm tolerance.

| Tolerance | Strong-peak annotation rate (true structure) | Strong-peak annotation rate (mismatched structure) |
|---:|---:|---:|
| 5 ppm | 55.6% | 21.2% |
| **10 ppm** | **83.6%** | **36.8%** |
| 20 ppm | 91.2% | 45.0% |

Mismatched structures still reach 36.8%, so the annotations contain many coincidental matches.

```
bash $B/magma_smoke/ft_full/data.sh     # glacier_ft_data.py, 12 processes, about 4 hours
```

Outputs `train.jsonl` (778,385 spectra), `train_npex.jsonl` (group C npex, 425 spectra), `test.jsonl` (group A, 1,546 spectra).

### 2. Fine-tuning

```
python ms2smiles/glacier_ft.py <dir> --steps 51000 --lr 3e-5 --bs 16 --eval_every 5000 \
  --extra_rep 80 --seen_n 1000 --out ft_full.pt
```

- Use the arc26 Python (`/home/ri/Dev/arc26/.venv/bin/python`).
- 51,000 steps is about one epoch. Alone it runs at about 0.12 s/step, about 2 hours; slower when sharing the machine with other jobs.
- Each evaluation saves `*.latest`, so a crash loses at most 5,000 steps.
- `--extra_rep 80`: group C npex is repeated 80 times. Therefore **the group C npex column can no longer be used as a clean evaluation**; look at group A.

### 3. Diagnostics

```
python ms2smiles/glacier_diag.py <dir> <weights.pt or base>
```

Cosine ≈ √(recall × precision) × intensity shape, broken down by library, adduct, CE, and with/without nitrogen.

### 4. Plan, simulate, generate training rows

```
.venv/bin/python -W ignore ms2smiles/acq_plan.py check                                # validate on held-out real molecules
.venv/bin/python -W ignore ms2smiles/acq_plan.py plan structures.jsonl plan.jsonl
.venv/bin/python -W ignore ms2smiles/acq_plan.py noN plan.jsonl plan_noN.jsonl
# when running alongside SFT, about 75 spectra/s per process; the bottleneck is single-thread CPU (GPU only ~50% used), so 6–8 processes are fine; can be interrupted and resumed
python ms2smiles/sim_glacier_ft.py --worker 0 --n_workers 3 --src plan.jsonl --weights ft_full.pt --out_dir raw2
python ms2smiles/sim_glacier_ft.py --worker 0 --n_workers 2 --src plan_noN.jsonl --weights ft_full.pt --out_dir raw3
# generate training rows (process the input directories separately)
.venv/bin/python -W ignore ms2smiles/sim_glacier_ft.py --rows raw2 --skip_no_n --out a.jsonl --exclude exclude_keys.json
.venv/bin/python -W ignore ms2smiles/sim_glacier_ft.py --rows raw3 --out b.jsonl --exclude exclude_keys.json
python ms2smiles/formula_first_rows.py ff.jsonl a.jsonl b.jsonl
python ms2smiles/canon_mix.py build --src ff.jsonl --n <rows> --seed <seed> --out mix.jsonl
```

`formula_first_rows.py` makes rows without a formula write the formula first; `canon_mix.py` makes a 50:50 mix of canonical and random SMILES spellings.

## Division of weights

- `magma_smoke/glacier_base/glacier_base.pt`: general baseline (= ft_full.pt, read-only).
- `magma_smoke/ft_mh/ft_mh.pt`: **[M-H]- specialist** (trained from base on [M-H]- only, started 2026-11-07). Only its [M-H]- score matters; it is fine if other adducts get worse. Do not use it to simulate other adducts.

## Current weights' performance

`ft_full.pt`, eval v4 group A, Unknown slot, 0.01 Da matching, precursor peak excluded.

| Group | Before fine-tune | After fine-tune | | Group | Before fine-tune | After fine-tune |
|---|---:|---:|---|---|---:|---:|
| All | 0.480 | **0.693** | | [M+H]+ | 0.653 | **0.776** |
| tims | 0.496 | **0.745** | | [M-H]- | 0.184 | **0.595** |
| npex | 0.481 | **0.621** | | [M+CHO2]- | 0.038 | **0.421** |
| np | 0.224 | 0.258 | | [M+Cl]- | 0.032 | **0.694** |
| No nitrogen | 0.418 | **0.564** | | [M+NH4]+ | 0.302 | **0.512** |
| With nitrogen | 0.492 | **0.718** | | [M+Na]+ | 0.218 | **0.382** |

Paired gain on all: +0.213 [+0.201, +0.226]; flat after about 35,000 steps. Training spectra 0.759, only 0.014 above unseen-molecule tims.

Replicate-spectrum cosine (reproducibility ceiling, same CE): enveda [M+H]+ 0.921, [M-H]- 0.873, npex 0.856; 0.767 when CE is not restricted.

## Limitations

| Limitation | Evidence | Impact and approach |
|---|---|---|
| **Intensity is the main bottleneck** | [M+H]+ recall 0.872, precision 0.920, shape 0.863; recall is already above what MAGMA can annotate (about 0.79) | Predicting more peaks does not help. To scale, add intensity decoder layers; leave the fragment decoder and Graphormer alone |
| **Fine-tune data has no nitrogen-free molecules** | enveda-180 nitrogen-free 0%; npex 52.8%, COCONUT 52.0% | npex [M-H]-: nitrogen-free 0.488, with nitrogen 0.700. [M+H]+ differs little (0.733 vs 0.745) |
| **Na and NH4 peaks do not match** | [M+Na]+ recall 0.558, precision 0.497 | Possibly fragment rules for metal- or ammonium-containing fragments are not covered; adding layers will not help here |
| **Only seen 20/40/60 eV** | [M+H]+: 20 eV 0.842, 40 eV 0.797, 60 eV 0.761, 35 eV 0.736, 80 eV 0.603 | Quality at npex's 35, 50, 80 eV is unverified; these energies are confounded with library, so the differences cannot all be attributed to energy |
| **Biased towards timsTOF** | np only 0.258; in the 3,000-molecule fine-tune, np [M+H]+ dropped from 0.452 to 0.393 | Acceptable since the competition target is timsTOF; do not use it to simulate other instruments |
| **Water-loss adducts have almost no data** | [M-H2O+H]+ has only 7 test spectra (0.371); enveda-180 has essentially none | They do not appear in the simulation plan, but the test set allows them |
| **MAGMA used the true structure** | Mismatched structures can still annotate 36.8% of strong peaks | Measuring step 2 with MAGMA fragments (real fragments → SMILES 0.856) is only an upper bound |
| **Stepped energy** | Real spectra are recorded as 40 eV, same name as real 40 eV | GLACIER cannot tell them apart; merged into one spectrum in the plan |
| **Do not over-interpret the 0.014 gap** | With 3,000 molecules, training spectra reached 0.831 | The full set was trained for only one epoch with LR decayed to 0; **we cannot yet say capacity is maxed out** |

**Order for scaling parameters:** diagnose first → train one more epoch (LR about 1.5e-5) → add layers only if stuck (intensity decoder 4→6 layers, new layers initialised so they do not change the output). Do not widen: changing hidden basically invalidates the weights, and we do not have the MassSpecGym training data.

## Simulation notes

### Adducts and energies are decided by structure

Method: for each molecule, `acq_plan.py` finds molecules in enveda-180 with similar structural features (functional groups, nitrogen-free, mass, hydroxyls, O count, ring count, aromatic fraction), picks one at random from the 30 nearest, and **copies its full measured set of (adduct, CE)**. This also preserves the pairing of adducts with CE.

Validation on 10% held-out real molecules:

| Metric | Real | Plan |
|---|---:|---:|
| Spectra per molecule | 3.407 | 3.405 |
| [M+H]+ / [M-H]- | 0.699 / 0.237 | 0.704 / 0.233 |
| Formate / Na / Cl | 0.032 / 0.023 / 0.003 | 0.031 / 0.021 / 0.003 |
| CE 20 / 40 / 60 (deduplicated) | 0.218 / 0.410 / 0.371 | 0.220 / 0.409 / 0.370 |
| Carboxyl molecules with [M-H]- | 0.854 | 0.849 |
| Amine molecules with [M-H]- | 0.152 | 0.140 |
| Formate above 450 Da | 0.167 | 0.167 |

Real patterns (enveda-180):
- Carboxyls, phenols and sulfonamides readily give [M-H]-; basic amines almost always have [M+H]+ and rarely [M-H]-.
- Formate rises with mass: about 0 below 250 Da, about 17% above 450 Da.
- 20 eV falls with mass: 76% below 250 Da, 50% above 450 Da.
- Share of spectra over all test adducts: [M+H]+ 71.6%, [M-H]- 22.5%, formate 3.0%, Na 1.9%, NH4 0.6%, Cl 0.3%, K 0.1%.
- [2M+…] is common in the training set (about 29% of all enveda spectra) but is not a test adduct, so it is excluded.

### Nitrogen-free molecules

enveda-180 has no nitrogen-free molecules, so the method above can only apply patterns of nitrogen-containing molecules. `acq_plan.py noN` uses the patterns of 132 nitrogen-free npex molecules instead (acquisition conditions only, no structure answers, so not a leak). Their distribution is clearly different: [M+H]+ only 38.7%, formate 10.2%, NH4 12.4%, 4.88 spectra per molecule.

There are only 132 reference molecules and the median match distance is 0.69 (enveda-180: 0.05), so the structural matching is coarse.

### Intensities and peaks

- The output is already √(I/max); **do not take the square root again**.
- At the 0.1% floor (0.032), predictions average 28.5 peaks vs about 39 real peaks; no extra truncation needed. Cosine is also highest at this floor.
- When generating rows, follow the real pipeline: floor → top 64 → sort by m/z → keep 3 decimals.

### This batch of data

`$B/sim_simC_ft/`: for the 400 group C seeds, PubChem molecules with T ≥ 0.4, at most 2,000 per seed, 543,202 molecules in total.
- `raw2`: all molecules, enveda-180 patterns.
- `raw3`: 77,386 nitrogen-free molecules, npex patterns.
- `raw`: early version with a biased strategy; do not use.

## Past mistakes

| Mistake | Consequence | Current practice |
|---|---|---|
| Old simulations used 6 CEs uniformly, including 35/50/80 eV which do not exist on timsTOF, positive ions only, Na at 19% | Large difference from real spectra | Follow the patterns of real molecules |
| Used the `adduct_multi.json` strategy directly for simulation | Cl 5.7% (real 0.3%), 2.06 spectra per molecule (real 3.43) | `acq_plan.py`, validated first |
| Looked only at overall proportions, not structure | Proportions can be right while the molecule-to-adduct mapping is wrong | Check stratified by functional group and mass |
| Truncated peaks at simulation time | Changing the floor later requires a rerun | Keep everything, filter when generating rows |
| Assumed GLACIER had never seen nitrogen-free molecules | Wrong judgement | The base model has; only the fine-tune has not |
| Claimed "capacity maxed out" because the training vs unseen-molecule gap was small | Premature judgement | Can only be judged after another epoch |
| Treated the MAGMA annotation rate as a hard ceiling | Overstated the gap | Predicting about 99 peaks gives coincidental matches; it is only a rough reference |
| Estimated epochs assuming batch 8 | Step estimate off by 2x | Batch is 16, one epoch is about 51k steps; read the parameters before starting |
| `glacier_ft_data.py` selected molecules by [M+H]+ first | 12,445 molecules without [M+H]+ (acids etc.) never entered the fine-tune, missing 40,317 spectra: [M-H]- 29,513, NH4 2,811, Na 3,822, formate 3,335 | `glacier_ft_data2.py` adds the missing annotations; train with `ft_full2/train.jsonl` |
| Did not re-enable gradients after eval | Training error | Script fixed |

## 2026-11-08 addendum: MAGMA and adducts (verified, do not repeat)

- Real intensity explained by annotated fragments (training set): [M+H]+ 0.705, [M-H]- 0.675, formate 0.583, Cl 0.466, NH4 0.384, Na 0.20, K 0.21 (computed as protonated/deprotonated; computed as adduct-carrying, formate 0.165, Cl 0.096, NH4 0.188).
- **Switching the ionisation slot does not help**: predicting formate, Cl, NH4 with the [M-H]-/[M+H]+ slots keeps cosine within ±0.02, and Na/K get much worse. run_magma.py matches each peak both as "adduct-carrying" and as "charge transfer + H shift"; GLACIER already places fragments this way.
- **Deeper fragment enumeration does not help** (Na, 10 ppm, weighted difference true structure minus mismatched structure): (6,3) default 0.206, (8,4) 0.148, (10,5) 0.132, time 0.24 → 0.91 → 2.34 s/spectrum. Keep the default.
- Small run_magma.py bug: the output has `"ppm_diff": min_ppms[0]` (affects metadata only).
- Other libraries in the training set (QTOF/Orbitrap) have far more non-protonated adducts than enveda-180 (Na ×8 spectra, formate ×2, Cl ×10, NH4 ×4, K ×9), but no timsTOF; the base3 experiment uses them, with the instrument slot filled from the record (glacier_ft.py reads the `instr` field). MAGMA does about 11 spectra/s on these (12 processes), much slower than enveda.

### Annotation tolerance for high-energy QTOF spectra (11-10)
- massbank fragment m/z errors are often > 10 ppm (the precursor is the theoretical value): with MAGMA at 10 ppm, high-energy [M+H]+ spectra explain only 0.41 of intensity; at 50 ppm + max_tree_depth 4, 0.71; with a 0.01 Da subformula bound, 0.96, decoy-peak control 0.02.
- riken high-energy spectra are both sparse (median 3 peaks) and inaccurate (precursor ±14 ppm); do not use.
- GLACIER training alignment tolerance ppm_tol = 20 (joint_model.py): rows annotated with a wide tolerance must have their real peak m/z corrected to the fragment's theoretical value, otherwise they do not align during training.
- Experiment script ms2smiles/magma_depth_test.py (depth × ppm, including the subformula bound).
- **Training labels may only use fragments of depth ≤ 3**: GLACIER's frag_card head has only max_tree_depth(3)+1 classes; depth-4 fragments in training cause CUDA index out of bounds (11-10, batch 6b). Depth 4 can only be used to compute ceilings; before training, filter by the per-molecule enumerated depth-3 fragments (ce80_v2/build.py). So what is actually usable from high-energy massbank is depth 3 + 50 ppm (explains 0.64, vs 0.41 at the original 10 ppm).
- **Depth-4 support (11-10)**: GLACIER's limit is at most 3 breaks per fragment (frag_card head with 4 classes + node_ranking LinSAT channels hard-coded to k=1..3), not the MAGMA enumeration. `glacier_ext.depth4(model)` extends the head to 5 classes (+257 parameters, hidden 256) and adds a k=4 channel, starting point identical to the original model (e5 after patching: A 0.7436 unchanged); `glacier_ft.py --depth4`; `glacier_ext.load` patches automatically when it sees 5-class weights. Training with depth 4 needs depth-4 labels (breaks ≤ 4); depth-3 labels only teach it never to predict 4.
- ~~80 eV lesson: "eV" means different fragmentation strength on different instruments~~ (overturned 11-10, see the "11-10 addendum" below: no systematic energy offset, the difference is at the low-mass end).

## 2026-11-10 addendum: 80 eV, depth 4, Rust annotation (verified, do not repeat)

### Current best weights
- **e5 = `magma_smoke/base4_lr5e5/ft_b4lr5e5.pt`**: group A 0.7436 (base4 0.7161), tims 0.790. Versus the weights in use: [M+H]+ +0.014, [M-H]- +0.042, formate +0.077, NH4 +0.045. The simulation config still uses base4; not switched.
- The gain comes from raising the learning rate (base4 was undertrained), not from architecture changes.

### Four experiments with high-energy QTOF spectra (massbank 80–150 eV, batch 6b) targeting npex 80 eV
All start from e5, 7,015 new spectra + 7,015 replay rows, LR 1e-5, 2 epochs. npex 80 eV [M+H]+ (n 40) / 80 eV all (n 69); e5 is 0.599 / 0.541.

| Version | 80 eV [M+H]+ | 80 eV all | Notes |
|---|---|---|---|
| v2: depth-3 labels, nominal energy | 0.561 | 0.513 | Significantly worse |
| d4: depth-4 labels, nominal energy | 0.596 | 0.531 | Depth 4 is 0.035 better than depth 3 |
| d4nan: depth 4, energy set to NaN | 0.603 | 0.532 | No difference from d4 |
| d4inf: depth 4, inferred energy | 0.604 | 0.540 | No difference from d4 |
| d4cut: depth 4, peaks with m/z < 60 removed | 0.609 | 0.543 | Best, but still not significant vs e5 |
| d4infcut: depth 4, inferred energy + peaks with m/z < 60 removed | 0.618 | 0.550 | **vs e5 +0.019 [+0.000, +0.039]**; 60 eV [M+H]+ +0.018 [+0.004, +0.033]; tims −0.002, npex 40 eV −0.004 |

- The first four versions' differences from e5 are all within error (n is only 40 / 69); only doing all three (depth 4 + inferred energy + removing low-mass peaks) just crosses the significance line on 60 / 80 eV [M+H]+, at the cost of 0.002–0.004 at other energies. Weights `ce80_d4infcut/ft_ce80d4infcut.pt`.
- **No systematic energy offset** (`ce80_inf/infer.py`, e5 picks the energy with the highest cosine on a 5–160 eV grid): the inferred medians for massbank nominal 80 / 100 / 130 eV are exactly 80 / 100 / 130; the npex 80 eV control also recovers 80. Individual spectra scatter widely (47% deviate from nominal by > 10 eV). "eV does not match across instruments" does not hold.
- **timsTOF spectra have almost no intensity below m/z 60, but it is not a hard cutoff** (corrected 12:10): share of intensity below m/z 60 is npex [M+H]+ 1.2%, [M-H]- 2.6%, formate 3.5%, tims ≤ 0.3% for every adduct; the npex 40 / 60 / 80 eV batch [M+H]+ is 0%, but in the 35 eV batch and negative ions 18–47% of spectra carry one or two peaks below 60. High-energy massbank spectra: 19% (80 eV) to 36% (150 eV).
- **Cutting predicted spectra at m/z < 60 across the board at inference does not work**: npex 35 eV all 0.601 → 0.581 (e5), [M+H]+ 35 eV also drops 0.010. But for models trained on high-energy massbank spectra, 60 / 80 eV [M+H]+ clearly improves (inferred-energy version 80 eV 0.604 → 0.621, 60 eV 0.701 → 0.705) → these models put intensity at the low-mass end; peaks with m/z < 60 should be removed from QTOF rows in the **training data**, not cut at inference. `glacier_ce_eval.py` has `GL_MZMIN=60` (positive ions only by default; `GL_MZMIN_POS=0` for all).
- Evaluation by collision energy: `glacier_ce_eval.py <baseline.pt> <candidate.pt> ...` (group A + npex group B, paired bootstrap).

### Collision energy set to NaN
- Supported by GLACIER: NaN is replaced by a fixed zero-vector embedding (`collision_embed_merged`).
- **Training must use `glacier_ft.py --ce_nan`**: otherwise the gradient of `collision_embedder_denominators` is NaN, every batch is skipped as a bad batch, and the step count does not advance (GPU busy but not training; 30 minutes idle on 11-10).

### Depth 4 (at most 4 breaks per fragment)
- `glacier_ext.depth4(model)`, train with `glacier_ft.py --depth4 --new_lr_mult 10`; `glacier_ext.load()` patches automatically when it sees a 5-class head, so evaluation and simulation scripts need no changes. +257 parameters; after patching the output is identical to the original model.
- MAGMA depth-4 labels contain fragments with > 4 breaks; remove them when building training rows (`card()` in `ce80_d4/build.py`).
- Depth-3 and depth-4 labels can be mixed in training (no errors, no harm to other energies); but depth-3-labelled spectra teach the model "do not produce 4-break fragments", diluting the depth-4 gain. If used, first relabel the data closest to the test set (enveda) at depth 4.
- Cosine ceiling (npex, `npex_ceiling.py`): depth 3 → 4 gives 20 eV 0.91 → 0.93, 35 eV 0.83 → 0.86, 60 eV 0.85 → 0.92, 80 eV 0.77 → 0.88. The model actually reaches 0.685, far below the depth-3 ceiling of 0.855: **the gap is mainly intensity allocation and fragment coverage (predictions cover only 43–50% of real peak intensity), not the annotation ceiling.**
- No evidence it helps at low energy (20–40 eV); possibly a small gain at 60 eV and above, not yet tested on timsTOF data.

### Rust MAGMA (`rust/magma_fast`, `ms2smiles/magma_rs.py`)
- Annotate with `glacier_ft_data4.py` (= data3 + `magma_rs.patch()`; `GL_DEPTH`, `GL_PPM` as before, `GL_RUST=0` falls back to Python).
- Check (`magma_rs_check.py`, runs the full `magma_augmentation`): 400 spectra at depth 4 and 1,000 at depth 3; fragment sets identical to the Python version and to the labels already on disk. Fragment **order** differs for about 8–10% of spectra, as it also does between two runs of the Python version itself; does not affect training.
- Speed: about 7.5–14x with 10 processes (14x was measured under other load). The ppm matching kernel is not wired in (would require changing upstream `run_magma.py`).
- **Per-molecule cache (`magma_cache.py`, annotate with `glacier_ft_data5.py`)**: multiple spectra of the same molecule are enumerated only once (enumeration + mass table take 64%); depth-4 enveda 3,000 spectra 52 s → 28 s, output identical line by line. Use data5 for all future annotation; `GL_CACHE=0` disables the cache, `GL_RUST=0` falls back to Python.
- Rebuild: `VIRTUAL_ENV=/home/ri/Dev/arc26/.venv ~/Dev/arc26/.venv/bin/maturin develop --release -m rust/magma_fast/Cargo.toml`.

### Improving intensity prediction: what was tried
| Approach | Result |
|---|---|
| Continue training with a higher learning rate (e5) | **Works**, group A +0.027 |
| More data (base3 → base4) | Works, +0.009 |
| More intensity encoder layers | Limited gain (half the bottleneck is fragment coverage) |
| Different loss (fourth root, entropy) | Worse (−0.028, −0.013) |
| Adding isotope peaks (all / strong peaks only) | Worse (0.683 → 0.663; 0.692 → 0.677) |
| Pruning hydrogen-addition variants | Worse (0.692 → 0.681) |
| base3 ↔ base4 weight interpolation/extrapolation | 0.001 to 0.009, too small |
| Collision energy offset calibration | Offset 0 is best; dropped |
| High-energy QTOF spectra (various energy labelling) | Tie |

Not tried: averaging predicted spectra of neighbouring energies; averaging predicted spectra of several checkpoints (expected small, given the weight interpolation result); loosening the candidate fragment count at inference; adding batch 5 (560k spectra) to training.

### H shift / existence oracle (11-10, e5, `hshift_oracle.py`, [run.log](../logs/glacier_hshift/run.log))
Each predicted fragment outputs 2 adduct channels × 13 H shifts = 26 rows (confirmed `output_size` = 13). Group A 1,546 spectra, baseline 0.7436; npex A+B 753 spectra, baseline 0.634.

| Change | Group A | npex |
|---|---|---|
| Keep only the strongest 1 / 2 / 3 rows per fragment | −0.044 / −0.014 / −0.004 | −0.049 / −0.014 / −0.005 |
| Keep only the strongest H shift per fragment per channel | −0.026 | −0.034 |
| Soft competition within a fragment (intensity ^1.5 / ^2 / ^3) | −0.011 / −0.019 / −0.028 | −0.010 / −0.018 / −0.028 |
| oracle: keep only rows that hit a real peak, per fragment | +0.014 | +0.023 |
| oracle: remove all rows that hit no real peak (existence) | +0.041 | +0.071 |
| oracle: same peak set, hit peaks replaced by real intensities | **+0.103** | **+0.122** |
| oracle: both (ceiling of the predicted fragment set) | +0.105 (0.849) | +0.174 (0.807) |

- **Do not add competition/sparsity constraints on H variants**: every hard or soft competition is worse; even picking the right variant perfectly for every fragment gives only +0.014. Only 53% of a fragment's intensity is in its strongest row; the spread is genuinely needed.
- **The gap is mainly intensity allocation**: keeping peak positions and only correcting intensities gives +0.10; removing false peaks +0.04 (np +0.18, npex +0.07).
- **Fragment coverage is not the bottleneck**: the ceiling of the predicted fragment set is 0.849, almost the same as the MAGMA depth-3 annotation ceiling of 0.861 (correction: the earlier claim "half the gap is fragment coverage" was wrong; the 43–50% coverage was computed on peaks after the 0.1% threshold).
- Implication: an existence head (removing false peaks) gives at most +0.04 to +0.07; the real bulk is intensity, which depends on training (data, duration, capacity).

### 35 eV experiment (11-10, `ce35/`)
e5 + batch 8 external QTOF 28–57 eV spectra, 12,111 spectra (massbank / msdial, explained intensity 0.90, peak positions corrected, m/z < 60 removed) + equal replay, depth 3. Versus e5:
- npex 35 eV **−0.011** (significant), 20 eV −0.006; 50 eV all +0.022, 60 eV all +0.014, 80 eV all +0.014 (all significant, mostly from adducts other than [M+H]+); group A +0.001, tims flat.
- External low/mid-energy QTOF spectra do not help npex 35 eV; the nominal energy is already the best single value (grid search), and a global shift does not help either. 35 eV can only be improved with timsTOF's own data.
- On FT / Orbitrap-type instruments "35" is NCE, not eV, and cannot be mixed with QTOF eV.
- The model's response to energy is not smooth: predictions at 50 eV look more like 40 eV, 55 eV more like 60 eV (a consequence of training only on 20 / 40 / 60).


### 35 eV: train on npex group B, validate on group A (11-10 13:52)

Starting from e5, the 122 group B 35 eV spectra (54 molecules) repeated 10 / 20 / 40 / 80 times, each with equal replay (LR 1e-5, bs 16). Groups A and B share no molecules.

| Repeats | Group A 35 eV (104 spectra) | Group A 60 eV | Group A 80 eV [M+H]+ | Group B 35 eV (trained on) |
|---|---|---|---|---|
| 10 | +0.009 [+0.003, +0.015] | +0.002 | −0.005 | +0.024 |
| 20 | +0.016 [+0.007, +0.026] | −0.004 | −0.017 | +0.047 |
| 40 | +0.015 [+0.004, +0.028] | −0.009 | −0.019 | +0.068 |
| 80 | +0.016 [+0.004, +0.029] | −0.010 | −0.015 | +0.084 |

- Real spectra from the same conditions generalise to unseen molecules: 54 molecules give about +0.016 at 35 eV, saturating at 20 repeats; beyond that it only memorises group B.
- External QTOF spectra (ce35) give −0.011 at 35 eV, the opposite direction: the 35 eV gap comes from this batch's own acquisition conditions, not from the collision energy scale.
- Training on 35 eV alone hurts 60 / 80 eV; when merging, include group B at all energies (b_all.jsonl already has 379 labelled spectra).

### Convention: base version and production version (team lead, 11-10)

- **Base version**: save one per stage. npex groups A and B do not go into base (group C is already in all existing weights, repeated 80 times; accepted as is, no retraining). A and B are used to evaluate base.
- **Production version**: before simulating, train npex separately starting from the current base (A + B, all energies, about 20 repeats, equal replay, a few minutes) and simulate with it. Redo after base is updated. The production version itself cannot be validated; the recipe is fixed in advance by cross-validation (B→A done).
- **All further GLACIER optimisation starts from base**, not from the production version; the production version is not evaluated on npex A/B.

### Annotation rules (set 11-10, read before annotating)

Applies to external spectra (non-timsTOF: massbank, msdial, other QTOF). enveda / npex's own spectra skip rules 1 and 3.

| # | Rule | Basis |
|---|---|---|
| 1 | In training rows, cut peaks below m/z 60 and then renormalise (training rows only; not at inference) | timsTOF intensity in this range ≤3.5%, high-energy QTOF 19–36%; 80 eV [M+H]+ +0.010; cutting at inference costs npex 35 eV −0.020 |
| 2 | Above 60 eV, annotate at depth 4 (`GL_DEPTH=4 GL_PPM=10`, model `--depth4`) | At depth 3, external high-energy spectra are harmful (0.599 → 0.561); at depth 4, a tie |
| 3 | Above 60 eV, use the inferred collision energy (grid search in `glacier_ce80_inf/infer.py`), not the nominal value; re-infer after every base change | Alone +0.008, combined with rule 1 +0.019; no overall offset, but 47% of individual spectra deviate by >10 eV |
| 4 | Orbitrap / FT NCE is not eV; exclude those rows | — |
| 5 | Do not add low-energy external spectra (28–57 eV) wholesale; keep only rows with non-[M+H]+ adducts, drop [M+H]+ rows below 40 eV (the split has not been validated separately) | Added wholesale: 35 eV −0.011, 20 eV −0.006; 50–80 eV non-[M+H]+ +0.014 to +0.022 |
| 6 | No collision energy inference or offset in the low-energy range | The nominal value is already the best single value for 35 / 60 eV |
| 7 | Always annotate with `glacier_ft_data5.py` (Rust core + per-molecule cache) | Results identical line by line, about 1.9x faster |
| 8 | 35 eV can only be improved with real spectra from the same conditions (see the "base version and production version" convention) | B→A +0.016 |
| 9 | Tolerance per library: massbank / msdial / drug_plus / riken use 50 ppm (`GL_PPM=50`); enveda / npex / pluskal / gnps / masaryk / mona / spectraverse use 10 ppm. For rows annotated at 50 ppm, correct real peak m/z to the fragment's theoretical value when building training rows (training alignment tolerance 20 ppm) | tol_check.py: with a looser tolerance the first four libraries gain +0.08 to +0.13 net explained intensity, the rest ≤ +0.05; spectraverse not tested, 10 for now |

### base4d4: enveda switched to depth-4 labels (11-10 16:40)

Starting from base3, exactly the same recipe as base4 (1.4M rows in the same order, 1 epoch, LR 1.4e-5, bs 32), only the 816,939 enveda rows replaced by depth-4 labels, model with the 5th class added.

- Result ties base4: A overall +0.0005 [−0.001, +0.002], tims 20 / 40 / 60 eV all within ±0.0004, npex 60 eV +0.006 (not significant), 80 eV +0.0003; training-row cosine 0.7140 vs 0.7142.
- The model outputs 3% more fragments (about 157 → 162 per molecule), but with almost zero intensity: the number of peaks ≥1% is unchanged; taking ≥0.1% / top 100 / all peaks gives the same cosine difference.
- 4-break fragments are 11% of the labels; depth-4 fragments are 6–7% (35–50 eV), 11% (60 eV), 16% (80 eV) of npex real intensity. The model did not learn them.
- Training-row and evaluation-set cosine are the same (0.714 vs 0.716): underfitting, not overfitting.
- To verify: whether the learning rate is too low (e3d4: from `ft_b4lr5.pt` with LR 5e-5, compared with e3).
- Evaluation script note: after loading depth-4 weights, 4-class weights cannot be loaded back; `glacier_ce_eval.py` now loads depth-3 weights first.

### riken handled per instrument (11-10)

riken peak position errors are random per peak, so per-spectrum calibration does not work ([riken_calib.py](riken_calib.py): subtracting a per-spectrum offset adds only 3–15 points). But instruments differ a lot in the share of peaks within 10 ppm: LC-ESI-ITFT 98%, LC-ESI-QFT 92%, Orbitrap 78% (enveda control 76%); ESI-QFT 56%, LC-ESI-QTOF 49%, QTOF 21%.
Rule: riken Orbitrap and LC-ESI-QFT are annotated at 10 ppm (no longer in the 50 ppm group); QTOF types are not used; ITFT is ion-trap fragmentation, not used.

### Annotation scripts must have guards (11-10 memory incident)

At depth 4, individual large molecules (macrocyclic peptides, polyglycosides) can alone consume 80 GB or take minutes. Use [glacier_ft_data6.py](glacier_ft_data6.py): 8 GB per process, 120 s per molecule limit, over-limit molecules skipped and recorded in skipped.txt. Do not use data5 anymore (the Pool hangs after a worker process is killed).

### Molecule size limit: precursor m/z ≤ 1200 (11-10, team lead's decision)

Both the annotation list and the training set build accept only spectra with precursor m/z ≤ 1200. enveda's maximum is 1154 (99.9% below 871); larger molecules are too far from the test distribution and at depth 4 they also bring annotation down. Batch 11 a10 was annotated before this rule, so it must be filtered additionally when building the training set.

### Quality, adduct and collision energy statistics of the official data (11-10, raw output [official_stats.log](../logs/riken_calib/official_stats.log))

**Precursor m/z by library (train.parquet, 2,539,608 spectra, 275,810 molecules)**

| Library | Spectra | Molecules | Min | Median | 99% | Max | >1000 | >1200 |
|---|---|---|---|---|---|---|---|---|
| enveda-180 | 1,153,785 | 182,941 | 235 | 347 | 809 | 999 | 0 | 0 |
| pluskal_ms2 | 527,581 | 46,821 | 115 | 343 | 887 | 1,808 | 3,045 | 1,128 |
| riken | 347,171 | 15,892 | 46 | 399 | 1,148 | 2,680 | 7,891 | 2,942 |
| gnps | 220,849 | 45,750 | 2 | 363 | 1,190 | 3,356 | 5,983 | 2,137 |
| massbank | 101,727 | 9,180 | 46 | 297 | 960 | 1,978 | 833 | 331 |
| mona | 92,416 | 11,681 | 46 | 334 | 1,217 | 2,430,333 (bad value) | 2,210 | 982 |
| spectraverse | 50,933 | 9,631 | 82 | 749 | 983 | 1,000 | 0 | 0 |
| msdial | 40,765 | 9,127 | 46 | 374 | 1,298 | 2,680 | 1,890 | 697 |
| drug_plus | 2,545 | 2,539 | 32 | 322 | 908 | 1,736 | 14 | 8 |
| npex | 1,184 | 250 | 132 | 388 | 1,097 | 1,154 | 26 | 0 |
| masaryk | 652 | 416 | 74 | 295 | 741 | 887 | 0 | 0 |
| All | 2,539,608 | 275,810 | 2 | 350 | 976 | — | 21,892 | 8,225 |

- The 600–800 range in enveda-180 is dimers. Monomer adducts span 235–544; [M+H]+ median 330, 99% below 419 (max 500).
- **Local test.parquet (a placeholder file, a subset of train; replaced by the real test set at submission)**: 1,213 spectra, 400 molecules, all timsTOF; m/z 245–460, median 329. Adducts: [M+H]+ 959, [M-H]- 193, formate adduct 31, [M+Na]+ 22, [M+NH4]+ 4, [M+K]+ 2, [M+Cl]- 2. Collision energy: positive mode 20 / 40 / 60 / stepped 20,40,60 = 160 / 281 / 289 / 257, negative mode 30 / 81 / 74 / 41. 1–9 spectra per molecule (mostly 2–4).

**npex (enveda-np-examples): 1,184 spectra, 250 molecules, all timsTOF, positive 795 / negative 389**

- m/z: 132–1,154, median 388, 90% below 677; wider distribution than enveda-180 monomers (counts per 100 band: 100: 62, 200: 262, 300: 315, 400: 262, 500: 105, 600: 68, 700: 27, 800: 38, 900: 19, 1000: 15, 1100: 11). Of [M+H]+, 20.6% are above 460 and 15.3% below 245, i.e. a substantial share falls outside the placeholder test set's mass window.
- Collision energy (eV): 20: 114, 35: 333, 40: 310, 50: 111, 60: 200, 80: 110 (plus 6 spectra at 15 / 30 / 47). 35, 50, 80 are energies not present in enveda-180.
- Adduct × collision energy:

| Adduct | Total | 20 | 35 | 40 | 50 | 60 | 80 |
|---|---|---|---|---|---|---|---|
| [M+H]+ | 569 | 58 | 137 | 160 | 50 | 104 | 59 |
| [M-H]- | 276 | 24 | 68 | 79 | 28 | 53 | 22 |
| [M+CH2O2-H]- | 105 | 13 | 16 | 28 | 17 | 18 | 13 |
| [M+NH4]+ | 98 | 15 | 20 | 25 | 10 | 17 | 10 |
| [M+Na]+ | 80 | 3 | 43 | 15 | 5 | 7 | 6 |
| [M-H2O+H]+ | 24 | 1 | 22 | 0 | 1 | 0 | 0 |
| [M+K]+ | 16 | 0 | 15 | 0 | 0 | 0 | 0 |
| [M-2H2O+H]+ | 8 | 0 | 8 | 0 | 0 | 0 | 0 |
| [M+Cl]- | 7 | | | | | | |

- 1–17 spectra per molecule (median 4); molecules with 1 / 2 / 3 / ≥4 adduct types: 90 / 95 / 41 / 24.
- enveda-180 for comparison: collision energies only 20 / 40 / 60 (220,130 / 632,364 / 299,465); adducts [M+H]+ 588,507, [M-H]- 184,747, formate adduct 24,556, [M+Na]+ 15,957, [M+NH4]+ 4,702, plus 331k dimers.

**The official data page's description of the real test set (posted by the team lead 11-10)**: about 1,500 spectra, about 400 molecules, 1–16 per molecule (median 3), all timsTOF; monoisotopic mass 157–1,159 Da (median 348). Cleaning: spectra whose precursor mass does not match the structure and adduct are discarded; spectra with a base peak below 1,000 raw counts are discarded; peaks above precursor + 2 Da are removed. 10 adducts.
Conclusion: the real test set's mass range (157–1,159) is almost the same as npex (m/z 132–1,154, at most 17 per molecule), not enveda-180 (monomers 235–544). The placeholder test.parquet (245–460, 1,213 spectra) does not represent the real distribution. Estimated from npex proportions, about one third of test spectra fall outside enveda-180's mass window; that range can only be covered by external libraries and npex. The m/z ≤ 1200 limit loses nothing from the test range.

**Two decisions that follow (11-10)**
1. When building the training set, prioritise keeping external-library spectra in the 500–1,200 range and below 235 (enveda-180 has no data in these ranges); do not filter them out for being "far from enveda".
2. Simulated spectra's molecular mass and collision energy distributions should match npex / the official test set description.

**Check: coverage of mix2 training rows (11-10, [sim_coverage.log](../logs/riken_calib/sim_coverage.log), sampled)**

| Training rows | Rows | Mass <235 | 235–500 | 500–800 | 800–1,160 | >1,160 | 35 eV | 50 eV | 80 eV |
|---|---|---|---|---|---|---|---|---|---|
| Simulated: npex range (PubChem) | 1,018,503 | 3.5% | 50% | 21% | 23% | 2.5% | 10.5% | 4.1% | 3.3% |
| Simulated: COCONUT | 391,993 | 8.8% | 59% | 19% | 12% | 1.2% | 17.7% | 5.9% | 5.3% |
| Real rows (v2g) | 263,470 | 4.9% | 89% | 4.8% | 1.4% | 0.3% | 0.3% | 0.3% | ~0 |
| npex real spectra (reference) | 1,184 | about 15% | about 64% | about 21% (all above 500) | | 0 | 28% | 9.4% | 9.3% |

- Mass: simulated spectra already cover 150–1,250, with the high end (above 500) at 31–44%, more than npex's about 21%; the low end (below 235) is short, 3.5–8.8% vs about 15%.
- Collision energy: 35 / 50 / 80 eV exist in the simulations, but at only one third to one half of npex's share. The reason is that [acq_plan.py](acq_plan.py) copies the (adduct, collision energy) combinations of enveda-180 molecules for nitrogen-containing structures (only 20 / 40 / 60), and uses npex combinations only for nitrogen-free structures.
- Real rows are almost empty above 500 and at 35 / 50 / 80 eV; these two areas rely entirely on simulated spectra.
- Next time the simulation is redone: sample nitrogen-containing structures by npex collision energy proportions too (35 eV about 28%, 50 / 80 eV about 9% each), and add small molecules below 235. The mass bands in the npex row are rough estimates using the [M+H]+ 245 / 460 boundaries.

### e3d4: same recipe, depth 3 → 4 comparison (11-10, finished 19:34)

Starting from `base4_lr5/ft_b4lr5.pt`, exactly the same rows, steps and learning rate as e3 (5e-5, 1 epoch), only the labels of the 1.354M rows replaced by depth 4 (`--depth4 --new_lr_mult 10`). [ce_eval.log](../logs/glacier_e3d4/ce_eval.log), difference vs e3:

| Subset | e3 | e3d4 | Difference [95% interval] |
|---|---|---|---|
| A all | 0.7355 | 0.7347 | −0.0008 [−0.003, +0.001] |
| A tims | 0.7807 | 0.7781 | −0.0026 [−0.005, −0.001] |
| npex 35 eV | 0.5967 | 0.5938 | −0.003 (not significant) |
| npex 50 eV | 0.6779 | 0.6698 | −0.008 [−0.018, +0.001] |
| npex 60 eV | 0.6123 | 0.6219 | +0.0097 [+0.001, +0.018] |
| npex 80 eV | 0.5355 | 0.5597 | +0.0242 [+0.010, +0.040] |
| npex 80 eV [M+H]+ | 0.6056 | 0.6282 | +0.0226 [+0.006, +0.039] |

Conclusion: depth 4 helps at high energy (60, 80 eV), consistent with "real intensity of depth-4 fragments rises with energy (60 eV 11%, 80 eV 16%)"; tims at 20–40 eV drops slightly by 0.003. base4d4 showed no difference because its learning rate was low (1.4e-5). Overall a tie, with the gain concentrated in npex's high-energy bins — and the test set has the same distribution as npex.

### Label filtering layer 1: by source (11-10, team lead's decision)

Basis: filter statistics table [by_source.csv](../logs/label_filter/by_source.csv) and decoy control [stat.log](../logs/label_filter/decoy/stat.log) (300 spectra per source, peak positions shifted +100 ppm / +300 ppm for the 50 ppm group and then re-annotated; scripts [label_filter_stats.py](label_filter_stats.py), [label_filter_decoy.py](label_filter_decoy.py)). Source = library × instrument class × adduct. The criteria are "real explainable intensity − decoy" and the decoy pass rate, no longer "within 0.15 of the enveda median" (inflated for the 50 ppm group because of its wide tolerance).

The rules apply only to external libraries (enveda-180 and npex are kept in full). Removed:
1. [M+K]+ and water-loss adducts ([M-H2O+H]+, [M-2H2O+H]+, [M-H2O-H]-): real − decoy only 0.10–0.30.
2. msdial ion-trap [M-H]- (decoy pass rate 34%), massbank ion-trap [M-H]- (15%), msdial "other" instrument [M+NH4]+ (18%).
3. riken [M+NH4]+ and [M+Na]+; msdial QTOF [M+Na]+.
4. spectraverse [M-H]- (all instruments) and QTOF [M+H]+.
All other sources are kept and filtered per spectrum in layer 2. Sodium adducts are generally low (even enveda's own difference is only 0.35), so they are not removed separately.

Effect: 1,802,622 rows → 1,710,098 rows (external libraries 985,683 → 893,159; removed riken 37,577, spectraverse 15,358, pluskal 12,447, gnps 12,356, mona 5,487, msdial 4,919, massbank 4,220). Per-row flags in logs/label_filter/layer1.parquet (kept locally, not published: per-spectrum records of the competition and library data).
Decoys overall: mean explainable intensity 0.13 for the 10 ppm group (real 0.62), 0.22 for the 50 ppm group (real 0.75).

### Label filtering layer 2: per spectrum (11-10, team lead's decision)

1. 10 ppm group: explainable intensity ≥ 0.6 and ≥ 3 explainable peaks (on the decoy sample, about 6% coincidental matches among passing spectra).
2. 50 ppm group (massbank, msdial, drug_plus, old-batch riken): ≥ 0.7 and ≥ 4 peaks (about 5% coincidental, on par with the 10 ppm group).
3. Remaining intensity ≥ 50% after cutting m/z < 60; precursor m/z ≤ 1200; evaluation molecules (eval v4 group A, npex group B, by InChIKey-14) removed.
4. **The cap is sampling, not deletion**: all rows passing 1–3 stay in the pool (about 1.44M rows). Each epoch samples at most 8 spectra per "structure × adduct" from the pool, taking collision energies in turn (cover different energies first; no collision energy counts as one bin), with a different random seed per epoch, so spectra over the cap get a chance to be used across epochs. "Take the 8 with the highest explainable intensity" is no longer used.
5. Peak positions of 50 ppm rows are corrected to the fragment's theoretical value when building the training set (training tolerance 20 ppm).

Explainable intensity algorithm: one() in [label_filter_stats.py](label_filter_stats.py) (peaks below the precursor with m/z ≥ 60, intensity = raw², fragment mass ± adduct charge carrier ± 0–3 H, tolerance = the group's ppm, minimum 2 mDa). Threshold grid in logs/label_filter/layer2_grid.log.
Scale: about 1.28M rows and 252k molecules per epoch (external libraries about 520k rows and 79k molecules; m/z > 500 about 66k rows, < 235 about 44k rows).

### Collision energy handling experiment (11-10, finished 20:11, [eval.log](../logs/glacier_ce_infer_exp/eval.log), [infer.log](../logs/glacier_ce_infer_exp/infer.log))

Each trained from e5 for 2 epochs (LR 1e-5); each group = 10k rows of new data + 10k replay rows; r0 = replay only. Difference vs e5:

| Group | A all | A tims | npex 35 eV | npex 50 eV | npex 60 eV |
|---|---|---|---|---|---|
| r0 replay only | −0.0008 | −0.0007 | −0.000 | −0.004 | −0.002 |
| q1 gnps without collision energy: fill NaN | −0.0019 | −0.0007 | −0.000 | −0.001 | −0.003 |
| q1: fill inferred value | −0.0038 | −0.0015 | −0.004 | −0.020 | −0.004 |
| q2 Orbitrap: use nominal value | −0.0009 | +0.0004 | −0.009 | −0.000 | −0.001 |
| q2: fill NaN | −0.0019 | −0.0004 | −0.002 | −0.002 | +0.001 |
| q2: fill inferred value | −0.0046 | −0.0005 | −0.010 | −0.034 | −0.011 |

- Inferred values are worst (in both groups, 50 eV drops 0.02–0.03): the model uses its own guess as the label and amplifies its own bias. **Do not use inferred values.**
- Filling NaN for rows without collision energy (current practice) is fine.
- Orbitrap nominal value: overall on par with replay only, but npex 35 eV −0.009 [−0.015, −0.005]. Inference shows the nominal value is about 8 eV below the timsTOF scale (median +7.5, [M-H]- +9.8); Orbitrap spectra at nominal 25–30 eV actually look like 35–40 eV, which is exactly why they hurt 35 eV. Not tested: nominal value plus a fixed offset.
- No group beats e5: adding 10k rows on top of converged weights shows no gain; this experiment can only compare the relative merit of the handling options.

**Group 7: Orbitrap nominal value + 8 eV (20:30, [eval_off.log](../logs/glacier_ce_infer_exp/eval_off.log))**: does not solve the problem. npex 35 eV −0.007 [−0.012, −0.002] (nominal −0.009, NaN −0.002, control 0.000), 35 eV [M+H]+ −0.013; A all −0.0017. So the 35 eV loss is not caused by a scale offset; Orbitrap rows carrying a specific collision energy interfere by themselves; only filling NaN is neutral for 35 eV. Note that the q2 rows were already in base4, so this is a weak test.

### Training pool pool5 (11-10 20:27, [glacier_pool.py](glacier_pool.py), [run.sh](../logs/glacier_pool5/run.sh) / [run.log](../logs/glacier_pool5/run.log); the pool files themselves are not published)

All depth-4 labels after the two filtering layers: **1,438,288 rows, 252,156 molecules** (pool.jsonl + pool.parquet). Per-epoch draw (`draw <dir> <epoch>`, ≤ 8 per structure × adduct, collision energies in turn) about 1,278,977 rows.
- Funnel: 1,802,622 → layer 1 1,710,098 → intensity / peak count 1,452,693 → ≥50% after m/z<60 cut 1,441,916 → m/z ≤1200 1,438,892 → evaluation molecules removed 1,438,288.
- By library: enveda-180 759,938, pluskal 410,100, gnps 133,851, massbank 46,518, mona 39,868, riken 20,009, spectraverse 14,452, msdial 11,318, drug_plus 1,503, masaryk 372, npex (group C) 359.
- Row processing: fragments with >4 breaks removed (2.56M in total); external rows cut at m/z<60 and renormalised; for 50 ppm rows, 1.08M explainable peaks moved to their theoretical values. ce keeps the library's nominal value (NaN if absent); the collision energy policy is decided at draw / training time.
- Compared with the base4 / e3d4 training set (1,404,477 rows): 1,212,619 rows overlap, 225,669 rows are new (48,310 new external-library molecules), 191,858 existing rows were filtered out. 88,844 rows with m/z > 500, 73,766 with < 235.
- External rows 677,991: Orbitrap 573,844, QTOF 78,982, ion trap 16,691, other 8,474; no collision energy 162,812; among [M+H]+, collision energy < 40 eV 273,374, no collision energy 112,646.

### Three decisions before training (11-10, team lead's decision) and e6

1. **Orbitrap rows get collision energy NaN** (train with `--ce_nan`). Basis: both the nominal value and nominal + 8 eV lower npex 35 eV by 0.007–0.009; NaN is neutral.
2. **Annotation rule 5 is not applied**: external-library [M+H]+ rows below 40 eV are kept (pluskal rows of this kind have always been in base4).
3. **Ion-trap rows and rows with unknown instrument are not used** (no matching instrument slot, about 1.7%).
Also: rule 3 (inferred collision energy for ≥60 eV) was not applied this time — after applying 1 and 3 only about 1,900 QTOF rows would be affected; nominal values kept.

**e6** (started 20:42, [run.sh](../logs/glacier_e6/run.sh), [make_data.py](../logs/glacier_e6/make_data.py)): from e5 (depth 3, A 0.7436), add the depth-4 head (head learning rate ×10), draw two epochs from pool5, 2,537,558 rows in total (enveda 1,516,392, external 1,021,166; Orbitrap NaN 921,576 rows; ion trap / unknown removed 19,680, npex 716), LR 5e-5, batch 32, npex C ×80 (425 rows, depth-3 labels, carried over), 79,298 steps, about 4 hours. After training it automatically evaluates by collision energy, paired vs e5, with e3d4 as reference. Relative to e5 it changes depth, data pool, filtering and collision energy policy at once; it is a candidate weight, not a single-variable comparison.

### Simulation plan v2 (11-10, [acq_plan2.py](acq_plan2.py), [run.sh](../logs/sim_plan_v2/run.sh), [plan_npex.log](../logs/sim_plan_v2/plan_npex.log), [plan_coconut.log](../logs/sim_plan_v2/plan_coconut.log); the plan files themselves are not published)

The old plan (acq_plan.py) applied enveda-180 acquisition patterns to nitrogen-containing structures, so 72% of structures only had 20/40/60 eV; whereas among npex molecules "35 eV only" is 38%, "35 eV + others" 22%, "gradient including 50/80 eV" 33%, "only 20/40/60" 6%, and nitrogen-containing molecules (47%) look the same. v2: every structure takes the (adduct, collision energy) combination of a similar npex molecule with the same nitrogen state (one at random from the 10 nearest neighbours), using only the acquisition conditions, not its structure.
- plan_npex.jsonl: 1,214,154 structures = 1,018,503 with T ≥ 0.5 (≤ 1200 Da) + 207,948 < 235 Da from the next tier down; plan_coconut.jsonl: 391,386. About 4.2–4.6 spectra per structure.
- Collision energy shares (npex / npex range / COCONUT): 35 eV 30% / 27% / 27%; 50 eV 10% / 10.5% / 11%; 80 eV 10% / 10% / 11.5%; 20 eV 10%; 40 eV 20–21%; 60 eV 18–20%.
- Mass: < 235 Da 15.6% / 20% / 8.8%; > 500 Da 18% / 38% / 32% (still heavy; can be downsampled when assembling training rows).
- The source pool of acquisition patterns is only 250 npex molecules (118 with nitrogen, 132 without); nitrogen-containing structures have large feature distances to their nearest neighbour (median 1.6), so this is "applying proportions" more than "matching by structure".

### Data generation contract

Moved to [DATA_CONTRACT.md](DATA_CONTRACT.md) (2026-12-16). It applies to all training data, not only GLACIER.

**To merge into the next training pool (11-11):** `magma_smoke/pool5/envrest_ok.jsonl`, 1,988 rows from the enveda supplementary annotation that pass the training pool criteria (`envrest_merge.py`; [M+H]+ 1,474, [M-H]- 397, formate 66, Na 40, Cl 6, NH4 4, K 1). pool5 itself does not contain these rows; merge them when building pool6 (or add envrest to `label_filter_stats.SETS`).

## 2026-11-15 addendum: training GLACIER on CE-fill 80 eV fitted spectra (verified, do not repeat)

- Data: for every (structure, adduct) in enveda-180, CE-fill v4u predicts 80 eV from real single-energy spectra (238,952 spectra), annotated at depth 4 / 10 ppm, 216,291 rows entered the pool under pool5 rules (`ce80_glacier.py`, `magma_smoke/ce80_cefill/`).
- Training: from C base (mce4/ft_C.pt), fitted spectra + equal replay of C base's original rows, LR 1e-5, bs 16, 1 pass (27,036 steps, `magma_smoke/ce80_spec/`).
- Result (mce4/eval.jsonl, paired per spectrum): **npex 80 eV single-energy 0.5601 → 0.5226 (−0.0375 [−0.057, −0.019])**; other energies and tims flat; merged spectra containing 80 eV flat.
- Conclusion: on the "real spectrum as input" route CE-fill beats GLACIER at 80 eV (ce_route_eval 0.817 vs 0.675), but training GLACIER with its outputs as labels makes real npex 80 eV worse. Not used for simulation. Cause not investigated (candidates: fitted spectra differ from real ones in peak position / peak shape style; enveda structures differ in distribution from npex natural products; the two evaluations use different cosine definitions).
- Check (`ce80_check.py`, the 59 pairable rows of the same 69, same GLACIER evaluation definition): CE-fill (input = other real single-energy spectra of the same group, no 80 eV input) 0.779 vs C base 0.593, +0.186 [+0.135, +0.241]. So the fitted spectra themselves are closer to real 80 eV; GLACIER gets worse training on them because GLACIER cannot learn this information from structure (CE-fill's advantage comes from real spectra of the same molecule), not because of label quality.

### Precursor + 1.00783 Da false peak (12-02, pointed out by Yamada (teammate))
- **Symptom**: 17–21 % of simulated `[M−H]−` spectra carry a "precursor + 1.00783 Da" peak (= intact molecule + 1 H, i.e. [M]·− in negative mode), vs only 2.4 % of real spectra (`[M+H]+` simulated 5.6–7.7 % vs real 0.7 %); counted in a narrow ±0.002 Da window, ¹³C isotope peaks (+1.00336) counted separately. Simulated rows have instrument line timsTOF, so the model cannot tell them apart.
- **Cause (verified on the first 500k spectra of pool5)**: training alignment tolerance 20 ppm (joint_model.py) + 13 H shifts per fragment (including intact molecule +1 H) → for m/z ≳ 224 the ¹³C isotope peak of real spectra falls within the tolerance of "intact molecule + 1 H". 33.0 % of negative / 43.3 % of positive spectra have such a peak, of which 83 % / 96 % are actually closer to ¹³C, median offset 1.0034 / 1.0029. GLACIER learned the isotope peak as "intact molecule + H" and at simulation time outputs it at the theoretical mass +1.00783.
- **When retraining GLACIER**: remove the precursor's isotope peaks (+1.00336, +2.0067) before alignment, or forbid positive H shifts of the intact molecule. **Current simulated spectra**: post-process to delete peaks at precursor + 1.00783 ± 0.002 Da (¹³C kept); effect in hpeak_ab (ms2smiles/hpeak_ab_data.py, logs/e2e_clean/hpeak_ab.sh).
