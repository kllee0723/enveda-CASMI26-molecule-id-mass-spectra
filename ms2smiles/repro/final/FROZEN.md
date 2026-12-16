# Final submission freeze (R1) + dependency master table (R2) — 2026-12-15

## 0. Private scores and the reproduction target

Data sources: `kaggle competitions submissions -v` (pulled 12-15, see `submissions_private_20261215.csv`) and `kaggle competitions leaderboard -s`.

- The final ranking is computed only from the **two selected submissions**:
  - ownnmr9: 0.486, fusion
  - own2: 0.483, e2e alone
- Team Ignis in Specu shows **0.486, 2nd place** on the private leaderboard (provisional). 1st place 0.509, 3rd place 0.473.
- The highest private score among all submissions is r18r-r5m4p, **0.489**, e2e alone, ref 59673506. But it was **not selected** and does not count for the ranking. Also, it mounts the third-party `takumuhata/casmi26-extlib`: the notes of the later gfc version state that it switched to gnps-full in order to remove NIST rows. So it is itself unsuitable as a reproduction target.
- **Conclusion: reproducing only the e2e-alone own2 (0.483) already beats 3rd place (0.473).** If the hosts require reproducing the "scoring submission" itself, ownnmr9 (0.486) is needed. The hosts' email or the rules decide (R0).

| Submission | ref | kernel | Public | Private | Selected |
|---|---|---|---|---|---|
| fusion midx2-ownnmr9 | 59855072 | wuliaokaola/casmi26-fusion-midx2-ownnmr9 **v2** | 0.551 | 0.486 | ✅ |
| e2e r18r-r5m4pgfc-own2 | 59873644 | wuliaokaola/casmi26-e2e-r18r-r5m4pgfc-own2 **v3** | 0.551 | 0.483 | ✅ |
| e2e r18r-r5m4p | 59673506 | (v1) | 0.544 | 0.489 | ✗ |
| e2e r18r-r5m4pgfc | 59686244 | wuliaokaola/casmi26-e2e-r18r-r5m4pgfc | 0.545 | 0.488 | ✗ |

## 1. Frozen files

Location: `own2_e2e/` and `ownnmr9_fusion/`.

- Contents are the `.ipynb` plus `kernel-metadata.json`, copied from the build directories on the HDD:
  - `kaggle_tt/nb_e2e_r18r_r5m4pgfc_own2`
  - `kaggle_tt/midx2/ownNMR9`
- On 12-15 the latest versions of both kernels were pulled with `kaggle kernels pull` and compared:
  - The code cells are **identical cell by cell** (3/3 cells, 21/21 cells).
  - dataset_sources and kernel_sources also match.
  - Moreover, neither kernel has a version newer than the submitted one, so these are the versions at submission time.
- Hashes in `SHA256SUMS`.

**Freeze rules (from now on):**
- No new versions are pushed to these two kernels, to the datasets in the table below, or to the kernel source `wuliaokaola/casmi26-vllm-wheels`.
- Reason: kernel sources and datasets are mounted at their **latest version** by default; any push changes the reproduction target.

## 2. Runtime checks (sha256 assertions inside the notebooks)

| First 16 hash characters | Model | Dataset | Used in |
|---|---|---|---|
| 5d189d43bb6c16e7 | dreams08b r5lprod (main sampling model) | e2e-dreams08b-r5lprod | own2 (in ownnmr9 inside the compressed driver) |
| a2dc0cb9323c00c5 | mix4prod | e2e-mix4prod | own2 |
| 22fc38747411aa32 | mix5 | e2e-mix5 | own2 |
| fe62305de304d598 | cont2prod (retrained by us, 4th model of both submissions) | e2e-cont2prod-08b | both |
| f825a0db29982450 | FPNet production_real | fpnet-prodreal | both |
| 6271d5a95094bbe7 | old cont2 (**sha assertion only, not used for prediction**, see §5) | e2e-cont2-08b | ownnmr9 |
| c08d2101154d… | secondary model | (smoke log "secondary model sha256 pinned OK") | ownnmr9 |

## 3. Dependency master table

- All datasets are owned by `wuliaokaola/`.
- **12-15 decision: switch all private datasets to public. ✅ 18 datasets switched to public via the API (accessible without login, version numbers / update dates unchanged); the kernel source vllm-wheels was switched to public by the team lead on the web page (12-15, verified HTTP 200 without login). All 19 are now public.** A verbatim re-run by the hosts needs access to every mounted dataset, including those mounted but not read: ownnmr9 makes a sha assertion on e2e-cont2-08b. To be switched were all 18 whose "Public" column below says "private", plus the kernel source vllm-wheels:
  - Models: e2e-dreams08b-r5lprod / mix4prod / mix4 / mix5 / cont2prod-08b / cont2-08b / dreams12v10, fpnet-prodreal, fpnet-rank, fp-libsearch
  - GLACIER: tt-glc, tt-assets
  - Resources: pubchem-formula-count, vllm-compile-cache, rdkit-2026-3-3-wheel, midx2-extlib-gnps-full, eng2-fast, eng2-rs
  - Training data is not uploaded (competition data terms): real spectrum rows and simulated spectra are both regenerated from scripts and seeds.
- The version numbers in the table below are the current versions as checked on 12-15. Every dataset's last update predates both submissions (the latest is v4g, 12-13 00:27), so these are the versions actually mounted at submission time.
- Column meanings:
  - "Public": visibility on Kaggle.
  - "Docs": which document holds the build or training description; "**missing**" means it belongs to R3, still to be written.

| Dataset | ver | Size | Public | own2 | nmr9 | Purpose | Docs |
|---|---|---|---|---|---|---|---|
| e2e-dreams08b-r5lprod | 1 | 2.2 GB | public | ✓ | ✓ | e2e main sampling model | REPRODUCE_DREAMS |
| e2e-mix4prod | 1 | 1.9 GB | public | ✓ | ✓ | e2e second model | REPRODUCE_E2E_MIX (mix4prod row) |
| e2e-mix4 | 1 | 1.9 GB | public | ✓ | ✓ | provides tokenizer / config / code / formula_prior.json; weights are overridden by mix4prod, the mix4 weights themselves are not used (l.168-183) | REPRODUCE_E2E_MIX §1 |
| e2e-mix5 | 1 | 1.9 GB | public | ✓ | ✓ | e2e model | REPRODUCE_E2E_MIX |
| e2e-cont2prod-08b | 1 | 1.9 GB | public | ✓ | ✓ | 4th model, teammate's recipe retrained by us (fe62305d) | REPRODUCE_CONT2PROD (added 12-15) |
| e2e-cont2-08b | 1 | 1.9 GB | public | | ✓ | sha assertion only, not used for prediction (§5) | REPRODUCE_DREAMS |
| e2e-dreams12v10 | 1 | 1.3 GB | public | | ✓ | 12-layer model | REPRODUCE_DREAMS |
| fp-libsearch | 3 | 1.2 GB | public | ✓ | ✓ | mounted, not read (F2 off, §5) | REPRODUCE_FPNET §1.2 |
| fpnet-prodreal | 2 | 292 MB | public | ✓ | ✓ | FPNet production_real | REPRODUCE_FPNET |
| fpnet-rank | 2 | 477 MB | public | ✓ | ✓ | FPNet rank | REPRODUCE_FPNET |
| tt-assets | 9 | 212 MB | public | ✓ | ✓ | GLACIER and other resources | REPRODUCE_GLACIER |
| tt-glc | 2 | 59 MB | public | ✓ | ✓ | GLACIER cosine | REPRODUCE_GLACIER |
| pubchem-formula-count | 1 | 16 MB | public | ✓ | ✓ | formula prior | REPRODUCE_ASSETS §1 (added 12-15) |
| pubchem-popularity-prior | 1 | 43.9 GB | public | ✓ | ✓ | popularity prior (rebuilt version) | REPRODUCE_ASSETS §2 + midx2_deps |
| vllm-compile-cache | 2 | 286 MB | public | ✓ | ✓ | vLLM compile cache (affects speed only) | REPRODUCE_ASSETS §6 |
| rdkit-2026-3-3-wheel | 1 | 147 MB | public | ✓ | ✓ | copy of the rdkit wheel used by the metric | midx2_deps |
| midx2-extlib-gnps-full | 2 | 33 MB | public | ✓ | ✓ | external library (NIST removed) | midx2_deps |
| midx2-massbankharmonized | 1 | 37 MB | public | ✓ | ✓ | MassBank library | midx2_deps |
| midx2-v4g | 5 | 4.4 GB | public | ✓ | ✓ | midx2 self-built main resource | midx2_deps / build_v4g_own.py |
| midx2-glacier | 1 | 56 MB | public | ✓ | ✓ | GLACIER inference package (public ms-pred code) | REPRODUCE_ASSETS §3 |
| midx2-spectrum-model-v1 | 1 | 11 MB | public | | ✓ | midx spectrum model | midx2_deps |
| midx2-fold-safe-fpnet | 3 | 184 MB | public | | ✓ | midx FPNet | midx2_deps |
| midx2-np-knowledge-table | 3 | 24 MB | public | | ✓ | NP knowledge table | midx2_deps |
| midx2-scorer-v2 | 1 | 11 MB | public | | ✓ | scorer | midx2_deps |
| midx2-ranktrain | 1 | 10 MB | public | | ✓ | rank training | midx2.md |
| midx2-iceberg | 1 | 64 MB | public | | ✓ | ICEBERG inference package (public ms-pred code + wheel) | REPRODUCE_ASSETS §3 |
| eng2-fast | 1 | 120 MB | public | | ✓ | Engine 2 ranker cache (output unchanged) | REPRODUCE_ASSETS §4 |
| eng2-rs | 1 | 0.3 MB | public | | ✓ | Rust kernel wheel (list unchanged, numba fallback exists) | REPRODUCE_ASSETS §5 |
| kernel source: vllm-wheels | — | — | public | ✓ | ✓ | vLLM 0.20.1 wheel | midx2_deps / REPRODUCE_DREAMS |

**Notes:**
- The "Purpose" column was compiled from dataset names and existing documents; to be verified one by one in R3.
- own2 uses only the 18 datasets ticked ✓ in the own2 column, plus vllm-wheels. ownnmr9 uses 28. If only own2 is reproduced, the 10 datasets unique to ownnmr9 (cont2, dreams12v10, 6 midx2-*, eng2-fast, eng2-rs) are not needed.

## 4. R0 hosts' requirements (12-15, read from the Rules / Overview / hosts' forum replies)

- **Deliverable = "winning Submission"** (Rules 2.8):
  - The code of the final model must be delivered, this code must be able to generate the winning submission, and a description of resources must be attached.
  - **Must include training code, inference code and a description of the compute environment.**
  - The ranking is decided by the selected submission with the highest private score, i.e. ownnmr9 (0.486). So the main reproduction target is ownnmr9; own2 (the e2e part) is a subset of it.
- **Intermediate artifacts** (our paraphrase of host Marie Killian's forum replies, discussions 764288 / 762314 / 753775; not verbatim and not a ruling on this package):
  - Feature tables, candidate tables and checkpoints all need the original training or generation code, plus compliant data.
  - Rebuilding or retraining ourselves is allowed, but the rebuilt version must be the one actually used in the solution.
  - Our reading: bit-exact reproduction is not required and a "reasonable delta" is enough. The size of an acceptable delta was not stated; see [REPRODUCIBILITY_DISCLOSURE.md](../../../REPRODUCIBILITY_DISCLOSURE.md) §4.
  - The NIST ban covers these intermediate artifacts. The hosts will not approve public datasets one by one.
- **Data licences** (discussion 750330):
  - Non-commercial open data such as CC-BY-NC is allowed → DreaMS (CC-BY-NC) can be used.
  - Rules 2.5a: data or models with incompatible licences do not need to be re-licensed as MIT open source.
  - Our own code is licensed under MIT.
- ICEBERG / GLACIER trained on MassSpecGym are allowed (discussion 761105).
- **Key points of the rule text (checked word by word on the rules page after logging in, 12-15)**:
  - 1.6 Winner License Type = **"Open Source - MIT"**.
  - 2.5a: winning submissions and their source code must use an OSI-approved licence that does not restrict commercial use; the exception is that the part covering "input data or pretrained models with an incompatible license" does not need an open-source licence.
  - 1.7 / 2.4a: the competition data licence is **CC BY-NC 4.0**, non-commercial only.
  - 2.4b: competition data must not be disclosed or redistributed to non-participants → training rows and derived structure lists go neither into the public repository nor into public datasets.
  - 2.5b: a detailed description of the method must be provided, plus a link to a code repository with complete reproduction steps.
  - 3.6c: open-source code used must be OSI-licensed and not restrict commercial use.
- **Licence decision (12-15)**: the licence of the 18 datasets was changed via the API to CC BY-NC 4.0 (previously 6 CC0, 3 other). The rdkit wheel stays "Other"; it is actually BSD-3, and Kaggle has no BSD option. Changing the licence did not create new versions; version numbers and update dates are unchanged. They were afterwards switched to public (see the start of §3).
- Non-reproducible submissions may be removed from the leaderboard regardless of rank (discussion 752541).
- **Deadlines** (Foundational Rules 3.8, 3.9):
  - Winner candidates receive an email and **must reply within 1 week**.
  - After receiving the file request, **return** the prize documents (including tax form W-8BEN) **within 2 weeks**.
  - If the review finds issues, **fix them within 1 week** of the notice.
- **Disclosure post**: no mandatory requirement from the hosts was found. Many teams voluntarily posted an "External Data & Pretrained Model Disclosure" before 12-07.
- **Forum 768077** (request to reopen final selection): only a participant request; the hosts did not reply.

## 5. Datasets mounted but not used for prediction (confirmed by checking the code, 12-15)

In ownnmr9, 4 datasets are mounted but not used for prediction (fpnet-rank and fp-libsearch are mounted by both submissions).

| Dataset | Situation in the code |
|---|---|
| e2e-dreams12v10 (12-layer model) | Appears only in an **exclusion condition** of the glob at run_e2e18.py l.139; never read. The slot called "12-layer" in the code (MODEL12, l.202) was changed on 12-11 to load **r5lprod** (sha 5d189d43). |
| e2e-cont2-08b (old cont2) | Only its sha256 is computed in the notebook's submission cell and asserted equal to 6271d5a9…; **not used for prediction**. The 4th e2e model actually uses cont2prod-08b (fe62305d, l.228-235). But this assertion makes it a hard runtime dependency: if it is not mounted, the notebook fails with an error and stops. |
| fpnet-rank | Mounted by both notebooks; appears only in descriptive text, never referenced by any code path (see REPRODUCE_FPNET.md §1.2). |
| fp-libsearch | Mounted by both notebooks. `FPA = None`; its only use, `fp_predict.py --assets FPA`, is under `if FPA:` and never executes. In the two decoded code bases (e2e driver + all frozen cells) there is no glob without a dataset-name filter that could match its generic file names (model.pt / config.json / spectra.py etc.) (checked 12-15, REPRODUCE_FPNET.md §1.2). |

The hosts have not yet answered "whether mounted but unread files affect eligibility" (Q7 in forum 762314). The reproduction materials must state the 3 items above explicitly, with code line numbers as evidence.
