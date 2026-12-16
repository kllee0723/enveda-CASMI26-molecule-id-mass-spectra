# Licence and NIST audit (R6)

Written 2026-12-15 for the hosts' reproducibility review. Scope: every input that the two selected submissions
(`ownnmr9`, `own2`) depend on, directly or through an intermediate artifact (checkpoints, feature tables, candidate
tables, simulated spectra). **[V]** = verified on disk or by a command run on 12-15. **[I]** = inferred from code,
notes or a published statement without re-running anything.

Host rules this answers: Rules 2.5/2.8, plus our paraphrase of discussions 750330, 753775, 761105, 762314, 764288 (not verbatim) — permitted data only,
the NIST ban extends to intermediates (feature tables, candidate tables, pretrained weights), non-commercial open
data (CC-BY-NC) is allowed, and MassSpecGym-trained ICEBERG/GLACIER is allowed.

## 1. Verdict

**Among everything we added (external libraries, simulators, pretrained weights, intermediates), no NIST spectra, no
NIST-trained model and no NIST-derived table enters either submission, at any stage of training, simulation or
inference.** The competition's own `train.parquet` cannot be traced below the library level (§2), so for its `gnps`
rows we rely on the hosts' curation. The three places where the word "NIST" legitimately appears are listed in §4;
each is either inside the hosts' own competition data, removed by our rebuild, or a file-format name, not NIST data.

## 2. Real spectra

| Source | Where used | Licence | NIST |
|---|---|---|---|
| Competition `train.parquet` (2,539,608 rows) | all e2e training rows, GLACIER fine-tuning, FPNet training, library cosine | competition data terms | host-supplied; see §4.1 |
| Competition `test.parquet` | inference input only | competition data terms | — |
| `wuliaokaola/casmi26-midx2-extlib-gnps-full` (197,560 rows) | inference-time library overlay only (not training) | rebuilt by us from public GNPS/MassBank spectra | **GNPS-NIST14-MATCHES rows dropped** (§4.2) |
| `wuliaokaola/casmi26-midx2-massbankharmonized` (139,744 rows) | inference-time library | MassBank 2026.03 + 2026.11, per-row `license` column preserved | none |

`train.parquet` composition [V] 12-15 (`ingest_lib` census over all 2,539,608 rows):

```
1,153,785  enveda-180        527,581  pluskal_ms2       347,171  riken
  220,849  gnps              101,727  massbank           92,416  mona
   50,933  spectraverse       40,765  msdial              2,545  drug_plus
    1,184  enveda-np-examples    652  masaryk
```

No `ingest_lib` value is NIST or NIST-derived. The file carries no sub-library column, so the `gnps` component
cannot be split further; we cannot rule out GNPS-NIST14-MATCHES records in it. We read discussion 750330 as permitting them, but this is our
reading, and the file's contents are the hosts' competition data [I].

No external spectral library enters any training set. Verified per module: e2e (`REPRODUCE_E2E_MIX.md` §3,
`REPRODUCE_DREAMS.md` §6), FPNet (`REPRODUCE_FPNET.md` §3.3, prep reads only `data/train.parquet` plus the
simulation stores), GLACIER (`REPRODUCE_GLACIER.md` §(c)).

## 3. Structures, simulated spectra, pretrained weights and software

| Input | Where used | Licence / permission | NIST |
|---|---|---|---|
| PubChem (2026-12-12 snapshot and earlier) | formula prior, popularity prior, candidate pool, PubChem-NP simulation targets | public domain | none |
| COCONUT 10-2026 (`coconut_filtered`, 445,833 ik14) | candidate pool, simulation targets, neighbour draws | open (COCONUT terms) | none |
| LOTUS / NPAtlas | NP knowledge table (`ownnmr9` only) | open | none |
| ChEBI / LIPID MAPS / PubChemLite (CC0) | `midx2-v4g` candidate tables (`ownnmr9` only) | per `ATTRIBUTION.md` of each subfolder | none |
| GLACIER / ms-pred code (commit `708148c2a8eb`) + MassSpecGym checkpoints | all simulated spectra; inference GLACIER cosine term | MIT code; MassSpecGym weights permitted by discussion 761105 | none |
| ICEBERG package (same ms-pred subset + PyPI wheel) | early e2e simulated spectra; `ownnmr9` ICEBERG term | MIT / PyPI | none |
| DreaMS encoder (GeMS pretraining) | `r5lprod` spectrum encoder | upstream checkpoint MIT (Hugging Face) / CC-BY-4.0 (Zenodo 10997887); our fine-tuned `r5lprod` weights CC BY-NC 4.0 (trained on competition data); Rules 2.5a does not require relicensing | GeMS is built from public MassIVE data, not NIST [I] |
| Qwen3.5-0.8B | e2e decoder base | Apache-2.0 | none |
| RDKit 2026.3.3 wheels | metric / chemistry | BSD-3, byte-identical copies of the PyPI files (4 sha256 match pypi.org) [V, 12-13] | none |
| vLLM 0.20.1 cu129 wheel + compile cache | inference speed only | Apache-2.0 | none |
| Our own code | everything | **MIT** on delivery | — |

All simulated spectra in the delivered pipeline come from GLACIER or ICEBERG models whose only spectral training
inputs are `train.parquet` and MassSpecGym. Therefore the intermediates they produce (simulated rows, FPNet
fingerprints, e2e training rows) inherit a permitted provenance [I].

## 4. The three "NIST" hits, explained

1. **`gnps` rows inside `train.parquet`** — may include GNPS-NIST14-MATCHES records; not traceable below the library
   level. The file is the hosts' own competition data (we read 750330 / 748270 as permitting it; not confirmed for this package).
2. **117 GNPS-NIST14-MATCHES rows in the third-party `taeyangg4/casmi26-extlib-gnps-full`** — our own rebuild
   `wuliaokaola/casmi26-midx2-extlib-gnps-full` **drops them**, along with 904 rows that had no public source
   ([finalize_extlib.py](../finalize_extlib.py)). The earlier, higher-private-score submission `r18r-r5m4p` (0.489)
   mounted `takumuhata/casmi26-extlib` instead; it is **not** one of the selected submissions and is not part of
   this delivery (FROZEN.md §0).
3. **`casmi/ext_timstof_gnps/MassBank_NISTformat.msp`** [V] 12-15 — the only path on disk matching `*nist*`
   (case-insensitive) under the project's data root. It is MassBank's own distribution exported in the NIST `.msp`
   *file format*; it contains no NIST data. It was downloaded on 11-13 for a collision-energy analysis
   ([tof_ce_infer2.py](../../tof_ce_infer2.py)) and **is read by no training, simulation or inference script** —
   repository grep for `ext_timstof_gnps` hits only those two analysis scripts and the task archive [V].

## 5. How this was checked

- `ingest_lib` census over all rows of `data/train.parquet` (pyarrow) [V].
- `find <data root> -iname "*nist*"` → one hit, resolved in §4.3 [V].
- Repository grep for `NIST`, `ext_timstof_gnps`, `NISTformat` over `*.py`, `*.sh`, `*.md` (virtualenvs excluded) [V].
- Per-module provenance statements re-read: `REPRODUCE_E2E_MIX.md` §3, `REPRODUCE_DREAMS.md` §6,
  `REPRODUCE_FPNET.md` §3.3, `REPRODUCE_GLACIER.md` §(c), `REPRODUCE_CONT2PROD.md`, `REPRODUCE_ASSETS.md`,
  `midx2_deps.md` (dependency ledger, 28 datasets).
- Dataset-level licence and rebuild evidence: `midx2_deps.md` rows 1–14 and the per-dataset READMEs shipped inside
  each `wuliaokaola/casmi26-*` dataset.

## 6. Residual items

- The `gnps` component of `train.parquet` cannot be audited row-by-row for sub-library origin (no column). Host data.
- Third-party *public* artifacts that we kept as original files rather than rebuilding are listed in `midx2_deps.md`
  with their attribution files; all of them are structure- or model-derived, none is spectral NIST content [I].
- `prvsiyan` / `megayak` / `jnliang` / `analog-input` / `catalogue-saner` third-party datasets, whose reproduction
  chains were questioned on the forum, were **removed** from the final submissions (`midx2_deps.md`, last row) [V].
