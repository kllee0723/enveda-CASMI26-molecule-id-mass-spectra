# Third-party code

Third-party source code that our pipeline imports or that is embedded in the final notebooks. Each folder keeps the authors' own licence and notices unchanged and adds a `SOURCE.md` (origin, version, what was left out). Our MIT licence does not apply to these folders.

| Folder | Origin | Licence | Used by |
|---|---|---|---|
| [ahmedberatozer_casmi26-training-code/](ahmedberatozer_casmi26-training-code/) | Kaggle dataset `ahmedberatozer/casmi26-training-code` | MIT (its `LICENSE`, © 2026 Ahmed Berat Özer); DreaMS port parts MIT © 2024 Roman Bushuiev (`THIRD_PARTY_NOTICES.txt`) | the `casmi` package imported by our scripts (version = `v1fe_code_casmi/`); retrieval side (Engine 1) of Pick 1 |
| [prvsiyan_casmi26-generation-code/](prvsiyan_casmi26-generation-code/) | Kaggle dataset `prvsiyan/casmi26-generation-code` | Apache-2.0 (its `LICENSE`) | training code of the Engine 2 fingerprint models and ranker of Pick 1 |
| [ms-pred_src_used/](ms-pred_src_used/) | ms-pred source tree (Goldman et al.) copied on 2026-11-06; upstream commit not recorded | MIT (its `LICENSE`, © 2023 Samuel Goldman) | MAGMA fragment labelling and the GLACIER fine-tune chain (training only; not used at Kaggle inference) |
| [midx_engine2/](midx_engine2/) | frozen cell 32 of the Pick 1 notebook (public Kaggle notebook code: prvsiyan's analog-propagation pipeline and the public "midx" notebook line) | Apache-2.0 (licence of public Kaggle notebooks) | `pv.py`, `pv_fp.py`, `casmi_engine.py` = Engine 2 at inference; imported by `ms2smiles/eng2_fast.py`, `midx_eng2_rs.py` |

Not included, cited only: `fingerprint_index.py` (inside the public dataset `wuliaokaola/casmi26-pubchem-popularity-prior`, from `dmitriigluzdov/casmi26-pubchem-popularity-prior`; no code licence stated). Installed packages (ms-pred MIT, vLLM Apache-2.0, ms-swift Apache-2.0, RDKit BSD-3 incl. Contrib `npscorer`) are pinned in `env/`. Per-dataset provenance of the retrieval side: [midx2_deps.md](../midx2_deps.md).
