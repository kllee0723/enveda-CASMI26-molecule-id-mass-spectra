# midx2 dataset rebuilds: what is shipped here

Pick 1 (fusion) mounts the midx2 engine datasets listed in [midx2_deps.md](../midx2_deps.md).
We rebuilt each one from public inputs and compared it with the published version.
This folder keeps **our own** rebuild scripts, task notes, reports and small comparison files.
It leaves out:

- **Third-party code.** Files that are byte-identical to a public source are not copied again. Get them from the source named below, or from [third_party/](../third_party/).
- **Downloads, intermediate data and model outputs.** They are large, and some are derived from competition data (Rules 2.4b).
- **Local Kaggle-notebook copies and local engine runs** (`logs/midx2/`, `logs/midx2_local/`). These are notebook builds and outputs on the local placeholder test set, which is a train subset. The frozen notebooks are in [ms2smiles/repro/final/](../ms2smiles/repro/final/).

Each published dataset also contains a curated `rebuild/` folder. Copies of those folders, plus each dataset's README, are in [ms2smiles/repro/midx2_datasets/](../ms2smiles/repro/midx2_datasets/).

Files named `TASK.md` are the briefs we wrote for the agent that ran the rebuild. Files named `REPORT.md` are its results. Paths such as `/media/ri/...` are local storage paths.

| Folder | Rebuilds | Our files | Third-party files used but not copied |
|---|---|---|---|
| [midx2_repro_v2pool](midx2_repro_v2pool/) | ahmedberatozer/casmi26-v2-pool | `TASK.md`, `CHANGES.txt`, `scripts/05_build_pool_core.py` (trimmed copy of the author's 05) | Özer `02_build_coconut.py`, `05_build_pool.py` → [third_party/ahmedberatozer_casmi26-training-code](../third_party/ahmedberatozer_casmi26-training-code/) |
| midx2_repro_fpfull1 (nothing of ours to ship) | fpnet-full1 (inside v4g) | none: the author's scripts were run unmodified (`06_train_fpnet.py --steps 40000 --holdout "" --val_every 40000`) | the whole `casmi/` package and `scripts/` → [third_party/ahmedberatozer_casmi26-training-code](../third_party/ahmedberatozer_casmi26-training-code/) |
| [midx2_repro_foldsafe](midx2_repro_foldsafe/) | casmi26-midx2-fold-safe-fpnet (fold 0) | training histories (rebuilt and smoke) | dmitriigluzdov `make_split.py`, `train_fpnet.py` (public Kaggle dataset) |
| [midx2_repro_ranktrain](midx2_repro_ranktrain/) | prvsiyan ranker training rows (stage 1) | `TASK.md`, `REPORT.md`, `work/runstep.py`, `work/patched/…` (path patches of prvsiyan's preparation scripts, Apache-2.0), `mine/*`, `upload_ranktrain/*` | prvsiyan `fp-models-v2`, `ranker-features` → [third_party/prvsiyan_casmi26-generation-code](../third_party/prvsiyan_casmi26-generation-code/) |
| [midx2_repro_x1full](midx2_repro_x1full/) | casmi-scorer-x1full | runner, compare, watchdog, launch scripts, reports, configs | `kit/` and model code: public `sanpier/casmi-spectrum-model-v1` dataset and `popwenman/casmi26-scorer-train-v80` notebook |
| [midx2_repro_chebi](midx2_repro_chebi/) | casmi-chebi-lmsd-structures | comparison and stats JSON | none |
| [midx2_repro_extlib](midx2_repro_extlib/) | casmi26-midx2-extlib-gnps-full | `build_extlib.py`, `TASK*.md`, `REPORT.md`, `final/BUILD.json` | none |
| [midx2_repro_massbank](midx2_repro_massbank/) | casmi26-midx2-massbankharmonized | `build_massbank.py`, download / audit / report scripts, manifests | none |
| [midx2_repro_kt](midx2_repro_kt/) | external spectra in casmi26-midx2-np-knowledge-table | `build_kt_spectra.py`, `source_parsers.py`, download / report scripts | none |
| [midx2_repro/np_table](midx2_repro/np_table/) | NP / tier arrays in casmi26-midx2-np-knowledge-table | `src/*` (tier maps, CID arrays, folds, compare) | dmitriigluzdov `build_np.py` (public `casmi26-natural-product-knowledge-table` dataset) |
| [midx2_repro/pubchem_annot](midx2_repro/pubchem_annot/) | annotation arrays in casmi26-pubchem-popularity-prior | `TASK.md`, `scripts/` (rebuild, adaptations, compare, validate) | dmitriigluzdov `scripts/` (`build_pop.py`, `build_annot.py`, `build_delta.py`, `build_sources.py`, …) in the public `casmi26-pubchem-popularity-prior` dataset |
| [midx2_repro/pubchem_tier](midx2_repro/pubchem_tier/) | PubChem tier table | `probe.py` | none |

Downloaded Özer sources (`logs/midx2_repro/src/` locally) are the files in [third_party/ahmedberatozer_casmi26-training-code](../third_party/ahmedberatozer_casmi26-training-code/). The version that midx2 loads is `v1fe_code_casmi/`.
