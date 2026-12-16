import json,pathlib,hashlib,statistics
r=pathlib.Path.cwd();pub=r.parents[1]/'public_backup/datasets/ishankarnick__casmi-scorer-x1full'
read=lambda p:json.loads(pathlib.Path(p).read_text())
c=read(r/'config.json');h=read(r/'run/refit_history.json');ph=read(pub/'refit_history.json');result=read(r/'run/training_result.json');m=read(r/'comparison.json');env=read(r/'environment.json');audit=read(r/'cache/data_audit.json')
logs=[json.loads(x) for x in (r/'watchdog.jsonl').read_text().splitlines()];peak=max(x.get('gpu_mib',0) for x in logs)
delta=m['rebuilt_mrr25']-m['published_mrr25']
text='''# x1full public-kit reconstruction

## Verdict

Completed the public-kit full-data reconstruction and compared both checkpoints on identical inputs. This is evidence about behavioral reproducibility, not recovery of the deleted notebook or byte-identical weights. The published `model_seed: 1` is not consumed anywhere in the available kit, so the exact original seed handling remains unresolved.

'''
text+=f"Rebuilt MRR@25: **{m['rebuilt_mrr25']:.6f}**; published: **{m['published_mrr25']:.6f}**; difference: **{delta:+.6f}**. Rank-1 agreement: **{m['rank1_agreement']:.2%}**. These are training-data diagnostics, not held-out or competition scores. No numerical acceptance threshold was supplied.\n\n"
text+='''## Reconstructed invocation and recipe

`REPORT_pretraining.md` preserves the command and interpretation written before training. Run from this directory:

```bash
./launch.sh
```

The launcher sets CUDA device 0, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, CPU affinity 8–11, four-thread compute limits, task-local temp/cache directories, and disabled bytecode writes. It invokes `/home/ri/Dev/CASMI/.venv479/bin/python -u runner.py`. `runner.py` runs:

```python
prepare.ALIASES['smiles'].append('normalized_smiles')
prepare.prepare(cfg)
data = train.Data(cfg)
train.train_stage(data, cfg, output, torch.device('cuda:0'),
                  refit=True, epochs=210, deadline=deadline)
```

The alias is the same compatibility adjustment recorded in the v80 log. Copied kit source files are otherwise unchanged. Configuration is saved in `config.json` and `run/config.json`.

The published history and checkpoint establish 210 full epochs × 500 steps = 105,000 updates, `stage=full_refit`; the stored 1000 epochs/patience were not the executed duration. Full refit includes all molecular identities. We set `val_fraction=0`; the kit's preparation still assigns two identities a validation label via `max(2, ...)`, but the refit ignores this split and includes both. No holdout training or validation-based early stopping is run. No external data are used.

The public refit function uses `seed + 1`: effective Python/NumPy/Torch and local NumPy-generator seed **20261024**. `model_seed=1`, `refit_epochs=210`, and `val_every=5` are additional saved fields absent from public-kit logic; only the epoch count can be resolved from the history. It would be unsupported to claim that the deleted notebook's exact seed override was recovered. The run follows the public function rather than inventing an undocumented override.

'''
text+='| Setting | Value |\n|---|---|\n'
for k in ['batch_size','steps_per_epoch','fp_bits','max_peaks','min_peaks','width','heads','layers','embedding','dropout','temperature','aux_weight','fp_score_weight','hard_negatives','negative_pool','lr','weight_decay']:
 text+=f'| {k} | {c[k]} |\n'
text+='\nOptimizer: AdamW; fp16 autocast and GradScaler on CUDA; gradient norm clipping at 1; all sampling, intensity jitter, loss, and negative-pool logic unchanged.\n\n## Data and environment\n\n'
text+=f"Input: `/home/ri/Dev/CASMI/data/train.parquet`; SHA-256 `{audit['sources'][0]['sha256']}`. Prepared {audit['spectra']:,} spectra and {audit['molecules']:,} molecular identities. `cache/data_audit.json` contains filtering counts. Source and published-artifact hashes are in `provenance.json`.\n\n"
text+='```json\n'+json.dumps(env,indent=2)+'\n```\n\n'
text+='## Training result and limits\n\n'
text+=f"Completed {len(h)} epochs; {sum(x['steps'] for x in h):,} steps; partial epochs: {sum(x['partial_epoch'] for x in h)}. Sum of epoch training times: {sum(x['seconds'] for x in h):.1f} s; preparation plus training elapsed: {result['elapsed_seconds']:.1f} s. Published sum of epoch times: {sum(x['seconds'] for x in ph):.1f} s. These timings exclude some checkpoint/setup overhead.\n\n"
text+='| Epoch | Rebuilt loss | Published loss | Difference |\n|---|---:|---:|---:|\n'
for e in [1,5,10,50,100,150,210]:
 if e<=len(h):text+=f"| {e} | {h[e-1]['loss']:.9f} | {ph[e-1]['loss']:.9f} | {h[e-1]['loss']-ph[e-1]['loss']:+.9f} |\n"
text+=f"\nFinal loss difference: {h[-1]['loss']-ph[len(h)-1]['loss']:+.9f}. The published full-refit history has no validation MRR to compare.\n\n"
text+=f"CUDA allocator cap: 10.5 decimal GB, leaving room under the 12 GB process limit for the CUDA context. Recorded maximum allocated/reserved: {result['max_allocated_bytes']:,}/{result['max_reserved_bytes']:,} bytes. Highest 60-second sampled process GPU usage: {peak} MiB. CPU execution was restricted to cores 8–11 with at most four compute threads; CUDA/runtime housekeeping threads may also exist. The overall preparation/training deadline was three hours.\n\n"
text+='## Checkpoint comparison\n\nRun with `./launch_compare.sh`. Both checkpoints use the unchanged kit `inference.Scorer.score_candidates` on the same raw spectrum and candidate list. Deterministic sample: the first 2,000 distinct accepted prepared molecular identities encountered in parquet row order, one valid original spectrum per identity. Candidate sets contain the target plus 255 decoys from the kit `hard_pools`: same formula first, then nearby mass. This is a convenience sample, not a random or representative held-out sample. Cached fingerprints from `features.structure` are supplied through Scorer\'s normal cache to avoid repeating chemical preprocessing. No scoring equations are replaced.\n\n'
text+='| Metric | Value |\n|---|---:|\n'
for k,v in m.items():text+=f'| {k} | {v:.9f} |\n' if isinstance(v,float) else f'| {k} | {v} |\n'
text+='\nGlobal Pearson/Spearman pool all query-candidate pairs. Within-query rank correlation is Spearman over candidate scores, then averaged or medianed over queries. Rank-1 agreement compares candidate argmax (first index for ties). Gold ranks for MRR use pessimistic ties, matching the kit: `1 + count(decoy_score >= target_score)`; reciprocal rank is zero beyond rank 25.\n\nSaved: `comparison_candidates.npz`, `comparison_scores.npz`, `comparison_queries.csv`, and `comparison.json`. Query CSV spectrum_row values are zero-based original parquet row indices.\n\n## Operational record and limitations\n\nThe controller and a separate watchdog ran detached. Watchdogs polled every 60 seconds, recording controller/child liveness, CPU ticks, GPU usage, log/cache/checkpoint progress, and memory/time/stall limits in task-local JSONL logs. No duplicate worker was launched. The public checkpoint lacks optimizer/scaler/RNG state, so a failed training run cannot safely be resumed exactly; automatic training restarts were therefore disabled. All task-owned background processes are checked and stopped before final delivery; see `cleanup.json`. No network access, installation, commits, or writes outside this directory were used.\n\nThe saved config alone cannot prove exact reconstruction of the deleted driver. Hardware, CUDA, Python, and NumPy differ from the v80 reference environment; v80 is a reference driver, not evidence of x1full\'s exact environment. This comparison measures approximate score/ranking reproducibility on a limited training sample and does not establish hidden-test performance.\n'
(r/'REPORT.md').write_text(text)
print('Wrote REPORT.md')
