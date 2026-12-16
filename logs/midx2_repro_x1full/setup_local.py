import pathlib,shutil,json
r=pathlib.Path.cwd(); base=r.parents[1]/'public_backup/datasets'; kit=base/'sanpier__casmi-spectrum-model-v1/casmi_spectrum_model_v1'; pub=base/'ishankarnick__casmi-scorer-x1full'
for d in ['kit','cache','run','published','tmp']: (r/d).mkdir(exist_ok=True)
for f in kit.glob('*.py'): shutil.copy2(f,r/'kit'/f.name)
c=json.loads((pub/'config_used.json').read_text()); c.update(work=str(r/'cache'),output=str(r/'run'),train_path='/home/ri/Dev/CASMI/data/train.parquet',val_fraction=0,epochs=210,refit_epochs=210,require_gpu=True)
for p in [r/'config.json',r/'run/config.json',r/'published/config.json']: p.write_text(json.dumps(c,indent=2))
shutil.copy2(pub/'final_model.pt',r/'published/final_model.pt')
h=json.loads((pub/'refit_history.json').read_text())
(r/'published_history_summary.json').write_text(json.dumps(dict(epochs=len(h),first=h[0],last=h[-1],seconds=sum(x['seconds'] for x in h)),indent=2))
(r/'REPORT.md').write_text('''# x1full reconstruction (pre-training record)

Published history establishes 210 complete epochs × 500 steps, batch 96, full-data refit. The stored 1000 epochs/patience are not the executed duration. Public train.train_stage(refit=True) uses seed 20261023 + 1 = 20261024 for Python/NumPy/Torch and its local generator. model_seed=1 and refit_epochs are not read by the public kit; the deleted notebook prevents proving its custom handling. This run uses the unmodified public training function. val_fraction is set to 0; prepare still marks two validation identities because of max(2,...), but refit includes every identity, so no identities are withheld. No external data.

Reconstructed command, recorded before training:
```bash
./launch.sh
```
launch.sh runs the specified Python with taskset -c 8-11, CUDA_VISIBLE_DEVICES=0, PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, four-thread limits, task-local caches/temp, and no bytecode writes. runner.py calls prepare.prepare(config), then train.train_stage(data, config, output, cuda:0, refit=True, epochs=210, deadline=...). All architecture/optimizer/negative-sampling settings are copied from published config_used.json into config.json. The normalized_smiles alias is added at runtime, matching the documented v80 KIT_DELTA. Training allocator is capped below 12 decimal GB to leave room for CUDA context; watchdog also checks process GPU memory. Three-hour overall preparation/training deadline.

Exact original notebook command cannot be established from the surviving artifacts; this is the public-kit reconstruction, not a claim of recovered notebook source.
''')
