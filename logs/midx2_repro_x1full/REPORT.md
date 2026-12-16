# x1full reconstruction (pre-training record)

Published history establishes 210 complete epochs × 500 steps, batch 96, full-data refit. The stored 1000 epochs/patience are not the executed duration. Public train.train_stage(refit=True) uses seed 20261023 + 1 = 20261024 for Python/NumPy/Torch and its local generator. model_seed=1 and refit_epochs are not read by the public kit; the deleted notebook prevents proving its custom handling. This run uses the unmodified public training function. val_fraction is set to 0; prepare still marks two validation identities because of max(2,...), but refit includes every identity, so no identities are withheld. No external data.

Reconstructed command, recorded before training:
```bash
./launch.sh
```
launch.sh runs the specified Python with taskset -c 8-11, CUDA_VISIBLE_DEVICES=0, PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, four-thread limits, task-local caches/temp, and no bytecode writes. runner.py calls prepare.prepare(config), then train.train_stage(data, config, output, cuda:0, refit=True, epochs=210, deadline=...). All architecture/optimizer/negative-sampling settings are copied from published config_used.json into config.json. The normalized_smiles alias is added at runtime, matching the documented v80 KIT_DELTA. Training allocator is capped below 12 decimal GB to leave room for CUDA context; watchdog also checks process GPU memory. Three-hour overall preparation/training deadline.

Exact original notebook command cannot be established from the surviving artifacts; this is the public-kit reconstruction, not a claim of recovered notebook source.
