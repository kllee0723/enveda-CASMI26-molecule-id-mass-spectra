"""A shallower copy of a small-vocabulary Qwen3.5 base for quick data tests: keeps whole lllF blocks of the 24 layers.
  /home/ri/Dev/arc26/.venv/bin/python ms2smiles/slice_layers.py <src dir> <out dir> 0,2,5
"""
import json, re, shutil, sys
from pathlib import Path
from safetensors.torch import load_file, save_file
src, dst, blocks = Path(sys.argv[1]), Path(sys.argv[2]), [int(x) for x in sys.argv[3].split(',')]
dst.mkdir(parents=True, exist_ok=True); keep = [b * 4 + i for b in blocks for i in range(4)]; new = {o: n for n, o in enumerate(keep)}
sd = load_file(src / 'model.safetensors'); out = {}; pat = re.compile(r'^(.*\.layers\.)(\d+)(\..*)$')
for k, v in sd.items():
    m = pat.match(k)
    if m and 'language_model' in k:
        if int(m.group(2)) in new:
            out[f'{m.group(1)}{new[int(m.group(2))]}{m.group(3)}'] = v.clone()
    elif not k.startswith('mtp'):
        out[k] = v.clone()
save_file(out, dst / 'model.safetensors', metadata={'format': 'pt'})
c = json.load(open(src / 'config.json')); t = c['text_config']; t['layer_types'] = [t['layer_types'][i] for i in keep]; t['num_hidden_layers'] = len(keep); json.dump(c, open(dst / 'config.json', 'w'), indent=2)
for f in src.iterdir():
    if f.is_file() and not (dst / f.name).exists():
        shutil.copy(f, dst / f.name)
print(len(keep), 'layers,', sum(v.numel() for v in out.values()) / 1e6, 'M tensors', t['layer_types'])
