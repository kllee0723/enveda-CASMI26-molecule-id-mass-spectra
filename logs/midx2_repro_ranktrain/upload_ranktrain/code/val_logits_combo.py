"""(12-12 midx2 reconstruction; the historical writer of data/val_model_logits_combo.npy was not published)
Model channel for dataset A (c2_np_recs2: 250 common NPs), made exactly like hard_logits_combo.py does it for dataset B:
m1 (fp_model_m1.pt) on the MERGED peaks of the record's spectra + s2 (fp_model_s2.pt) per spectrum, averaged.
Spectra / precursor / adduct / CE / mode / instrument come from the record itself (as build_v4.py reads them)."""
import numpy as np, pickle, time, score_model
from hard_logits_combo_merge import merge_peaks
recs = pickle.load(open('data/c2_np_recs2.pkl', 'rb'))
sc_m1 = score_model.Scorer('fp_model_m1.pt'); sc_s2 = score_model.Scorer('fp_model_s2.pt')
out = []; t0 = time.time()
for n, r in enumerate(recs):
    specs = [dict(mz=mz, it=it, prec=p, adduct=a, instrument=ins, ce=c, mode=m)
             for (mz, it), p, a, ins, c, m in zip(r['spec'], r['prec'], r['adduct'], r['instr'], r['ce'], r['mode'])]
    z_s2 = sc_s2.logits(specs)
    mz, it = merge_peaks(r['spec'])
    z_m1 = sc_m1.logits([dict(mz=mz, it=it, prec=float(np.median([s['prec'] for s in specs])), adduct=specs[0]['adduct'],
                              instrument=specs[0]['instrument'], ce=float(np.mean([s['ce'] for s in specs])),
                              mode=float(np.mean([s['mode'] for s in specs])))])
    out.append((z_m1 + z_s2) / 2.0)
    if n % 50 == 0: print(' ', n, len(recs), '%.0fs' % (time.time() - t0), flush=True)
np.save('data/val_model_logits_combo.npy', np.stack(out)); print('saved', len(out), flush=True)
