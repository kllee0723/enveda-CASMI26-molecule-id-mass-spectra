"""e6 training rows (11-10, user): pool5 draws of epoch 0 and 1 (glacier_pool.py: two filter layers, <= 8 per structure x adduct per epoch, round-robin over collision energies), with the
three decisions of 11-10: (1) Orbitrap rows get ce = NaN (a concrete energy on Orbitrap rows lowers npex 35 eV; nominal + 8 eV does not help); (2) labelling rule 5 is NOT applied (external
low-energy [M+H]+ rows stay); (3) ion-trap and unknown-instrument rows are left out (no instrument slot). npex C rows of the pool are left out: they come in through train_npex.jsonl x80 as before.
Not applied: rule 3 (inferred energy at >= 60 eV) -- after (1) and (3) only ~1,900 QTOF rows are concerned; they keep the nominal value."""
import json, collections
M = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/magma_smoke'; C = collections.Counter()
with open(M + '/e6/train.jsonl', 'w') as f:
    for ep in (0, 1):
        for l in open(f'{M}/pool5/epoch{ep}.jsonl'):
            d = json.loads(l); lib, ic = d.pop('lib'), d.pop('ic'); d.pop('ppm'); d.pop('ex'); C[f'epoch {ep} drawn'] += 1
            if lib == 'enveda-np-examples': C['npex left out'] += 1; continue
            if ic in ('ion trap', 'other'): C['ion trap / other left out'] += 1; continue
            if ic == 'Orbitrap': d['ce'] = float('nan'); C['Orbitrap ce -> NaN'] += 1
            elif lib != 'enveda-180' and d['ce'] != d['ce']: C['other rows without ce'] += 1
            C['rows'] += 1; C['rows ' + ('enveda' if lib == 'enveda-180' else 'external')] += 1; f.write(json.dumps(d) + '\n')
print(dict(C))
