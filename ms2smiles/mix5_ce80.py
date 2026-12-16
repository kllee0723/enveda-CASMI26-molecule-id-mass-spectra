"""(11-17 user "还需要加入80ev。使用mix4格式") cont12_ce80_v7.py's 80 eV CE-fill blocks in the mix4 (0.8B) row format: same CE-fill v4u spectra
(magma_smoke/ce80_cefill, GLACIER, every enveda-180 (structure, test adduct) group) and the same rule (enveda-180 rows with < 4 blocks and no 80 eV
block get one '{adduct} 80 eV' block for their main adduct), rendered as build_data.py does for mix4: linear intensity / max, peaks >= 1 %,
top 32 by intensity, m/z order, [m/z 4 dp, I 3 dp], precursor of the group. No real block removed, no row added.
  .venv python: python ms2smiles/mix5_ce80.py IN.jsonl OUT.jsonl"""
import json, re, sys, collections
import numpy as np, pandas as pd
G = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/magma_smoke/ce80_cefill'
RX = re.compile(r'^(\S+) ([0-9.,]+) eV( \(merged\))?: <spec>', re.M)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    mt = pd.read_parquet(f'{G}/work/meta.parquet'); p = np.load(f'{G}/work/peaks.npz'); ip, mz, it = p['indptr'], p['mz'], p['intensity']
    OUT = {}
    for q, (si, ad, pr) in enumerate(zip(mt.struct_idx.values, mt.adduct.values, mt.precursor_mz.values)):
        cm, v = mz[ip[q]:ip[q + 1]].astype(float), it[ip[q]:ip[q + 1]].astype(float); v = v / v.max()
        keep = np.flatnonzero(v >= 0.01); keep = keep[np.argsort(-v[keep], kind='stable')][:32]; keep = keep[np.argsort(cm[keep])]
        pk = [[round(float(cm[k]), 4), round(float(v[k]), 3)] for k in keep]
        if len(pk) >= 3: OUT[(int(si), ad)] = f'{ad} 80 eV: <spec>' + json.dumps({'p': round(float(pr), 4), 'pk': pk}, separators=(',', ':')) + '</spec>'
    print(f'80 eV blocks available {len(OUT):,}', flush=True)
    st = collections.Counter()
    with open(dst, 'w') as o:
        for l in open(src):
            d = json.loads(l); u = d['messages'][1]['content']; st['rows'] += 1
            if d.get('lib') == 'enveda-180':
                b = RX.findall(u)
                if len(b) < 4 and not any('80' in ce.split(',') for _, ce, _ in b):
                    st['eligible'] += 1; k = (d['struct_idx'], collections.Counter(a for a, _, _ in b).most_common(1)[0][0])
                    if k in OUT:
                        j = u.rindex('</spec>') + len('</spec>'); d['messages'][1]['content'] = u[:j] + '\n' + OUT[k] + u[j:]; st['rows with an added 80 eV block'] += 1
                    else: st['eligible, no CE-fill spectrum'] += 1
            o.write(json.dumps(d) + '\n')
    print(src, dict(st), flush=True)


if __name__ == '__main__':
    main()
