"""probe: do tier rows equal PubChem CID-SMILES / CID-Mass of their pc_cid? (2000 random rows)"""
import gzip, numpy as np, json, sys
P='/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-pubchem-popularity-prior/'
T=P+'casmi26-pubchem-tier/'
cid=np.load(P+'pc_cid.npy',mmap_mode='r'); m=np.load(T+'pc_mass.npy',mmap_mode='r'); off=np.load(T+'pc_off.npy',mmap_mode='r'); sm=np.load(T+'pc_smiles.npy',mmap_mode='r')
rng=np.random.default_rng(0); rows=np.sort(rng.choice(len(cid),2000,replace=False))
want={int(cid[r]):int(r) for r in rows if cid[r]>0}
tsmi={r:bytes(sm[off[r]:off[r+1]]).decode() for r in rows}
S={}; M={}
with gzip.open('/home/ri/Dev/CASMI/data/external/pubchem/CID-SMILES.gz','rt') as f:
    for ln in f:
        c,s=ln.rstrip('\n').split('\t',1); c=int(c)
        if c in want: S[c]=s
with gzip.open('/home/ri/Dev/CASMI/data/external/pubchem/CID-Mass.gz','rt') as f:
    for ln in f:
        p=ln.rstrip('\n').split('\t'); c=int(p[0])
        if c in want: M[c]=p[1:]
eq=0; ex=[]
for c,r in want.items():
    s=S.get(c); ok=(s==tsmi[r]); eq+=ok
    if not ok and len(ex)<15: ex.append((c,tsmi[r],s,M.get(c),float(m[r])))
mm=[abs(float(M[c][1])-float(m[r])) for c,r in want.items() if c in M]
print(json.dumps(dict(rows=len(rows),with_cid=len(want),smiles_found=len(S),smiles_equal=eq,mass_found=len(M),mass_absdiff_max=max(mm),mass_absdiff_med=float(np.median(mm)))))
for e in ex: print(e)
print('mass cols example', next(iter(M.items())))
