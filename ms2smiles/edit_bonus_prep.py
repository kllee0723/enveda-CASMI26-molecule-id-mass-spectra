"""(12-05 user "测 能被编辑重现就加分") per molecule: the pool candidates (sampled rows U PubChem candidates of the base run) whose structure the
reverse-edit rule (engram_edit: neighbour scaffold x substituents of the DreaMS24 top 10, formula already in the shortlist) can reproduce, shortlist
candidates INCLUDED (rescue_rank25 excludes them) -> {molecule: [ik14]} for evalA_run EVALA_EDIT_SET (+ EVALA_VTW to their final key).
  python ms2smiles/edit_bonus_prep.py GROUP MAXSIM OUT_JSON [REFS_JSON]"""
import json, os, sys
from collections import defaultdict
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engram_edit as EE
from rdkit import Chem
G, MAXSIM, OUT = sys.argv[1], float(sys.argv[2]), sys.argv[3]
C = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi'; L = f'{C}/local_eval/eval{G}'; R0 = f'{L}/run_dreams_r4_full_spellfix'
refs = json.load(open(sys.argv[4] if len(sys.argv) > 4 else f'/home/ri/Dev/CASMI/work/engram_r4/edit_module_verify/{G}_references.json'))   # (12-05) optional REFS_JSON (spec_nbr.py output)


def reachable(shortlist, references):
    existing = [EE.structure(s) for s in shortlist]; formulas = {f for _, _, f in existing if f}
    target_atoms = [EE.composition(f) for f in formulas]; donors = defaultdict(dict); out = set(); seen = set()
    for rank, (mol, _, _) in enumerate(existing[:10], 1):
        if mol is None: continue
        parent = max(Chem.GetMolFrags(mol, asMols=True), key=lambda m: m.GetNumHeavyAtoms())
        for core, side in EE.cuts(Chem.MolToSmiles(parent)):
            if EE.structure(side)[0].GetNumHeavyAtoms() <= 8: donors[EE.attachment(core)].setdefault(side, rank ** -.5)
    for similarity, smiles in sorted(references, key=lambda x: -x[0]):
        mol, key, _ = EE.structure(smiles)
        if mol is None or similarity != similarity: continue
        parent = max(Chem.GetMolFrags(mol, asMols=True), key=lambda m: m.GetNumHeavyAtoms()); ps = Chem.MolToSmiles(parent)
        _, pkey, formula = EE.structure(ps)
        if pkey in seen: continue
        if len(seen) == 8: break
        seen.add(pkey)
        for core, original in EE.cuts(ps):
            for side in donors.get(EE.attachment(core), {}):
                if side == original: continue
                atoms = EE.composition(formula).copy(); atoms.subtract(EE.composition(EE.structure(original)[2])); atoms.update(EE.composition(EE.structure(side)[2]))
                if atoms not in target_atoms: continue
                cand, actual, _ = EE.join(core, side)
                if cand and actual in formulas: out.add(cand)
    return out


sub = pd.read_csv(f'{R0}/sub_final.csv', keep_default_na=False).set_index('molecule_id').smiles
rows = {d['m']: {r[0] for r in d['rows']} for d in map(json.loads, open(f'{R0}/s.all.jsonl'))}; Cn = json.load(open(f'{R0}/pcf_C.json'))
ans = pd.read_csv(f'{L}/answers.csv').set_index('molecule_id').inchikey14
res, n_truth, n_keys = {}, 0, 0
for m, pairs in refs.items():
    if m not in sub.index: continue
    pairs = [(s, x) for s, x in pairs if s < MAXSIM]
    if not pairs: continue
    pool = rows.get(m, set()) | {k for k, _ in (Cn.get(m) or [])}
    hit = sorted(reachable([s for s in sub[m].split(';') if s], pairs) & pool)
    if hit: res[m] = hit; n_keys += len(hit); n_truth += ans.get(m) in hit
json.dump(res, open(OUT, 'w'))
print(f'{G} maxsim {MAXSIM}: molecules with reachable pool candidates {len(res)} | keys {n_keys} | truth among them {n_truth}')
