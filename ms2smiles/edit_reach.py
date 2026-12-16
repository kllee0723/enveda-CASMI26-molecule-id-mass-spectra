"""(12-06 user "加入 编辑可重现加分，w=0.5") standalone edit-reachable rule for the notebook (no engram / engram_edit import):
structure / cuts / attachment / composition / join copied verbatim from engram_edit.py, reachable() = edit_bonus_prep.reachable() verbatim.
Per molecule: shortlist = the final top 25 (pass 1, no bonus), references = spec_nbr.py output [[similarity, SMILES], ...] (top 8 structures);
-> set of ik14 the rule reproduces (neighbour parent scaffold x substituents (<= 8 heavy atoms) of the shortlist top 10, formula already in the
shortlist). The caller adds w to the final key of pool candidates in that set (pcf_post.final vt = {m: set(ik14)}).
  python edit_reach.py REFS_JSON SHORTLIST_CSV OUT_JSON [DEADLINE_EPOCH]"""
from collections import Counter, defaultdict
from functools import lru_cache
import json, re, sys, time
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula


@lru_cache(maxsize=40000)
def structure(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        return None, None, None
    key = None if any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()) else Chem.MolToInchiKey(mol)[:14]
    return mol, key, CalcMolFormula(mol)


@lru_cache(maxsize=12000)
def cuts(smiles):
    mol = structure(smiles)[0]
    if mol is None:
        return ()
    result = []
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        pieces = Chem.GetMolFrags(
            Chem.FragmentOnBonds(mol, [bond.GetIdx()], dummyLabels=[(0, 0)]), asMols=True)
        if len(pieces) != 2:
            continue
        for core, side in (pieces, pieces[::-1]):
            if core.GetNumHeavyAtoms() >= max(5, mol.GetNumHeavyAtoms()/2):
                result.append((Chem.MolToSmiles(core, isomericSmiles=False),
                               Chem.MolToSmiles(side, isomericSmiles=False)))
    return tuple(result)


@lru_cache(maxsize=40000)
def attachment(core):
    mol = Chem.MolFromSmiles(core)
    dummy = next(atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0)
    bonds = list(Chem.FindAtomEnvironmentOfRadiusN(mol, 2, dummy))
    if not bonds:
        return core
    atoms = {index for b in bonds for index in (mol.GetBondWithIdx(b).GetBeginAtomIdx(),
                                                mol.GetBondWithIdx(b).GetEndAtomIdx())}
    return Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(atoms), bondsToUse=bonds,
                                    rootedAtAtom=dummy, isomericSmiles=False)


@lru_cache(maxsize=10000)
def composition(formula):
    return Counter({e: int(n or 1) for e, n in re.findall(r'([A-Z][a-z]?)([0-9]*)', formula)})


@lru_cache(maxsize=40000)
def join(core, side):
    mol = Chem.MolFromSmiles(core + '.' + side)
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            atom.SetAtomMapNum(1)
    try:
        joined = Chem.molzip(mol)
        Chem.SanitizeMol(joined)
    except (ValueError, RuntimeError):
        return None, None, None
    smiles = Chem.MolToSmiles(joined)
    _, key, formula = structure(smiles)
    return key, formula, smiles


def reachable(shortlist, references):
    existing = [structure(s) for s in shortlist]; formulas = {f for _, _, f in existing if f}
    target_atoms = [composition(f) for f in formulas]; donors = defaultdict(dict); out = set(); seen = set()
    for rank, (mol, _, _) in enumerate(existing[:10], 1):
        if mol is None: continue
        parent = max(Chem.GetMolFrags(mol, asMols=True), key=lambda m: m.GetNumHeavyAtoms())
        for core, side in cuts(Chem.MolToSmiles(parent)):
            if structure(side)[0].GetNumHeavyAtoms() <= 8: donors[attachment(core)].setdefault(side, rank ** -.5)
    for similarity, smiles in sorted(references, key=lambda x: -x[0]):
        mol, key, _ = structure(smiles)
        if mol is None or similarity != similarity: continue
        parent = max(Chem.GetMolFrags(mol, asMols=True), key=lambda m: m.GetNumHeavyAtoms()); ps = Chem.MolToSmiles(parent)
        _, pkey, formula = structure(ps)
        if pkey in seen: continue
        if len(seen) == 8: break
        seen.add(pkey)
        for core, original in cuts(ps):
            for side in donors.get(attachment(core), {}):
                if side == original: continue
                atoms = composition(formula).copy(); atoms.subtract(composition(structure(original)[2])); atoms.update(composition(structure(side)[2]))
                if atoms not in target_atoms: continue
                cand, actual, _ = join(core, side)
                if cand and actual in formulas: out.add(cand)
    return out


def reach_all(refs, shortlists, deadline=None):
    """refs {m: [[sim, smiles], ...]}, shortlists {m: [smiles, ...]} -> {m: sorted ik14}; molecules past the deadline are skipped; per-molecule errors skipped."""
    res = {}
    for m, sl in shortlists.items():
        if deadline and time.time() > deadline: break
        pairs = refs.get(m)
        if not pairs or not sl: continue
        try:
            hit = reachable([s for s in sl if s], pairs)
        except Exception:
            continue
        if hit: res[m] = sorted(hit)
    return res


if __name__ == '__main__':
    import pandas as pd
    refs = json.load(open(sys.argv[1])); sl = pd.read_csv(sys.argv[2], dtype=str, keep_default_na=False)
    dl = float(sys.argv[4]) if len(sys.argv) > 4 else None
    res = reach_all(refs, {str(m): str(s).split(';') for m, s in sl[['molecule_id', 'smiles']].values}, dl)
    json.dump(res, open(sys.argv[3], 'w')); print('edit-reachable: molecules', len(res), '| keys', sum(map(len, res.values())), flush=True)
