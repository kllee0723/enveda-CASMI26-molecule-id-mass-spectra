"""Optional DreaMS24 rank-25 rescue using structure edits from spectral neighbors."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
import re

import pandas as pd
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


def rescue_rank25(shortlist, references, blocked=()):
    """Return a ranked list after filling one slot. References are (similarity, SMILES)."""
    existing = [structure(s) for s in shortlist]
    keys = {key for _, key, _ in existing if key}
    formulas = {formula for _, _, formula in existing if formula}
    target_atoms = [composition(formula) for formula in formulas]
    donors = defaultdict(dict)
    for rank, (mol, _, _) in enumerate(existing[:10], 1):
        if mol is None:
            continue
        parent = max(Chem.GetMolFrags(mol, asMols=True), key=lambda m:m.GetNumHeavyAtoms())
        for core, side in cuts(Chem.MolToSmiles(parent)):
            if structure(side)[0].GetNumHeavyAtoms() <= 8:
                donors[attachment(core)].setdefault(side, rank**-.5)
    if not donors:
        return list(shortlist)
    best = None
    seen = set()
    for similarity, smiles in sorted(references, key=lambda item: -item[0]):
        mol, key, _ = structure(smiles)
        if not math.isfinite(similarity) or mol is None or key in blocked:
            continue
        parent = max(Chem.GetMolFrags(mol, asMols=True), key=lambda m:m.GetNumHeavyAtoms())
        parent_smiles = Chem.MolToSmiles(parent)
        _, parent_key, formula = structure(parent_smiles)
        if parent_key in blocked or parent_key in seen:
            continue
        if len(seen) == 8:
            break
        seen.add(parent_key)
        for core, original in cuts(parent_smiles):
            for side, weight in donors.get(attachment(core), {}).items():
                if side == original:
                    continue
                atoms = composition(formula).copy()
                atoms.subtract(composition(structure(original)[2]))
                atoms.update(composition(structure(side)[2]))
                if atoms not in target_atoms:
                    continue
                candidate, actual, product = join(core, side)
                if not candidate or candidate in keys or actual not in formulas:
                    continue
                order = (-similarity * weight, product)
                if best is None or order < best:
                    best = order
    return list(shortlist[:24]) + [best[1]] if best is not None else list(shortlist)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shortlist', type=Path, help='CSV with molecule_id and semicolon-separated smiles')
    parser.add_argument('references', type=Path, help='JSON mapping molecule_id to [similarity, SMILES] pairs')
    parser.add_argument('output', type=Path)
    parser.add_argument('--blocked', type=Path, help='optional JSON array of excluded reference keys')
    args = parser.parse_args()
    frame = pd.read_csv(args.shortlist, keep_default_na=False)
    references = json.loads(args.references.read_text())
    blocked = set(json.loads(args.blocked.read_text())) if args.blocked else set()
    for idx, row in frame.iterrows():
        matches = references.get(str(row.molecule_id))
        if matches:
            shortlist = [s for s in row.smiles.split(';') if s]
            frame.at[idx, 'smiles'] = ';'.join(rescue_rank25(shortlist, matches, blocked))
    frame.to_csv(args.output, index=False)


if __name__ == '__main__':
    main()
