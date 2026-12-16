"""PubChem tier candidates with the documentation prior (dmitriigluzdov/casmi26-pubchem-popularity-prior).

The tier holds 105.9M stereo-free PubChem structures sorted by neutral mass; pop = ln(1 + substance records) +
ln(1 + PubMed articles). For a mass window the best-documented `top` rows are kept and their Morgan
fingerprints (radius 2, 2048 bits, as in training) are computed with RDKit.
"""
from pathlib import Path
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog('rdApp.*')


class Tier:
    def __init__(self, prior_dir):
        d = Path(prior_dir)
        t = d / 'casmi26-pubchem-tier' if (d / 'casmi26-pubchem-tier').is_dir() else d
        self.mass = np.load(t / 'pc_mass.npy', mmap_mode='r')
        self.off = np.load(t / 'pc_off.npy', mmap_mode='r')
        self.smiles_buf = np.load(t / 'pc_smiles.npy', mmap_mode='r')
        self.ik = np.load(d / 'pc_ik14.npy', mmap_mode='r')
        self.lsid = np.load(d / 'pc_lsid.npy', mmap_mode='r')
        self.lpmid = np.load(d / 'pc_lpmid.npy', mmap_mode='r')
        self.lsyn = np.load(d / 'pc_lsynonyms.npy', mmap_mode='r')
        self.np_bits = np.load(d / 'pc_np.npy', mmap_mode='r')
        self.src = np.load(d / 'pc_src_mask.npy', mmap_mode='r')
        self.gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def candidates(self, m, ppm, top):
        """inchikey14 (str), SMILES, pop (float32) and packed fingerprints of the window's best-documented rows."""
        lo, hi = np.searchsorted(self.mass, [m * (1 - ppm * 1e-6), m * (1 + ppm * 1e-6)])
        pop = self.lsid[lo:hi].astype(np.float32) + self.lpmid[lo:hi].astype(np.float32)
        rows = np.arange(lo, hi)
        if len(rows) > top:
            keep = np.argsort(-pop, kind='stable')[:top]
            rows, pop = rows[keep], pop[keep]
        iks, smis, pops, fps = [], [], [], []
        for r, pp in zip(rows, pop):
            smi = bytes(self.smiles_buf[self.off[r]:self.off[r + 1]]).decode()
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            iks.append(self.ik[r].decode()); smis.append(smi); pops.append(pp)
            fps.append(np.packbits(self.gen.GetFingerprintAsNumPy(mol).astype(bool)))
        return (np.array(iks, dtype=object), np.array(smis, dtype=object), np.array(pops, np.float32),
                np.stack(fps) if fps else np.zeros((0, 256), np.uint8))


    def candidates_full(self, m, ppm, top):
        """Like candidates(), plus the ranker's per-candidate tier columns and RDKit properties."""
        lo, hi = np.searchsorted(self.mass, [m * (1 - ppm * 1e-6), m * (1 + ppm * 1e-6)])
        pop = self.lsid[lo:hi].astype(np.float32) + self.lpmid[lo:hi].astype(np.float32)
        rows = np.arange(lo, hi)
        if len(rows) > top:
            rows = rows[np.argsort(-pop, kind='stable')[:top]]
        out = {k: [] for k in ('row', 'ik', 'smiles', 'fp', 'formula', 'heavy', 'rings')}
        for r in rows:
            smi = bytes(self.smiles_buf[self.off[r]:self.off[r + 1]]).decode()
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            out['row'].append(r); out['ik'].append(self.ik[r].decode()); out['smiles'].append(smi)
            out['fp'].append(np.packbits(self.gen.GetFingerprintAsNumPy(mol).astype(bool)))
            out['formula'].append(rdMolDescriptors.CalcMolFormula(mol))
            out['heavy'].append(mol.GetNumHeavyAtoms()); out['rings'].append(rdMolDescriptors.CalcNumRings(mol))
        r = np.array(out['row'], np.int64)
        return {'ik': np.array(out['ik'], dtype=object), 'smiles': np.array(out['smiles'], dtype=object),
                'fp': np.stack(out['fp']) if out['fp'] else np.zeros((0, 256), np.uint8),
                'formula': np.array(out['formula'], dtype=object), 'heavy': np.array(out['heavy'], np.int16),
                'rings': np.array(out['rings'], np.int16), 'mass': np.asarray(self.mass[r]),
                'lsid': self.lsid[r].astype(np.float32), 'lpmid': self.lpmid[r].astype(np.float32),
                'lsyn': self.lsyn[r].astype(np.float32), 'np_bits': self.np_bits[r].astype(np.int8),
                'src_lib': (self.src[r] & 1).astype(np.int8)}


_TIER = {}


def window_job(args):
    """multiprocessing helper: (prior_dir, mass, ppm, top[, full]) -> Tier.candidates / candidates_full"""
    prior_dir, m, ppm, top = args[:4]
    if prior_dir not in _TIER:
        _TIER[prior_dir] = Tier(prior_dir)
    if len(args) > 4 and args[4]:
        return _TIER[prior_dir].candidates_full(m, ppm, top)
    return _TIER[prior_dir].candidates(m, ppm, top)
