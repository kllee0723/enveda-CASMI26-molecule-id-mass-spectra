from pathlib import Path
R=Path(__file__).resolve().parent.parent
p=R/'scripts/build_delta.py';s=p.read_text()
s=s.replace("EX = f'{P}/data/pubchem-extras-20260927'", "EX = '/home/ri/Dev/CASMI/data/external/pubchem'")
a=s.index('sid = dict.fromkeys(cids, 0)');b=s.index('from rdkit import Chem',a)
s=s[:a]+'''# Adaptation: use the shared streamed counts; PMID is the PCLID->PMID join.
WORK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'work')
sid_array = np.load(os.path.join(WORK, 'cid_sid.npy'), mmap_mode='r')
pmid_array = np.load(os.path.join(WORK, 'cid_pmid.npy'), mmap_mode='r')
sid = {c: int(sid_array[c]) for c in cids}
pm = {c: int(pmid_array[c]) for c in cids}
log('cached public SID/PMID counts', len(cids))

'''+s[b:]
s=s.replace("source='PubChem Compound Extras 2026-09-27 (CID-SMILES, CID-InChI-Key, CID-SID, CID-PMID)'", "source='CID-SMILES 2026-10-27; SID and adapted literature PMID 2026-12-12; fixed published cohort'")
s=s.replace('G.mass.between(157.0, 1159.0)', "G.mass.between(float(os.environ.get('BUILD_MASS_MIN', '157')), float(os.environ.get('BUILD_MASS_MAX', '1159')))")
(R/'scripts/build_delta_adapted.py').write_text(s)
# Keep the published mass calculation, grouping, sorting, and NumPy packing unchanged.
