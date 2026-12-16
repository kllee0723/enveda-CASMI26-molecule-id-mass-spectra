"""Training rows whose prompt gives no molecular formula answer with the formula first: '<formula>\\n<SMILES>' (the
formula of the answer, RDKit CalcMolFormula); rows with a formula in the prompt keep the plain SMILES. All sources are
concatenated and shuffled.
  python ms2smiles/formula_first_rows.py <out.jsonl> <rows.jsonl> [<rows.jsonl> ...]
"""
import json, random, sys
from multiprocessing import Pool


def conv(line):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    d = json.loads(line)
    if 'Molecular formula:' in d['messages'][1]['content']:
        return line.rstrip('\n'), False
    t = d['messages'][-1]['content'].strip()
    m = Chem.MolFromSmiles(t)
    if m is None:
        return None, False
    d['messages'][-1]['content'] = f'{rdMolDescriptors.CalcMolFormula(m)}\n{t}'
    return json.dumps(d, ensure_ascii=False), True


def main():
    out, files = sys.argv[1], sys.argv[2:]
    lines = []
    for f in files:
        n = len(lines)
        lines += open(f).readlines()
        print(f'{f}: {len(lines) - n:,} rows', flush=True)
    random.Random(29).shuffle(lines)
    with Pool(16) as p:
        res = p.map(conv, lines, chunksize=2000)
    rows = [r for r, _ in res if r]
    with open(out, 'w') as f:
        f.write('\n'.join(rows) + '\n')
    print(f'{len(rows):,} rows -> {out} ({sum(c for _, c in res):,} formula-first, {len(lines) - len(rows)} dropped)')


if __name__ == '__main__':
    main()
