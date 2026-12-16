"""(12-12 midx2) PubChem tier row filter, inferred from the published tier (ahmedberatozer/casmi26-pubchem-tier):
single component, no isotope label, net formal charge 0 (zwitterions / nitro kept), elements only C H N O P S F Cl Br I,
at least one carbon (12-12: 200,000 sampled tier rows all contain C)."""
import re
BR = re.compile(r'\[([^\]]+)\]')
ATOM = re.compile(r'^(\d*)([A-Z][a-z]?|[cnops]|se|as)')
ORG = re.compile(r'Cl|Br|[BCNOPSFI]|[bcnops]')
OK = {'C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I', 'c', 'n', 'o', 'p', 's'}


def charge_of(inner):
    m = re.search(r'([+-]+)(\d*)$', re.sub(r':\d+$', '', inner))
    if not m: return 0
    sign = 1 if m.group(1)[0] == '+' else -1
    return sign * (int(m.group(2)) if m.group(2) else len(m.group(1)))


def keep(s):
    if '.' in s: return False
    q = 0
    for inner in BR.findall(s):
        m = ATOM.match(inner)
        if not m or m.group(1) or m.group(2) not in OK: return False
        q += charge_of(inner)
    if q != 0: return False
    outside = BR.sub('', s)
    if not ('C' in s.replace('Cl', '') or 'c' in s): return False
    return all(a in OK for a in ORG.findall(outside))
