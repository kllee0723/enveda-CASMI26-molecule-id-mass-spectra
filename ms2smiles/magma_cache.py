"""Per-molecule cache for the MAGMA labelling (11-10). run_magma.magma_augmentation builds a FragmentEngine and enumerates its fragments once per
SPECTRUM; enumeration + mass table are 64% of a call (depth 4, Rust core) and depend on the molecule only (canonical smiles, max_broken_bonds,
max_tree_depth). patch() = magma_rs.patch() + a small LRU: spectra of the same molecule reuse frag_to_entry and the get_frag_masses arrays
(both are only read downstream). Workers must get the spectra of one molecule together (glacier_ft_data5.py dispatches per molecule)."""
import collections
import magma_rs

_C = collections.OrderedDict(); MAX = 4; STAT = collections.Counter()


def _key(fe):
    return fe.smiles, int(fe.max_broken_bonds), int(fe.max_tree_depth)


def generate_fragments(self):
    k = _key(self); c = _C.get(k)
    if c is None:
        magma_rs.generate_fragments(self); _C[k] = {'f': self.frag_to_entry}; STAT['miss'] += 1
        while len(_C) > MAX:
            _C.popitem(last=False)
    else:
        _C.move_to_end(k); self.frag_to_entry = c['f']; self.__dict__.pop('_rs_mass_table', None); STAT['hit'] += 1


def get_frag_masses(self):
    c = _C.get(_key(self))
    if c is not None and c['f'] is self.frag_to_entry:
        if 'm' not in c:
            c['m'] = magma_rs.get_frag_masses(self)
        return c['m']
    return magma_rs.get_frag_masses(self)


def patch(fragmentation_module=None):
    fr = magma_rs.patch(fragmentation_module)
    fr.FragmentEngine.generate_fragments = generate_fragments; fr.FragmentEngine.get_frag_masses = get_frag_masses
    return fr
