"""Rust core for MAGMA fragment enumeration and peak matching.

Replaces three pure-compute pieces; RDKit still parses / canonicalizes
(InChI roundtrip) / Kekulizes the molecule in ``FragmentEngine.__init__``,
which fixes the atom order:

* ``generate_fragments`` (graph search / WL hashing / scoring),
* ``get_frag_masses`` (expanded mass table, cached per engine),
* ``ppm_match_arrays`` (the ppm block from ``run_magma.magma_augmentation``).

Usage::

    from ms2smiles.magma_rs import patch
    patch()                      # monkeypatch generate_fragments + get_frag_masses
    # or, without touching the class:
    fe = FragmentEngine(smiles)
    generate_fragments(fe)
    masses = get_frag_masses(fe)
    min_ppms, cands = ppm_match_arrays(masses, scores, adj_m, adj_e_m, 10.0)

The resulting ``fe.frag_to_entry`` has exactly the same keys and fields as the
Python implementation, and the mass/ppm results are byte-for-byte identical.
Fragment ids and the order of *sets of hash strings* are not reproduced
(CPython randomizes string-set order anyway); every semantic value is.
"""

import numpy as np

import magma_fast as _core


def _mass_table(self):
    """Build (and cache) the expanded mass table for one FragmentEngine."""
    table = self.__dict__.get("_rs_mass_table")
    if table is None:
        entries = self.frag_to_entry
        vals = list(entries.values())
        table = _core.MassTable(
            list(entries.keys()),
            [v["frag"] for v in vals],
            [float(v["base_mass"]) for v in vals],
            [int(v["score"]) for v in vals],
            [int(v["max_remove_hs"]) for v in vals],
            [int(v["max_add_hs"]) for v in vals],
            [int(x) for x in self.shift_buckets],
            [int(x) for x in self.shift_bucket_inds],
            [float(x) for x in self.shift_bucket_masses],
        )
        self.__dict__["_rs_mass_table"] = table
    return table


def get_frag_masses(self):
    """Drop-in replacement for ``FragmentEngine.get_frag_masses``."""
    hashes, frags, shifts, masses, scores = _mass_table(self).get_frag_masses()
    return (
        np.array(hashes, dtype="U64"),
        np.array(frags),
        shifts,
        masses,
        scores,
    )


def ppm_match_arrays(masses, scores, adjusted_m, adjusted_e_m, ppm_diff):
    """Rust equivalent of the ppm block in ``run_magma.py``.

    ``masses`` / ``scores`` must already be score-sorted.  Returns
    ``(min_ppms, candidate_index_arrays)``.
    """
    return _core.ppm_match(
        np.ascontiguousarray(masses, dtype=np.float64),
        np.ascontiguousarray(scores, dtype=np.int64),
        np.ascontiguousarray(adjusted_m, dtype=np.float64),
        np.ascontiguousarray(adjusted_e_m, dtype=np.float64),
        float(ppm_diff),
    )


def ppm_match(self, masses, scores, adjusted_m, adjusted_e_m, ppm_diff):
    return ppm_match_arrays(masses, scores, adjusted_m, adjusted_e_m, ppm_diff)


def generate_fragments(self):
    self.frag_to_entry = _core.enumerate_fragments(
        int(self.natoms),
        list(self.atom_symbols),
        [int(x) for x in self.atom_hs],
        [float(x) for x in self.atom_weights_h],
        int(self.total_hs),
        [[int(x) for x in row] for row in self.bonded_atoms],
        [[int(x) for x in row] for row in self.bonded_types],
        [int(a) for a, _ in self.bond_inds_list],
        [int(b) for _, b in self.bond_inds_list],
        [int(x) for x in self.bond_types_list],
        int(self.max_broken_bonds),
        int(self.max_tree_depth),
        as_dict=True,
    )
    self.__dict__.pop("_rs_mass_table", None)


def patch(fragmentation_module=None):
    """Monkeypatch ``generate_fragments`` and ``get_frag_masses`` in place."""
    if fragmentation_module is None:
        import ms_pred.magma.fragmentation as fragmentation_module
    fragmentation_module.FragmentEngine.generate_fragments = generate_fragments
    fragmentation_module.FragmentEngine.get_frag_masses = get_frag_masses
    return fragmentation_module
