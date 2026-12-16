//! Exact Rust port of ms_pred.magma.fragmentation.FragmentEngine's
//! fragment enumeration.
//!
//! The molecule is still parsed / canonicalized / Kekulized by RDKit on the
//! Python side (that fixes the atom order).  This module only replaces the
//! graph search: generate_fragments + wl_hash + remove_atom + extend +
//! score_fragment + atom_pass_stats get_frag_masses inputs.
//!
//! Semantics are kept line-for-line identical to the Python implementation,
//! including the blake2b-32 WL hash labels.  The only intentional difference
//! is memoization of wl_hash per atom bitmask (pure function), and that
//! string-set iteration order (which CPython randomizes) is not reproduced.

use std::borrow::Cow;
use std::collections::HashMap;

use blake2b_simd::Params;
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyString};
use smallvec::SmallVec;

const VALID_ELEMENTS: [&str; 18] = [
    "C", "N", "P", "O", "S", "Si", "I", "H", "Cl", "F", "Br", "B", "Se", "Fe", "Co", "As", "Na",
    "K",
];
const H_POS: usize = 7;

fn element_index(sym: &str) -> usize {
    match sym {
        "C" => 0,
        "N" => 1,
        "P" => 2,
        "O" => 3,
        "S" => 4,
        "Si" => 5,
        "I" => 6,
        "H" => 7,
        "Cl" => 8,
        "F" => 9,
        "Br" => 10,
        "B" => 11,
        "Se" => 12,
        "Fe" => 13,
        "Co" => 14,
        "As" => 15,
        "Na" => 16,
        "K" => 17,
        _ => 0,
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Bits {
    w: SmallVec<[u64; 2]>,
}

impl Bits {
    fn zeros(nwords: usize) -> Self {
        let mut w = SmallVec::new();
        w.resize(nwords, 0);
        Bits { w }
    }

    fn full(natoms: usize) -> Self {
        let nwords = (natoms + 63) / 64;
        let mut b = Bits::zeros(nwords);
        for i in 0..natoms {
            b.w[i / 64] |= 1u64 << (i % 64);
        }
        b
    }

    #[inline]
    fn test(&self, i: usize) -> bool {
        (self.w[i / 64] >> (i % 64)) & 1 == 1
    }

    #[inline]
    fn set(&mut self, i: usize) {
        self.w[i / 64] |= 1u64 << (i % 64);
    }

    #[inline]
    fn clear(&mut self, i: usize) {
        self.w[i / 64] &= !(1u64 << (i % 64));
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.w.iter().all(|&x| x == 0)
    }

    fn to_hex(&self) -> String {
        let mut s = String::with_capacity(self.w.len() * 16);
        for word in self.w.iter().rev() {
            s.push_str(&format!("{:016x}", word));
        }
        let t = s.trim_start_matches('0');
        if t.is_empty() {
            "0".to_string()
        } else {
            t.to_string()
        }
    }
}

fn hash_label(s: &str) -> String {
    Params::new()
        .hash_length(32)
        .hash(s.as_bytes())
        .to_hex()
        .to_string()
}

/// Mirror of fragmentation.get_graph_hash: str(tuple(sorted(Counter(...).items())))
fn get_graph_hash(full_hashes: &[String]) -> String {
    let mut sorted: Vec<&str> = full_hashes.iter().map(|s| s.as_str()).collect();
    sorted.sort_unstable();
    let mut items: Vec<(&str, usize)> = Vec::with_capacity(sorted.len());
    for h in sorted {
        if let Some(last) = items.last_mut() {
            if last.0 == h {
                last.1 += 1;
                continue;
            }
        }
        items.push((h, 1));
    }

    let mut out = String::new();
    out.push('(');
    for (i, (k, v)) in items.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str("('");
        out.push_str(k);
        out.push_str("', ");
        out.push_str(&v.to_string());
        out.push(')');
    }
    if items.len() == 1 {
        out.push(',');
    }
    out.push(')');
    hash_label(&out)
}

/// Iteration order of a CPython set built by repeated ``add`` of small
/// non-negative ints (hash(i) == i), no deletions.  MAGMA iterates
/// ``list_ext_atoms`` (a set) in this order, which decides which ring bond is
/// charged when an atom is pulled, hence ``max_broken``.
fn cpython_set_order(adds: &[usize]) -> Vec<usize> {
    const MINSIZE: usize = 8;
    const LINEAR_PROBES: usize = 9;
    const PERTURB_SHIFT: u32 = 5;

    fn insert_clean(table: &mut [Option<usize>], mask: usize, v: usize) {
        let mut i = v & mask;
        let mut perturb = v;
        loop {
            let probes = if i + LINEAR_PROBES <= mask {
                LINEAR_PROBES
            } else {
                0
            };
            let mut e = i;
            let mut p = probes;
            loop {
                if table[e].is_none() {
                    table[e] = Some(v);
                    return;
                }
                if p == 0 {
                    break;
                }
                e += 1;
                p -= 1;
            }
            perturb >>= PERTURB_SHIFT;
            i = (i * 5 + 1 + perturb) & mask;
        }
    }

    fn add(table: &mut Vec<Option<usize>>, used: &mut usize, v: usize) {
        let mask = table.len() - 1;
        let mut i = v & mask;
        let mut perturb = v;
        loop {
            let probes = if i + LINEAR_PROBES <= mask {
                LINEAR_PROBES
            } else {
                0
            };
            let mut e = i;
            let mut p = probes;
            loop {
                match table[e] {
                    None => {
                        table[e] = Some(v);
                        *used += 1;
                        if (*used) * 5 >= mask * 3 {
                            let minused = if *used > 50_000 { *used * 2 } else { *used * 4 };
                            let mut newsize = MINSIZE;
                            while newsize <= minused {
                                newsize <<= 1;
                            }
                            let old: Vec<usize> = table.iter().flatten().cloned().collect();
                            let mut nt = vec![None; newsize];
                            let nm = newsize - 1;
                            for x in old {
                                insert_clean(&mut nt, nm, x);
                            }
                            *table = nt;
                        }
                        return;
                    }
                    Some(x) if x == v => return,
                    Some(_) => {}
                }
                if p == 0 {
                    break;
                }
                e += 1;
                p -= 1;
            }
            perturb >>= PERTURB_SHIFT;
            i = (i * 5 + 1 + perturb) & mask;
        }
    }

    let mut table: Vec<Option<usize>> = vec![None; MINSIZE];
    let mut used: usize = 0;
    for &v in adds {
        add(&mut table, &mut used, v);
    }
    table.into_iter().flatten().collect()
}

#[derive(Clone)]
struct Ext {
    new_frag: Bits,
    new_hash: String,
    removed_atom: usize,
    rm_bond_t: i32,
}

#[derive(Clone)]
struct Stats {
    form: String,
    base_mass: f64,
    frag_hs: i64,
    max_remove_hs: i64,
    max_add_hs: i64,
}

#[derive(Clone)]
struct Entry {
    hash: String,
    frag: Bits,
    id: usize,
    parents: Vec<usize>,
    parent_hashes: Vec<String>,
    parent_ind_removed: Vec<usize>,
    sibling_hashes: Vec<Vec<String>>,
    max_broken: i32,
    tree_depth: i32,
    score: i64,
    form: String,
    base_mass: f64,
    frag_hs: i64,
    max_remove_hs: i64,
    max_add_hs: i64,
}

struct Engine<'a> {
    natoms: usize,
    symbols: &'a [String],
    atom_hs: &'a [i64],
    weights: &'a [f64],
    total_hs: i64,
    bonded: &'a [Vec<usize>],
    bonded_types: &'a [Vec<i32>],
    bond_a: &'a [usize],
    bond_b: &'a [usize],
    bond_scores: Vec<i64>,
    max_broken_bonds: i64,
    max_tree_depth: i64,
    nwords: usize,
    wl_cache: HashMap<Bits, String>,
    /// `bondtype + "_" + element` labels.  Because of the reference typo the
    /// per-atom labels never change, so every neighbour label is one of these.
    label_table: Vec<[String; 18]>,
}

impl<'a> Engine<'a> {
    fn new(
        natoms: usize,
        symbols: &'a [String],
        atom_hs: &'a [i64],
        weights: &'a [f64],
        total_hs: i64,
        bonded: &'a [Vec<usize>],
        bonded_types: &'a [Vec<i32>],
        bond_a: &'a [usize],
        bond_b: &'a [usize],
        bond_types: &'a [i32],
        max_broken_bonds: i64,
        max_tree_depth: i64,
    ) -> Self {
        let bond_scores = bond_a
            .iter()
            .zip(bond_b.iter())
            .zip(bond_types.iter())
            .map(|((&a, &b), &t)| {
                let het = symbols[a] != "C" || symbols[b] != "C";
                (t as i64) * if het { 1 } else { 2 }
            })
            .collect();
        let label_table: Vec<[String; 18]> = (0..4)
            .map(|bt| std::array::from_fn(|ei| format!("{bt}_{}", VALID_ELEMENTS[ei])))
            .collect();
        Engine {
            natoms,
            symbols,
            atom_hs,
            weights,
            total_hs,
            bonded,
            bonded_types,
            bond_a,
            bond_b,
            bond_scores,
            max_broken_bonds,
            max_tree_depth,
            nwords: (natoms + 63) / 64,
            wl_cache: HashMap::new(),
            label_table,
        }
    }

    /// fragmentation.FragmentEngine.score_fragment
    fn score_fragment(&self, frag: &Bits) -> (i64, i64) {
        let mut score = 0i64;
        let mut breaks = 0i64;
        for i in 0..self.bond_a.len() {
            let a = self.bond_a[i];
            let b = self.bond_b[i];
            if frag.test(a) != frag.test(b) {
                score += self.bond_scores[i];
                breaks += 1;
            }
        }
        (breaks, score)
    }

    /// fragmentation.FragmentEngine.atom_pass_stats
    fn atom_stats(&self, frag: &Bits, depth: Option<i64>) -> Stats {
        let mut fragment_mass = 0.0f64;
        let mut counts = [0i64; 18];
        for atom in 0..self.natoms {
            if frag.test(atom) {
                fragment_mass += self.weights[atom];
                let pos = element_index(&self.symbols[atom]);
                counts[pos] += 1;
                counts[H_POS] += self.atom_hs[atom];
            }
        }
        let form = vec_to_formula(&counts);
        let frag_hs = counts[H_POS];

        let mut max_remove = frag_hs.min(self.max_broken_bonds);
        let mut max_add = (self.total_hs - frag_hs).min(self.max_broken_bonds);
        if let Some(d) = depth {
            max_remove = max_remove.min(d);
            max_add = max_add.min(d);
        }
        Stats {
            form,
            base_mass: fragment_mass,
            frag_hs,
            max_remove_hs: max_remove,
            max_add_hs: max_add,
        }
    }

    /// fragmentation.FragmentEngine.wl_hash (memoized; pure in the fragment)
    fn wl_hash(&mut self, template_fragment: &Bits) -> String {
        if let Some(h) = self.wl_cache.get(template_fragment) {
            return h.clone();
        }

        // NOTE: the reference Python implementation has a typo
        // (`cur_hash = new_hashes` instead of `cur_hashes = new_hashes`), so
        // its WL loop never updates the per-atom labels.  It therefore returns
        // exactly one round of neighbourhood hashing; reproduce that, not a
        // real WL refinement.
        let natoms = self.natoms;
        // The reference typo means cur_hashes never leaves `self.atom_symbols`,
        // so use the symbols directly instead of cloning them per fragment.
        let symbols = self.symbols;
        let label_table = &self.label_table;

        let mut new_hashes: Vec<String> = Vec::with_capacity(natoms);
        let mut labels: Vec<Cow<'_, str>> = Vec::with_capacity(8);
        let mut buf = String::with_capacity(128);
        for atom in 0..natoms {
            if !template_fragment.test(atom) {
                new_hashes.push(symbols[atom].clone());
                continue;
            }

            labels.clear();
            for (idx, &a) in self.bonded[atom].iter().enumerate() {
                if !template_fragment.test(a) {
                    continue;
                }
                let bondtype = self.bonded_types[atom][idx];
                let ei = element_index(&symbols[a]);
                let lab = if bondtype >= 0
                    && (bondtype as usize) < label_table.len()
                    && VALID_ELEMENTS[ei] == symbols[a]
                {
                    Cow::Borrowed(label_table[bondtype as usize][ei].as_str())
                } else {
                    Cow::Owned(format!("{}_{}", bondtype, symbols[a]))
                };
                labels.push(lab);
            }
            labels.sort_unstable();

            buf.clear();
            buf.push_str(&symbols[atom]);
            for l in &labels {
                buf.push_str(l);
            }
            new_hashes.push(hash_label(&buf));
        }

        let graph_hash = get_graph_hash(&new_hashes);
        self.wl_cache
            .insert(template_fragment.clone(), graph_hash.clone());
        graph_hash
    }

    /// fragmentation.extend
    fn extend(&self, start: usize, template_fragment: &Bits) -> Bits {
        let mut stack = vec![start];
        let mut new_fragment = Bits::zeros(self.nwords);
        while let Some(atom) = stack.pop() {
            for &a in self.bonded[atom].iter() {
                if !template_fragment.test(a) || new_fragment.test(a) {
                    continue;
                }
                new_fragment.set(a);
                stack.push(a);
            }
        }
        new_fragment
    }

    /// fragmentation.FragmentEngine.remove_atom
    fn remove_atom(&mut self, fragment: &Bits, atom: usize) -> Vec<Ext> {
        if !fragment.test(atom) {
            return Vec::new();
        }

        let mut template_fragment = fragment.clone();
        template_fragment.clear(atom);

        let mut adds: Vec<usize> = Vec::with_capacity(self.bonded[atom].len());
        let mut ext_bo: Vec<(usize, i32)> = Vec::with_capacity(self.bonded[atom].len());
        for (idx, &a) in self.bonded[atom].iter().enumerate() {
            if template_fragment.test(a) {
                let bt = self.bonded_types[atom][idx];
                if let Some(p) = ext_bo.iter_mut().find(|(x, _)| *x == a) {
                    p.1 = bt;
                } else {
                    adds.push(a);
                    ext_bo.push((a, bt));
                }
            }
        }
        let list_ext_atoms = cpython_set_order(&adds);

        if list_ext_atoms.len() == 1 {
            if template_fragment.is_zero() {
                return Vec::new();
            }
            let a = list_ext_atoms[0];
            let bo = ext_bo
                .iter()
                .find(|(x, _)| *x == a)
                .map(|(_, bt)| *bt)
                .unwrap_or(0);
            let new_hash = self.wl_hash(&template_fragment);
            return vec![Ext {
                new_frag: template_fragment,
                new_hash,
                removed_atom: atom,
                rm_bond_t: bo,
            }];
        }

        let mut extended_fragments: Vec<Ext> = Vec::new();
        for &a in list_ext_atoms.iter() {
            let rm_bond_t = ext_bo
                .iter()
                .find(|(x, _)| *x == a)
                .map(|(_, bt)| *bt)
                .unwrap_or(0);
            let mut is_ring = false;
            for fd in extended_fragments.iter() {
                if fd.new_frag.test(a) {
                    is_ring = true;
                }
            }
            if is_ring {
                continue;
            }
            let new_fragment = self.extend(a, &template_fragment);
            if new_fragment.is_zero() {
                continue;
            }
            let new_hash = self.wl_hash(&new_fragment);
            extended_fragments.push(Ext {
                new_frag: new_fragment,
                new_hash,
                removed_atom: atom,
                rm_bond_t,
            });
        }
        extended_fragments
    }

    /// fragmentation.FragmentEngine.generate_fragments
    fn generate(&mut self) -> Vec<Entry> {
        let root_frag = Bits::full(self.natoms);
        let (_rb, root_score) = self.score_fragment(&root_frag);
        let root_stats = self.atom_stats(&root_frag, Some(0));
        let root_hash = self.wl_hash(&root_frag);

        let mut entries: Vec<Entry> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();

        entries.push(Entry {
            hash: root_hash.clone(),
            frag: root_frag,
            id: 0,
            parents: Vec::new(),
            parent_hashes: Vec::new(),
            parent_ind_removed: Vec::new(),
            sibling_hashes: Vec::new(),
            max_broken: 0,
            tree_depth: 0,
            score: root_score,
            form: root_stats.form,
            base_mass: root_stats.base_mass,
            frag_hs: root_stats.frag_hs,
            max_remove_hs: root_stats.max_remove_hs,
            max_add_hs: root_stats.max_add_hs,
        });
        index.insert(root_hash.clone(), 0);

        let mut current_fragments: Vec<String> = vec![root_hash];
        let mut new_fragments: Vec<String> = Vec::new();
        let mut cur_id: usize = 0;

        for step in 0..self.max_tree_depth {
            for frag_hash in current_fragments.iter() {
                let pi = index[frag_hash];
                let cur_parent = entries[pi].id;
                let fragment = entries[pi].frag.clone();
                let parent_broken = entries[pi].max_broken;
                let cur_parent_hash = frag_hash.clone();

                for atom in 0..self.natoms {
                    let extended_fragments = self.remove_atom(&fragment, atom);
                    let mut sibling_set: Vec<String> = Vec::with_capacity(extended_fragments.len());
                    for x in &extended_fragments {
                        if !sibling_set.contains(&x.new_hash) {
                            sibling_set.push(x.new_hash.clone());
                        }
                    }

                    for fd in extended_fragments.into_iter() {
                        let temp_sibs: Vec<String> = sibling_set
                            .iter()
                            .filter(|h| **h != fd.new_hash)
                            .cloned()
                            .collect();
                        let max_broken = parent_broken + fd.rm_bond_t;

                        if let Some(&oi) = index.get(&fd.new_hash) {
                            if entries[oi].max_broken == max_broken {
                                entries[oi].parent_ind_removed.push(fd.removed_atom);
                                entries[oi].parents.push(cur_parent);
                                entries[oi].parent_hashes.push(cur_parent_hash.clone());
                                entries[oi].sibling_hashes.push(temp_sibs);
                            }
                        } else {
                            cur_id += 1;
                            let (_b, score) = self.score_fragment(&fd.new_frag);
                            let stats = self.atom_stats(&fd.new_frag, Some(max_broken as i64));
                            let e = Entry {
                                hash: fd.new_hash.clone(),
                                frag: fd.new_frag,
                                id: cur_id,
                                parents: vec![cur_parent],
                                parent_hashes: vec![cur_parent_hash.clone()],
                                parent_ind_removed: vec![fd.removed_atom],
                                sibling_hashes: vec![temp_sibs],
                                max_broken,
                                tree_depth: (step + 1) as i32,
                                score,
                                form: stats.form,
                                base_mass: stats.base_mass,
                                frag_hs: stats.frag_hs,
                                max_remove_hs: stats.max_remove_hs,
                                max_add_hs: stats.max_add_hs,
                            };
                            index.insert(fd.new_hash.clone(), entries.len());
                            entries.push(e);
                            new_fragments.push(fd.new_hash);
                        }
                    }
                }
            }
            current_fragments = new_fragments;
            new_fragments = Vec::new();
        }
        entries
    }
}

fn vec_to_formula(counts: &[i64; 18]) -> String {
    let mut s = String::new();
    for i in 0..18 {
        if counts[i] > 0 {
            s.push_str(VALID_ELEMENTS[i]);
            if counts[i] > 1 {
                s.push_str(&counts[i].to_string());
            }
        }
    }
    s
}

fn bits_to_py_int(py: Python<'_>, bits: &Bits, natoms: usize) -> PyResult<PyObject> {
    if bits.w.len() <= 2 {
        let mut v: u128 = 0;
        for (i, &w) in bits.w.iter().enumerate() {
            v |= (w as u128) << (64 * i);
        }
        Ok(v.into_py(py))
    } else {
        let nbytes = (natoms + 7) / 8;
        let mut bytes = Vec::with_capacity(bits.w.len() * 8);
        for w in bits.w.iter() {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes.truncate(nbytes);
        let int_ty = py.import_bound("builtins")?.getattr("int")?;
        let obj = int_ty.call_method1("from_bytes", (PyBytes::new_bound(py, &bytes), "little"))?;
        Ok(obj.unbind())
    }
}

fn entry_to_final_dict<'py>(
    py: Python<'py>,
    e: &Entry,
    natoms: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("frag", bits_to_py_int(py, &e.frag, natoms)?)?;
    d.set_item("id", e.id)?;
    d.set_item("sibling_hashes", e.sibling_hashes.clone())?;
    d.set_item("parents", e.parents.clone())?;
    d.set_item("parent_hashes", e.parent_hashes.clone())?;
    d.set_item("parent_ind_removed", e.parent_ind_removed.clone())?;
    d.set_item("max_broken", e.max_broken)?;
    d.set_item("tree_depth", e.tree_depth)?;
    d.set_item("score", e.score)?;
    d.set_item("form", e.form.clone())?;
    d.set_item("base_mass", e.base_mass)?;
    d.set_item("frag_hs", e.frag_hs)?;
    d.set_item("max_remove_hs", e.max_remove_hs)?;
    d.set_item("max_add_hs", e.max_add_hs)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (natoms, atom_symbols, atom_hs, atom_weights_h, total_hs, bonded_atoms, bonded_types, bond_a, bond_b, bond_types, max_broken_bonds, max_tree_depth, as_dict=false))]
#[allow(clippy::too_many_arguments)]
fn enumerate_fragments(
    py: Python<'_>,
    natoms: usize,
    atom_symbols: Vec<String>,
    atom_hs: Vec<i64>,
    atom_weights_h: Vec<f64>,
    total_hs: i64,
    bonded_atoms: Vec<Vec<usize>>,
    bonded_types: Vec<Vec<i32>>,
    bond_a: Vec<usize>,
    bond_b: Vec<usize>,
    bond_types: Vec<i32>,
    max_broken_bonds: i32,
    max_tree_depth: i32,
    as_dict: bool,
) -> PyResult<PyObject> {
    let mut eng = Engine::new(
        natoms,
        &atom_symbols,
        &atom_hs,
        &atom_weights_h,
        total_hs,
        &bonded_atoms,
        &bonded_types,
        &bond_a,
        &bond_b,
        &bond_types,
        max_broken_bonds as i64,
        max_tree_depth as i64,
    );
    let entries = eng.generate();

    if as_dict {
        let out = PyDict::new_bound(py);
        for e in &entries {
            out.set_item(&e.hash, entry_to_final_dict(py, e, natoms)?)?;
        }
        return Ok(out.into_any().unbind());
    }

    let out = PyList::empty_bound(py);
    for e in entries {
        let d = PyDict::new_bound(py);
        d.set_item("hash", e.hash)?;
        d.set_item("frag", e.frag.to_hex())?;
        d.set_item("id", e.id)?;
        d.set_item("parents", e.parents)?;
        d.set_item("parent_hashes", e.parent_hashes)?;
        d.set_item("parent_ind_removed", e.parent_ind_removed)?;
        d.set_item("sibling_hashes", e.sibling_hashes)?;
        d.set_item("max_broken", e.max_broken)?;
        d.set_item("tree_depth", e.tree_depth)?;
        d.set_item("score", e.score)?;
        d.set_item("form", e.form)?;
        d.set_item("base_mass", e.base_mass)?;
        d.set_item("frag_hs", e.frag_hs)?;
        d.set_item("max_remove_hs", e.max_remove_hs)?;
        d.set_item("max_add_hs", e.max_add_hs)?;
        out.append(d)?;
    }
    Ok(out.into_any().unbind())
}

/// Cached expansion of ``FragmentEngine.frag_to_entry`` into the five parallel
/// columns returned by ``get_frag_masses``.
///
/// The expansion never changes for a given engine, so it is computed once when
/// the table is built.  ``get_frag_masses`` only has to materialize the Python
/// lists / numpy arrays.
#[pyclass]
struct MassTable {
    hashes: Vec<Py<PyString>>,
    frags: Vec<Py<PyAny>>,
    flat_entry: Vec<u32>,
    flat_shift: Vec<i64>,
    flat_mass: Vec<f64>,
    flat_score: Vec<i64>,
}

#[pymethods]
impl MassTable {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        hashes: Vec<Py<PyString>>,
        frags: Vec<Py<PyAny>>,
        base_mass: Vec<f64>,
        scores: Vec<i64>,
        max_remove: Vec<i32>,
        max_add: Vec<i32>,
        shift_buckets: Vec<i64>,
        shift_inds: Vec<i64>,
        shift_masses: Vec<f64>,
    ) -> PyResult<Self> {
        let n = hashes.len();
        if frags.len() != n
            || base_mass.len() != n
            || scores.len() != n
            || max_remove.len() != n
            || max_add.len() != n
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "MassTable: column lengths differ",
            ));
        }
        if shift_inds.len() != shift_buckets.len() || shift_masses.len() != shift_buckets.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "MassTable: shift arrays differ in length",
            ));
        }

        let mut flat_entry: Vec<u32> = Vec::new();
        let mut flat_shift: Vec<i64> = Vec::new();
        let mut flat_mass: Vec<f64> = Vec::new();
        let mut flat_score: Vec<i64> = Vec::new();
        for e in 0..n {
            for s in 0..shift_buckets.len() {
                let num_shift = shift_buckets[s];
                if num_shift >= -(max_remove[e] as i64) && num_shift <= max_add[e] as i64 {
                    flat_entry.push(e as u32);
                    flat_shift.push(shift_inds[s]);
                    flat_mass.push(base_mass[e] + shift_masses[s]);
                    flat_score.push(scores[e]);
                }
            }
        }

        Ok(MassTable {
            hashes,
            frags,
            flat_entry,
            flat_shift,
            flat_mass,
            flat_score,
        })
    }

    fn __len__(&self) -> usize {
        self.flat_entry.len()
    }

    /// Same five columns, in the same order, as
    /// ``FragmentEngine.get_frag_masses``.  Hashes / fragment ints are returned
    /// as Python lists (the caller makes the numpy arrays, matching the
    /// reference dtype selection); the rest are numpy arrays.
    fn get_frag_masses<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        Bound<'py, PyList>,
        Bound<'py, PyList>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<i64>>,
    )> {
        let hl = PyList::empty_bound(py);
        let fl = PyList::empty_bound(py);
        for &e in &self.flat_entry {
            hl.append(self.hashes[e as usize].clone_ref(py))?;
            fl.append(self.frags[e as usize].clone_ref(py))?;
        }
        Ok((
            hl,
            fl,
            PyArray1::from_vec_bound(py, self.flat_shift.clone()),
            PyArray1::from_vec_bound(py, self.flat_mass.clone()),
            PyArray1::from_vec_bound(py, self.flat_score.clone()),
        ))
    }
}

/// Streaming equivalent of the numpy ppm block in ``run_magma.py``.
///
/// ``masses`` and ``scores`` are the *score-sorted* arrays (i.e. after
/// ``np.argsort``), so candidate indices are already in the same ascending
/// order that ``np.argwhere(is_min)`` would produce.  Returns
/// ``(min_ppms, [candidate_indices_per_peak, ...])``; an unassigned peak has an
/// empty index array.
#[pyfunction]
fn ppm_match<'py>(
    py: Python<'py>,
    masses: PyReadonlyArray1<'py, f64>,
    scores: PyReadonlyArray1<'py, i64>,
    adjusted_m: PyReadonlyArray1<'py, f64>,
    adjusted_e_m: PyReadonlyArray1<'py, f64>,
    ppm_diff: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyList>)> {
    let masses = masses.as_slice()?;
    let scores = scores.as_slice()?;
    let adjusted_m = adjusted_m.as_slice()?;
    let adjusted_e_m = adjusted_e_m.as_slice()?;
    if adjusted_m.len() != adjusted_e_m.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "ppm_match: adjusted_m / adjusted_e_m differ in length",
        ));
    }

    let n = masses.len();
    let mut min_ppms: Vec<f64> = Vec::with_capacity(adjusted_m.len());
    let out = PyList::empty_bound(py);
    let mut diffs: Vec<f64> = vec![0.0; n];
    for i in 0..adjusted_m.len() {
        let am = adjusted_m[i];
        let aem = adjusted_e_m[i];
        let mut best = f64::INFINITY;
        for j in 0..n {
            let m = masses[j];
            let d1 = (m - am).abs() / m * 1e6;
            let d2 = (m - aem).abs() / m * 1e6;
            let d = if d1 < d2 { d1 } else { d2 };
            diffs[j] = d;
            if d < best {
                best = d;
            }
        }
        min_ppms.push(best);

        if best < ppm_diff {
            let mut min_score = i64::MAX;
            for j in 0..n {
                if diffs[j] == best && scores[j] < min_score {
                    min_score = scores[j];
                }
            }
            let mut cand: Vec<i64> = Vec::new();
            for j in 0..n {
                if diffs[j] == best && scores[j] == min_score {
                    cand.push(j as i64);
                }
            }
            out.append(PyArray1::from_vec_bound(py, cand))?;
        } else {
            out.append(PyArray1::from_vec_bound(py, Vec::<i64>::new()))?;
        }
    }
    Ok((PyArray1::from_vec_bound(py, min_ppms), out))
}

#[pyfunction]
fn debug_hash_label(s: &str) -> String {
    hash_label(s)
}

#[pyfunction]
fn debug_graph_hash(full_hashes: Vec<String>) -> String {
    get_graph_hash(&full_hashes)
}

#[pyfunction]
fn debug_set_order(adds: Vec<usize>) -> Vec<usize> {
    cpython_set_order(&adds)
}

#[pymodule]
fn magma_fast(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MassTable>()?;
    m.add_function(wrap_pyfunction!(enumerate_fragments, m)?)?;
    m.add_function(wrap_pyfunction!(ppm_match, m)?)?;
    m.add_function(wrap_pyfunction!(debug_hash_label, m)?)?;
    m.add_function(wrap_pyfunction!(debug_graph_hash, m)?)?;
    m.add_function(wrap_pyfunction!(debug_set_order, m)?)?;
    Ok(())
}
