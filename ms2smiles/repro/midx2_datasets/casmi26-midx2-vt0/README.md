# casmi26-midx2-vt0 — the virtual natural-product tier (vt0) of the CASMI 2026 midx pipeline, with our reproduction record

`casmi26-vt0/` holds the seven files of ishankarnick/casmi26-vt0 unchanged (47,702,392 one-step derivative structures of the candidate
pool: SMILES, masses, parents, transforms, PubChem flags). They are produced by ishankarnick/casmi26-vt-training-code (MIT, steps 1–4,
from the public candidate pool, PubChem CIDs and the transform list; no spectra, no NIST data).

## Our reproduction (2026-12-11/12)
We reran steps 1–4 of that code: 47,954,533 merged rows and 47,702,392 rows after removing pool structures, both equal to the author's
README; the SMILES set is identical; parent / transform / PubChem columns are 100 % equal; 1.1 % of the mass-sorted positions differ only
in which of several equivalent routes is kept, which the author documents as order-dependent (`rebuild/vt0_compare.txt`). We read the host's
forum reply (762314) as accepting a "reasonable delta"; on that reading (not confirmed for this package) the published files are reproducible, and are kept byte-identical here so that the row-aligned
companion arrays (vt_lp_*, vt_pid) stay valid.

Licence: MIT (code and derived tables, © 2026 Ishan Karnick; `rebuild/LICENSE-vt-training-code`). Credit: Ishan Karnick.
