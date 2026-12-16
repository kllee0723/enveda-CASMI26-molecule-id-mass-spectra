# casmi26-midx2-massbankharmonized — MassBank reference spectra, rebuilt from public MassBank releases

`casmi-2026-spectral-library-massbankharmonized/spectra.parquet`: 139,744 MassBank records (one row per spectrum, peaks as mz / intensity
lists, record metadata and licence). It is an independent **rebuild** of samartalwar/casmi-2026-spectral-library-massbankharmonized
(used by the CASMI 2026 "midx" pipeline's external-library stage), made from the public MassBank-data releases with the code in `rebuild/`.
The rebuilt table equals the original in all 139,744 rows and 24 columns, including every peak list and the row order
(`rebuild/REPORT.md`, `rebuild/validation.json`).

## Sources
- MassBank-data release 2026.03 (MassBank-data-2026.03.zip, sha256 12c6a922929f9bf2484c46586b6101512a415e44680558883b0630c6e47905fb) and 2026.11 (sha256 4e755a67608d86a5be13ade32da4d388da8c1380ee5f53556777bb8d6639766b),
  https://github.com/MassBank/MassBank-data/releases — MassBank consortium (MassBank Europe / NFDI4Chem), doi:10.5281/zenodo.3378723.
  The original table matches a development snapshot between the two releases; the rebuild takes each record from the release that
  reproduces it and uses `rebuild/target_order.txt` (accession list = the original's membership and order).

## Transformation (rebuild/build_massbank.py)
Record fields are copied as described in REPORT.md (accession, names, formula, exact mass, precursor m/z / type, ion mode, MS type,
instrument, collision energy, resolution, retention time, licence, authors, publication, copyright); SMILES / InChIKey re-encoded with RDKit;
peaks are the record's PK$PEAK m/z and intensity, unchanged.

## Licence
Every row keeps its MassBank record licence in the `license` column (CC BY 49,317; CC BY-NC-SA 32,754; CC BY-SA 21,630; dl-de/by-2-0 20,658;
CC BY-NC 8,434; CC0 6,951) together with authors / copyright / publication. Those per-record terms apply; NonCommercial records are used under
the competition's ruling that NC licences are allowed. Cite MassBank (Horai et al., J Mass Spectrom 2010) and the record authors.
