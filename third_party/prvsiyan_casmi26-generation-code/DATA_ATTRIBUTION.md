# Data attribution and license scope

## Code in this release

The source scripts and documentation in this code dataset are offered under Apache License 2.0; see `LICENSE`. This does not relicense the input data or the existing Kaggle assets.

## ChEBI

ChEBI data is available under Creative Commons Attribution 4.0 International (CC BY 4.0), according to [EMBL-EBI's ChEBI licensing page](https://www.ebi.ac.uk/chebi/about/). The exact ChEBI source release used to build the combined CASMI V1 bank is not retained.

Suggested attribution: “ChEBI, EMBL-EBI, https://www.ebi.ac.uk/chebi/; source release not identified in the retained V1 build record.” For publication, also cite Malik et al., “ChEBI: re-engineered for a sustainable future,” Nucleic Acids Research (2025), as listed by ChEBI.

## LIPID MAPS

LIPID MAPS database content is licensed under CC BY 4.0, according to its [Terms of Use](https://www.lipidmaps.org/terms-of-use). Use its [citation guidance](https://lipidmaps.org/how-to-link); the exact source release used in the combined CASMI V1 bank is not retained.

Suggested attribution: “LIPID MAPS Structure Database (LMSD), https://www.lipidmaps.org/; source release not identified in the retained V1 build record.” LIPID MAPS recommends citing Conroy et al., “LIPID MAPS: update to databases and tools for the lipidomics community,” Nucleic Acids Research (2024), DOI 10.1093/nar/gkad896.

## Existing CASMI assets

As observed on 2026-11-01, the Kaggle cards for `chebi-lipidmaps-casmi26` V1, `casmi26-fp-models-v2` V1, and `casmi26-ranker-features` V6 each declare CC-BY-NC-SA-4.0. Their dataset files are not included here. A direct permission for a particular user does not change the public cards or grant rights to any upstream material beyond the rights held by the licensor.

The FP model's historical training input versions and the ranker cache lineage are incomplete. Review those source-specific limits before treating the assets as eligible for any use that must support commercial redistribution. The competition host's licensing statement is available in [discussion 741359](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741359); the training-source clarification requested by the user is [discussion 748882](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/748882).

## Competition and other inputs

The scripts may read competition training data and separate candidate/fingerprint datasets when run by a user. No such data is packaged here. The exact historical versions of some inputs were not recorded; a current version must not be presented as the historical one. The September 2026 COCONUT input referenced by the preparation code has no retained input hash in this package.
