# Inference feasibility triage

Status of every `core_solver` in `data/resources.json` plus selected structure-producing pipeline
modules with respect to a runnable wrapper under `inference/`. "Feasible" means public code and
weights, a usable license, and an inference entry point; it says nothing about quality. Checked
2026-10-04 by reading each repository, its weights location, and its inference code; updated
2026-10-16 after the catalog refresh and a duplicate search across open/closed issues, pull
requests, and existing wrappers; updated 2026-10-23 after the Gan Jiang v0.1.0 release.
The blocked set and duplicate search were rechecked on 2026-10-30; no blocker changed. Updated
2026-11-06 after Bragglite released weights and issue #15 was opened for a single-phase wrapper;
updated 2026-11-13 after EXPO entered the catalog and Bragglite draft implementation PR #16
opened. Updated 2026-11-20 after XCAPE entered the catalog and issue #19 was opened, XRDiff's
paper-linked code became public, and the molecular-crystal PXRD Space Group Predictor was cataloged.
Updated again 2026-11-20 when the single-phase Bragglite wrapper (PR #16) was merged. Updated 2026-11-27 after XRDiff released its datasets on Zenodo; it remains blocked on the missing checkpoint. The blocked set and duplicate search were rechecked on 2026-12-04; no blocker changed. Updated 2026-12-11 after PRISM entered the catalog without public code or weights. Updated 2026-12-18 after PRISM released its code and weights and issue #24 was opened; the other blockers were rechecked and none changed. Updated 2026-12-25 after DiffraCSP entered the catalog with public code and weights and issue #26 was opened; the other blockers were rechecked and none changed.

## Wrapped (status in each manifest: verified, reproduced, or limited)

| Model | Directory |
|-------|-----------|
| CrystaLLM-π | `crystallm_pi/` |
| deCIFer | `decifer/` |
| Uni-3DAR | `uni3dar/` |
| Crystalyze | `crystalyze/` |
| DiffractGPT | `diffractgpt/` |
| PXRDnet | `pxrdnet/` |
| XRDSol | `xrdsol/` |
| Ab-PXRD-Solver | `ab_pxrd_solver/` |

Scope: general inorganic materials. Models specialized to one material class are recorded under
"Out of focus".
| Bragglite (single phase: known composition, element set) | `bragglite/` |

## Referenced, not wrapped here

| Model | Where to run it |
|-------|-----------------|
| AlphaDiffract (crystal system, space group, lattice) | Maintained by its authors: [OpenAlphaDiffract](https://github.com/AdvancedPhotonSource/OpenAlphaDiffract) (training, simulation, and a FastAPI inference app), weights and [`example_inference.py`](https://huggingface.co/linked-liszt/OpenAlphaDiffract/blob/main/example_inference.py) on [Hugging Face](https://huggingface.co/linked-liszt/OpenAlphaDiffract), and a [live demo](https://huggingface.co/spaces/linked-liszt/OpenAlphaDiffract-UI). |
| XDecomposer (multiphase decomposition and phase retrieval) | Maintained by its authors: [paper-linked source, checkpoints, and MP500 database](https://github.com/Licht0812/XDecomposer), plus the Gan Jiang team's [notebook, FastAPI service, and local browser app](https://github.com/DeltaGanjiang/XDecomposer). |
| Gan Jiang (agent-orchestrated identification and refinement) | Maintained by its authors as a [v0.1.0 desktop client](https://ganjiang.yangtzeailab.com/) with an [online manual](https://ganjiang.asia/booklet/index.html). The installers are public, but the client uses a closed, account- and credit-metered backend; complete agent source and model weights are not public, so an independent repository wrapper would neither reproduce nor replace the maintained service. |
| EXPO (classical structure solution and Rietveld refinement) | Maintained by its authors as the current [EXPO 2.3.15 application](https://iccnr-xtal.github.io/expo-docs/download.html), with Windows, Apple-silicon macOS, Ubuntu, source, and Docker distributions plus command-line, no-GUI, automatic-run, and MPI modes. The official application is the runnable interface, so a second repository wrapper would duplicate it. Noncommercial use is free; commercial use requires a paid license. The [documentation](https://github.com/iccnr-xtal/expo-docs) moved to the iccnr-xtal organization on 2026-11-18. |

## Ready for wrapper

| Model | Status |
|-------|--------|
| XCAPE | MIT [v0.1.0 source](https://github.com/yslim1/XCAPE) with a command-line entry point, using the public MIT SevenNet package and its pretrained `7net-omni` potential. [Issue #19](https://github.com/xyin-anl/awesome_pxrd2xtal_generation/issues/19) records the open points: XCAPE reads its reference only from an ICDD PDF XML card or a CIF and needs the known cell, space group, and Z, so a wrapper must define a user-pattern input path that does not leak reference coordinates; the SevenNet checkpoint's size, checksum, and license and the inference hardware are not yet established. |
| PRISM | MIT [source](https://github.com/WENDI-CAI/PRISM) (commit `da2f3f8`) with a command-line solver and Python API, and MIT [checkpoints](https://huggingface.co/cWendi/PRISM) with SHA-256 sums, released 2026-12-16. [Issue #24](https://github.com/xyin-anl/awesome_pxrd2xtal_generation/issues/24) records the open points: chemistry enters as SMILES (molecular solids) or a formula (inorganic solids), so the shared composition benchmark covers only the formula path; the authors ran one A800-80GB GPU per target, and memory and runtime on the 24 GB test GPU are not yet measured. |
| DiffraCSP | MIT [source](https://github.com/Licht0812/DiffraCSP) (commit `6766ec8`) with a command-line inference entry point, and seven public checkpoints in its [`inference-weights`](https://github.com/Licht0812/DiffraCSP/releases/tag/inference-weights) release (exact-count and element-set structure models for MP-20 and PXRD-Bench). [Issue #26](https://github.com/xyin-anl/awesome_pxrd2xtal_generation/issues/26) records the open points: there is no wavelength input and the model is trained only on single-line averaged Cu Kα simulations, so measured patterns need conversion; no example pattern ships with the repository; and memory and runtime on the 24 GB test GPU are not yet measured. |

## Later scope

| Model | Status |
|-------|--------|
| Bragglite two-phase pipeline | The single-phase modes are wrapped in `bragglite/`. The two-phase pipeline (`src/two_phase` at the pinned commit) adds XDecomposer phase decomposition, which needs XDecomposer's official V_0.0.1 source, weights, and dependencies, the mixture artifacts under `data/two_phase`, MP-20 reference caches, and predicted-phase caches. Its Bragglite and XDecomposer checkpoints ship in the same Zenodo archive (`checkpoints/two_phase/`, `dependencies/`). Left for a separate wrapper ([issue #15](https://github.com/xyin-anl/awesome_pxrd2xtal_generation/issues/15)). |

## Out of focus

| Model | Reason |
|-------|--------|
| CrySTARNet | Trained on six structure families (perovskites, spinels, ...); weights on Zenodo 17896706. |
| XtalNet | MOF-specific (hMOF); weights on Zenodo 13629658. |
| Xrd2Mof | MOF-specific; weights in the repository. |
| PXRD Space Group Predictor | Molecular crystals only (PXRD plus SMILES); the public classifier checkpoint's license is pending, and full runs need BOMLIP-CSP and the academic-use MACE-OFF23-small potential. |

## Blocked

| Model | Reason |
|-------|--------|
| RealPXRD-Solver | Training and sampling code only; no released checkpoint. |
| PXRDGen | Code and weights only inside a CodeOcean capsule. |
| XRDiff | Paper-linked MIT [training and evaluation code](https://github.com/learningmatter-mit/XRDiff) and, since 2026-11-26, its CC BY 4.0 [training and RRUFF evaluation splits](https://doi.org/10.5281/zenodo.24571197) are public, but no trained checkpoint is released, so a wrapper would have to train the model first (checked 2026-12-11). |
| AGAPI-XRD | Agent/web service; its reproducibility repository (atomgptlab/agapixrd) has no license, needs an AGAPI key and external databases, and ships no standalone model. |
| CrystalNet (deep-crystallography) | No license; no released weights found. |
| PXtal | No public code, pretrained encoders, or prepared paired datasets were found on 2026-12-11. |
