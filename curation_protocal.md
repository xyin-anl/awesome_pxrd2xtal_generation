# Curation Protocol

This file records how the repository content was generated, checked, and updated. The repository intentionally uses the filename `curation_protocal.md` to match the existing historical file name.

Inference wrappers follow a separate procedure, [`inference/AGENTS.md`](inference/AGENTS.md) (feasibility, upstream fidelity, benchmark, independent review, reruns after shared-code changes, statuses, and machine safety); each inference pass is logged here like a catalog refresh.

## Historical curation record

1. **OpenAI Deep Research — Jun 8 2025**  
   Generated the initial report and README. Resources were highly relevant, but some gaps were identified. [Full conversation →](https://chatgpt.com/share/68461d44-2e8c-8005-a54f-e4fc7e3e462c)

2. **Anthropic Deep Research — Jun 8 2025**  
   Generated another version of the initial report and README, then refined the output to focus on PXRD-specific models. [Final output →](https://claude.ai/public/artifacts/c47e47fb-55e8-4329-bf47-f602c281517f)

3. **OpenAI O1 Pro — Jun 8 2025**  
   Merged both reports using advanced reasoning. Strategy documented in [this blog post](https://xiangyu-yin.com/content/post_deep_research.html). [Full conversation →](https://chatgpt.com/share/68462b6d-c924-8005-b27b-9315ee87796b)

4. **OpenAI O3 + Web Search — Jun 8 2025**  
   Checked and corrected information and links. Reorganized and simplified tables. [Full conversation →](https://chatgpt.com/share/68462cb8-f7b4-8005-96e9-8b3d255a144f)

5. **OpenAI Deep Research — Jun 8 2025**  
   Performed information verification and missing-information retrieval. [Full conversation →](https://chatgpt.com/share/68467093-dae0-8005-9afc-a0c40f0eb412)

6. **Manual Edit — Jun 2025**  
   Manual verification, correction, and reorganization of content.

## 2026 targeted update pass

7. **OpenAI Deep Research App — May 2026**  
   A new Deep Research pass was run against the public web and the GitHub repository `xyin-anl/awesome_pxrd2xtal_generation`. The pass confirmed that the existing README already covered many of the major 2023–2025 PXRD-to-structure generation models, but it did not surface many new datasets, metrics, or related modules.

8. **GPT-5.5 Pro targeted web pass — May 9 2026**  
   A follow-up search pass focused specifically on addable 2025–2026 information: new full-structure solvers, experimental datasets, benchmark corpora, auxiliary PXRD ML models, search-match systems, phase-decomposition models, refinement models, simulation tools, and evaluation metrics.

9. **Codex web verification pass — May 2026**
   Verified README claims, metrics, repository-local links, and external resource links using web search and source pages. Corrected stale or broken links and adjusted unsupported or outdated dataset sizes, benchmark descriptions, and author-reported metrics.

10. **Manual Edit — May 2026**
   Manual verification, correction, and reorganization of content.

## July 18 2026 competitive refresh

11. **Codex primary-source verification pass — Jul 18 2026**
    Compared this board with `Bin-Cao/awesome-xrd2crystal`, searched primary publication and repository sources for newer full-structure solvers, and added three verified 2026 resources: **Xrd2Mof**, **Ab-PXRD-Solver**, and **XRDiff**. The pass also added a task-oriented entry point, documented a contribution workflow, and preserved explicit caveats around author-reported metrics and missing artifacts.

The three additions were verified against their primary sources:

- **Xrd2Mof** — https://pubs.acs.org/doi/10.1021/jacs.5c16416 and https://github.com/PKUsam2023/Xrd2Mof
- **Ab-PXRD-Solver** — https://arxiv.org/abs/2605.24594 and https://github.com/MaterSim/Ab-PXRD-Solver
- **XRDiff** — https://arxiv.org/abs/2606.14003; public code/data were not found during this pass

The competitor comparison informed presentation and process improvements, but factual entries were independently verified from the original paper, code, and data sources rather than copied from another curated list.

You can see the [full conversation here →](https://chatgpt.com/share/69ff8242-0554-83ea-8c9d-595209e41636)

## July 27 2026 biweekly refresh

12. **Codex primary-source and artifact audit — Jul 27 2026**
    Searched for work released after the July 18 catalog cutoff, compared the current catalog with `Bin-Cao/awesome-xrd2crystal` for discovery, and independently checked candidate claims against publisher, arXiv, official repository, PyPI, and Hugging Face pages. The pass also tested every catalogued external paper, artifact, dataset, and utility link for availability.

Material changes:

- Added **CrystaLLM-π** as a core solver after its maintained repository received post-cutoff updates. The entry records its requirement for pre-picked PXRD peaks and composition/unit-cell stoichiometry rather than implying raw-pattern-only inference. Sources: https://arxiv.org/abs/2511.21299, https://github.com/C-Bone-UCL/CrystaLLM-pi, https://huggingface.co/c-bone/CrystaLLM-pi_Mattergen-XRD, and https://huggingface.co/c-bone/CrystaLLM-pi_Chili100K-XRD.
- Added the missing official **XtalNet** code repository and corrected the method and hMOF-100/hMOF-400 top-10 results. Sources: https://arxiv.org/abs/2401.03862 and https://github.com/dptech-corp/XtalNet.
- Replaced the stale **XRD-Rust** 4–6× summary with the paper's serial-SIMD and eight-thread benchmark results, and added the paper link. Sources: https://arxiv.org/abs/2602.11709, https://github.com/bracerino/xrd-rust, and https://pypi.org/project/xrd-rust/.
- Rechecked **XRDiff**, **XCCP**, and **PhaseDifformer**. Their paper and existing data links remained available, but no official public code/data release was found for XRDiff or PhaseDifformer and no official public code release was found for XCCP.

No post-cutoff arXiv submission or newly created GitHub repository meeting the catalog scope was found. **GraPhAI** and **CrystalX** were reviewed but excluded because their inputs are reflection-level or single-crystal diffraction data rather than PXRD patterns. The competitor board's stale `C-Bone-UCL/CrystaLLM-2.0` and `usnistgov/diffractgpt` links were not imported; current official resources were verified independently.

Representative discovery queries included:

- `site:arxiv.org/abs/2607 "powder X-ray diffraction" crystal structure`
- `site:arxiv.org/abs/2607 PXRD materials machine learning`
- `PXRD crystal created:>=2026-07-18`
- `"powder X-ray diffraction" crystal created:>=2026-07-18`
- `site:github.com "XRDiff" "Powder X-Ray Diffraction"`
- `site:github.com "PhaseDifformer"`
- `site:github.com "XCCP" powder XRD contrastive`

## August 10 2026 biweekly refresh

13. **Codex primary-source and artifact audit — Aug 10 2026**
    Updated local `main` to include the merged July 27 refresh, queried the official arXiv API and GitHub repository index, searched publisher/project pages, and checked `Bin-Cao/awesome-xrd2crystal` for discovery. The competing board had no commit after July 14, so it supplied no post-cutoff candidate. All 65 pre-existing external catalog URLs were rechecked; available links resolved, while publisher and Code Ocean anti-bot responses were treated as inconclusive rather than broken. Only entries whose claims or artifact availability were directly reverified received a new `verified_at` date.

Material changes:

- Added **AGAPI-XRD** as a core solver. It combines DiffractGPT, JARVIS-DFT/COD pattern matching, optional ALIGNN-FF relaxation, and automated GSAS-II/BGMN Rietveld refinement. The catalog distinguishes candidate/lattice-parameter return rates from structural correctness: the paper reports a candidate for 93.8% and valid lattice parameters for 79.7% of 276 RRUFF minerals, while only 229 of 1,000 Alexandria structures matched under `StructureMatcher` in the no-refinement run. Sources: https://arxiv.org/abs/2607.08890, https://github.com/crhysc/agapi_xrd_paper, and https://atomgpt.org/xrd. The paper-linked `atomgptlab/agapi_xrd_paper` URL returned 404; the available first-author repository is linked instead.
- Added **XMatcher** as a pipeline module after its official repository received a post-cutoff update. It is a local, evidence-oriented search-match system with bounded global-angle correction, one-to-one peak assignment, and AutoMix multiphase fitting. The catalog preserves the authors' warning that AutoMix outputs are diffraction-evidence contributions, not quantitative phase fractions. Sources: https://arxiv.org/abs/2607.17162, https://github.com/Asterbin/Asterbin-XMatcher, and https://doi.org/10.6084/m9.figshare.32812985.
- Added the **invariant lattice-bispectrum predictor** as a pipeline module. The preprint predicts an E(3)-invariant reciprocal-lattice descriptor from PXRD and inverts it to lattice vectors; on MP-20, the fixed-architecture comparison reports length MAPE decreasing from 11.18% to 2.44% and angle MAPE from 12.74% to 3.07%. Source: https://arxiv.org/abs/2607.21829. The paper says code/data will be released on publication, but its named GitHub URL returned 404 during this pass.
- Added **XRDStudio** as a utility after its August 2026 release. It is a single-file browser simulator and pattern-comparison tool with CIF import; the entry explicitly notes that it is not a refinement program and omits texture, absorption, and size/strain broadening. Source: https://github.com/shirishchandrakar/XRDStudio.
- Corrected **PhaseDifformer** by adding its official source repository and reverified the paper/repository match. Sources: https://www.nature.com/articles/s41524-026-02087-w and https://github.com/quantumbeam/PhaseDifformer.
- Rechecked **XRDiff** and **XCCP** paper/artifact availability. No official public code/data release was found for XRDiff, and no official public code release was found for XCCP as of Aug 10 2026.
- Corrected the README's stale displayed update date, which had remained at July 18 even though the canonical catalog had advanced to July 27.

Candidates reviewed but not added:

- **ED-CSP** (arXiv:2608.06448) uses electron-diffraction detector-plane spots rather than powder X-ray diffraction, so it is outside this catalog even though it benchmarks against PXRDGen.
- **XRD Fitting Toolkit** (`liuchzzyy/XRD-toolkit`) is a repository-only Windows-oriented GSAS-II wrapper with a hard-coded WC/W2C acceptance recipe and no independent validation; its general refinement capability overlaps the existing GSAS-II entry.
- **x_ray-diffraction-pattern-of-SnS2-crystal-structure** is a one-material analysis notebook rather than a reusable PXRD-to-structure resource.

Representative discovery queries included:

- official arXiv API queries for `all:"powder X-ray diffraction"` and `all:PXRD`, sorted by submission date;
- `site:arxiv.org/abs/2608 PXRD crystal structure`;
- `site:arxiv.org/abs/2608 "powder X-ray diffraction" machine learning crystal`;
- `PXRD crystal created:>=2026-07-27`;
- `"powder X-ray diffraction" crystal created:>=2026-07-27`;
- `XRD crystal structure created:>=2026-07-27`;
- exact GitHub searches for `XRDiff`, `PhaseDifformer`, `XCCP`, `PowderXRD_Project`, `XMatcher`, and `AGAPI-XRD`.

## August 24 2026 biweekly refresh

14. **Codex primary-source and artifact audit — Aug 24 2026**
    Updated local `main`, searched the official arXiv API over the Aug 10–24 interval, queried the official GitHub repository index, searched publisher/project pages, and compared the full canonical README from `Bin-Cao/awesome-xrd2crystal`. The competing board had no commit after Aug 10 and did not list the candidates below. The only newly submitted/released paper-backed resource found after the catalog cutoff was **PowderLine**; a broader cross-reference audit also exposed six material omissions from earlier 2025–2026 releases.

Material changes:

- Added **PowderLine** as a utility. It expresses Rietveld or single-peak analyses as versioned declarative JSON recipes, executes them through refinement engines, and returns structured results. Its advertised Read the Docs site returned 404, so the catalog links the source repository, which includes local documentation, instead. Sources: https://arxiv.org/abs/2608.17009 and https://github.com/NSLS2/PowderLine.
- Added **CrySTARNet** as a core solver because its official repository and Zenodo record provide runnable code, model checkpoints, and data for PXRD/composition-conditioned structure generation with optional TEM conditioning. No paper or preprint was found, so its >85% top-10 claim is explicitly labeled as repository/Zenodo-reported rather than peer-reviewed. Sources: https://github.com/PKUsam2023/CrySTARNet and https://doi.org/10.5281/zenodo.17896706.
- Added **AIdex-R2** as a pipeline module for joint extinction-group and unit-cell indexing from low-angle reflections. The paper reports ~98.5% top-5 extinction-group accuracy, ~1.44% cell-parameter MAPE, and >90% indexing success under its strongest combined perturbation benchmark. Public code, weights, and benchmark data were not found. Source: https://pubs.acs.org/doi/10.1021/acs.jcim.6c01362.
- Added **MatDiffract** as a pipeline module for vector-retrieval phase identification, Rietveld refinement, and phase quantification. The public service was available, but source code and downloadable benchmark artifacts were not found. Sources: https://arxiv.org/abs/2607.20880 and https://matdiffract.nhepsdc.cn/.
- Added **RADAR-PD** as a pipeline module for X-ray and neutron phase identification using mismatch-tolerant neural screening, lattice nudging, and GSAS-II verification. Sources: https://arxiv.org/abs/2605.12478, https://github.com/LalitYadav07/Impurity_detection_GSAS_ver6, and https://huggingface.co/spaces/Lalityadav07/phase_detection.
- Added **Dara** as a pipeline module for multiple-hypothesis phase identification using peak-matching-pruned tree search and BGMN refinement. The catalog notes that its open package still needs the external refinement engine and a user-supplied structure database. Sources: https://pubs.acs.org/doi/10.1021/acs.chemmater.5c02820 and https://github.com/CederGroupHub/dara.
- Added the **Automated Interpretation Framework (AIF)** as a pipeline module for probabilistic ranking and trust assessment of competing phase interpretations. Its code is public, but the repository declares no license and the workflow depends on Dara, an ICSD-backed database, and CBORG/OpenAI-compatible model access. Sources: https://advanced.onlinelibrary.wiley.com/doi/10.1002/advs.76450, https://github.com/hackingmaterials/AIF, and https://doi.org/10.5281/zenodo.21141588.
- Rechecked **XRDiff**, the **invariant lattice-bispectrum predictor**, **XMatcher**, and **XCCP**. Their existing paper/artifact links remained available; no public XRDiff code/data, lattice-bispectrum implementation, or XCCP code release was found.
- Rechecked all 74 unique pre-existing external URLs. No link returned 404 or a transport error. Publisher and Code Ocean 403 responses were treated as anti-bot/inconclusive rather than broken because the corresponding primary pages were independently discoverable.

Candidates reviewed but not added:

- **ED-CSP v2** remained outside scope because it predicts structures from electron-diffraction detector-plane spots rather than PXRD.
- **DiffractScout**, **XRDIO**, and the post-cutoff `xrd-autoencoder` tutorial were classified as utilities but excluded because they were repository-only, peripheral to PXRD-to-structure workflows, or lacked a release/paper and independent validation.
- The `socoolblue/Advanced_XRD_Analysis` repository was not attributed to AIdex-R2 because its README cites a different, unnamed work and provides no link to the AIdex-R2 paper.

Representative discovery queries included:

- official arXiv API queries for `all:"powder X-ray diffraction"`, `all:PXRD`, `all:"X-ray diffraction" AND all:"crystal structure"`, `all:diffraction AND all:"structure prediction"`, and `all:Rietveld`, with submitted-date bounds for Aug 10–24;
- official GitHub API repository searches for `PXRD`, `XRD`, `"powder X-ray diffraction"`, and `diffraction` with `created:>=2026-08-10`;
- exact searches for `PowderLine`, `CrySTARNet`, `AIdex-R2`, `MatDiffract`, `RADAR-PD`, `Dara`, `AIF`, `XRDiff`, `XCCP`, and the invariant lattice-bispectrum predictor;
- publisher searches on ACS, Wiley, Nature, and arXiv for 2026 PXRD indexing, phase identification, refinement, and structure generation.

## September 7 2026 biweekly refresh

15. **Codex primary-source and artifact audit — Sep 7 2026**
    Updated local `main`, searched the official arXiv API over the Aug 24–Sep 7 interval, queried the official GitHub repository index, searched publisher and project pages, and compared the canonical README from `Bin-Cao/awesome-xrd2crystal`. The competing board still had no commit after Jul 14 and supplied no post-cutoff candidate. The date-bounded arXiv search returned six records, of which only **AutoXRD** was a reusable in-scope PXRD resource.

Material changes:

- Added **AutoXRD** as a pipeline module for language-model-planned powder-diffraction analysis with executable FullProf/GSAS-II backends, deterministic physical checks, and preserved refinement trajectories. The paper reports 1,340 runs across ten models, with the mean score decreasing from 61.9/100 on 100 diagnostic tasks to 53.7/100 on 34 end-to-end workflows. Public source and tests are available, but the repository has no declared software license or tagged release; full refinement also requires model API access and separately configured crystallographic backends. Sources: https://arxiv.org/abs/2609.00070, https://github.com/Stephen-SMJ/AutoXRD, and https://stephen-smj.github.io/AutoXRD/.
- Added **XRDBench** as a dataset/benchmark. Its public snapshot contains 100 diagnostic tasks and 34 measured-pattern workflows across 11 task families, including 30 X-ray and four neutron cases, with downloadable XYE/PRM/CIF inputs. Because the published JSON also exposes evaluator oracles, those files must not be mounted in a blind solver workspace. Sources: https://arxiv.org/abs/2609.00070, https://github.com/Stephen-SMJ/XRDBench, and https://stephen-smj.github.io/XRDBench/.
- Corrected the existing machine-learning Rietveld entry to its released name, **RAPID**, and added the official GPL-3.0 repository. The current implementation is Windows-only and requires separate Python 2.7 and 3.11 environments plus AutoFP/FullProf. Sources: https://doi.org/10.1107/S1600576726001494 and https://github.com/DataForgeSci/RAPID.
- Replaced the opXRD web portal, which returned HTTP 500 during this audit, with the stable Zenodo dataset archive while retaining the paper record. Sources: https://doi.org/10.5281/zenodo.14279434 and https://publikationen.bibliothek.kit.edu/1000182521.
- Added PowderLine's newly advertised and working GitHub Pages documentation. Sources: https://github.com/NSLS2/PowderLine and https://nsls2.github.io/PowderLine/.
- Rechecked **XRDiff**, the **invariant lattice-bispectrum predictor**, **XCCP**, **AIdex-R2**, and **MatDiffract**. Their available primary links remained reachable, but no public XRDiff code/data, lattice-bispectrum implementation, XCCP code, AIdex-R2 code/weights/benchmark data, or downloadable MatDiffract implementation/benchmark artifacts were found.
- Rechecked all 90 unique catalogued external URLs. No link returned 404 or a transport error. Ten publisher/Code Ocean links returned HTTP 403 and were treated as anti-bot/inconclusive because their primary records remained independently discoverable; the opXRD HTTP 500 was resolved by linking its official archive.
- Validation passed: `python3 scripts/catalog.py render`; `python3 scripts/catalog.py check` (56 resources); `python3 -m unittest discover -s tests -v` (8 passed); and `git diff --check`.

Candidates reviewed but not added:

- **EXIT** was published in ACS Central Science after the cutoff, but it uses XRD alongside MOF identity to predict adsorption and decomposition properties rather than to infer crystal structure, so it is outside this catalog's task scope.
- **Artifact segmentation using the U-Net architecture for powder X-ray diffraction images** operates on two-dimensional detector images upstream of the catalog's one-dimensional PXRD-to-structure workflow and was therefore excluded.
- `ArchiteuthisDuxDux/pxrd-ml-crystal-structure` contains a detailed project report but no implementation or data. `moobeed/pxrdfc` and `lauraliborio/pxrd-plotter` were effectively empty, and `manuhergo/rietveld-refinement` was only a package stub.
- `cristian-galeazzi/XRD-Plotter` was classified as a utility but excluded because it post-processes GSAS-II CSV exports into publication figures rather than supporting structure inference, refinement, or benchmark evaluation.

Representative discovery queries included:

- an official arXiv API union query for `"powder X-ray diffraction"`, `PXRD`, `Rietveld`, and `diffraction AND "structure prediction"`, bounded to Aug 24–Sep 7;
- official GitHub API repository searches for `PXRD`, `"powder X-ray diffraction"`, `Rietveld`, and `XRD "crystal structure"` with `created:>=2026-08-24`;
- exact GitHub searches for `XRDiff`, `XCCP`, the invariant lattice-bispectrum predictor, `AIdex-R2`, `MatDiffract`, PowderLine, and the catalogued machine-learning Rietveld paper;
- publisher searches on ACS, Nature, Wiley, and IUCr for 2026 PXRD machine learning, indexing, refinement, and structure prediction.

## September 21 2026 biweekly refresh

16. **Codex primary-source and artifact audit - Sep 21 2026**
    Started from a clean checkout and fast-forwarded `main` to `d8f5a7d`, including the merged previous refresh. Searched from the canonical Sep 7 cutoff inclusively because it records a date, not a timestamp. This includes same-day publications that were not captured in the previous pass. The expanded official arXiv query returned 32 records; the competing `Bin-Cao/awesome-xrd2crystal` board still had no commit after Jul 14 and supplied no new candidate. Technical claims below were checked against the original papers and official artifacts, not the competing board.

Material additions and corrections:

- Added **GALAXI** as a `pipeline_module`, not a full structure generator. Its paper benchmark and downloadable 365-phase example are distinguished from the larger hosted library. The score counts profile-similarity groups rather than exact CIF identities. Sources: https://arxiv.org/abs/2609.06908, https://github.com/Szymanski-Group/galaxi, https://doi.org/10.6084/m9.figshare.33360183, and https://galaxi-xrd.com/.
- Added the **GALAXI experimental benchmark** as a `dataset`. The GitHub tree contains 128 XY files and 365 reference CIFs, whereas the paper describes 130 experimental test patterns. Full cohort completeness is therefore not claimed. Filenames expose phase labels and should not be passed unchanged to a blind solver. Source: https://github.com/Szymanski-Group/galaxi/tree/main/examples/pretrained_catalog.
- Added **ChatXRD** as a `pipeline_module` for extracted-peak symmetry/lattice prediction. Recorded simulated/curated-data and best-of-seven-split caveats rather than presenting its classifier accuracy as raw experimental or agent-level accuracy. The official CC-BY-4.0 data archive exists, but no separate code/checkpoint release was found. Sources: https://onlinelibrary.wiley.com/doi/full/10.1002/mgea.70095 and https://doi.org/10.5281/zenodo.19535340.
- Added **ERAF4XRD** as a `utility` for literature-to-PXRD figure/metadata curation, not a crystal solver or numeric pattern dataset. Its BSD-3-Clause source is available and requires model API access; the README warns that package-index installation is not yet available. The paper's benchmark DOI, `10.5281/zenodo.22683615`, returned 404 both at the DOI resolver and Zenodo API, so it was not added as an available dataset. Sources: https://arxiv.org/abs/2609.18583 and https://github.com/niaz60/ERAF4XRD.
- Added **xrdkit** as a `utility` after its Sep 12 initial package release and Sep 21 v0.2.0 release. Checked its package metadata, source readers, COD matching code, and GSAS-II workflow documentation. The entry records external refinement dependencies and starting-model requirements without adding a performance claim. Sources: https://github.com/amirkhesro/xrdkit and https://pypi.org/project/xrdkit/.
- Corrected **XMatcher** to its official Desktop v1.3.0 archive. Removed the GitHub link after repeated HTTP 404 responses from both the repository page and API; cached search results still displayed the former repository and were not treated as current availability. The Figshare record retains Windows/macOS downloads and a CC-BY-4.0 deposit license. Sources: https://arxiv.org/abs/2607.17162 and https://doi.org/10.6084/m9.figshare.32812985.
- Corrected **RRUFF** to its new official portal. The old `rruff.info` URL returned HTTP 200 but redirected to the unrelated Gale Crater database. Removed the unverified current PXRD subset count and noted the new portal's own under-construction warning. Source: https://www.rruff.net/.
- Reverified **Xrd2Mof** after its September installation updates, corrected its year to distinguish Dec 2025 online publication from the 2026 journal issue, and recorded the README's full-data-on-request/CSD access caveat. No new performance claim was inferred from the code update. Sources: https://pubs.acs.org/doi/10.1021/jacs.5c16416 and https://github.com/PKUsam2023/Xrd2Mof.
- Rechecked **XRDiff**, the **invariant lattice-bispectrum predictor**, **XCCP**, **AIdex-R2**, and **MatDiffract** against their paper records and current artifact searches. Their verified official release status did not change. Only these directly reviewed entries and the corrections above received new `verified_at` dates; transport-only checks did not refresh other entries.

Availability and validation boundaries:

- Checked all 96 unique pre-existing external catalog URLs: 82 returned HTTP 200, two returned HTTP 202, eleven returned HTTP 403, and XMatcher returned HTTP 404. A 200 response was not equated with correct content: RRUFF redirected incorrectly, OpenReview presented challenge redirects, and several Nature URLs carried cookie-challenge parameters. Publisher/Code Ocean restrictions remain inconclusive, not evidence that the papers or artifacts disappeared.
- Downloadable archive inventories were inspected through official APIs; large model/data archives were not downloaded, and published inference/refinement pipelines were not executed. Availability checks do not reproduce author-reported performance or establish that hosted inference works.
- Checked all 12 new/replacement external URLs. GALAXI's advertised service failed local HTTPS certificate-chain validation; the source and example-weight records were accessible. The service link is retained as an advertised resource with this explicit caveat, not asserted to be operational. ChatXRD's publisher returned 403 to curl but its full article was retrievable through the web tool; Figshare's landing page returned 202 and its API exposed the weight inventory.
- Validation passed: `python3 scripts/catalog.py render`; `python3 scripts/catalog.py check` (61 resources); `python3 -m unittest discover -s tests -v` (8 passed); and `git diff --check`.

Candidates reviewed but not added:

- **PXRD2Seq** is an intended `pipeline_module`, but its preliminary release currently contains dataset-construction utilities rather than the model, checkpoints, processed data, or exact evaluation manifests. Keep it on the watchlist for the announced model release; do not describe it as a runnable solver. Source: https://github.com/Slosmr/PXRD2Seq.
- `1213718318/MatDiffract` is a new `dataset` candidate containing raw-pattern files, but it has no README, attribution, or declared license, and neither the paper nor the checked official service pages linked it. It was not promoted to an official MatDiffract artifact solely because its name matches. Source: https://github.com/1213718318/MatDiffract.
- **PARA-X** (arXiv:2609.13619), **basis-adaptive texture tomography** (arXiv:2609.17299), and **cross-modal dislocation inference** (arXiv:2609.12713) target spatially resolved microstructure/orientation/strain rather than this catalog's one-dimensional powder-pattern-to-crystal task. **Neutron magnetic-interaction inference** (arXiv:2609.21970) targets a magnetic Hamiltonian, and **SynAgent** (arXiv:2609.18598) targets synthesis control rather than a reusable PXRD solver. These supporting-method candidates were excluded as out of scope.
- **BraggsView** is a plotting/comparison `utility`, not a phase-identification method; **XRD-MAT** is a `utility` with a limited ten-reference-lattice demonstration; **XRD Tools** is a desktop `utility` for overlays and TOPAS input generation. These were not added in this pass: the first two are peripheral to the catalog's inference focus, and numerical validation of the third's generated refinement inputs was not established. Sources: https://github.com/anjulnj/BraggsView, https://github.com/aryan3verma31/XRD-MAT, and https://github.com/EmilJaffal/xrd-tools-app.

Representative discovery queries included:

- official arXiv API query `(all:XRD OR all:PXRD OR all:"powder diffraction" OR all:"X-ray diffraction" OR all:Rietveld) AND submittedDate:[202609070000 TO 202609212359]`, plus a narrower crystal-structure query;
- official GitHub repository searches for `PXRD created:>=2026-09-07` and `(PXRD OR XRD OR diffraction) created:>=2026-09-07`, including both result pages;
- exact paper/artifact searches for GALAXI, ChatXRD, ERAF4XRD, PXRD2Seq, XRDiff, XCCP, AIdex-R2, MatDiffract, and the invariant lattice-bispectrum predictor;
- September 2026 PXRD, indexing, refinement, and machine-learning searches restricted to arXiv, ACS, Nature, Wiley, and IUCr, followed by primary-source cross-reference checks.

## October 4 2026 inference verification pass

17. **Claude Code inference build and Codex review - Oct 4 2026**
    Introduced a common inference layout (`inference/README.md`, `inference/AGENTS.md`): pinned upstream commits and weights, a shared `run.py` interface, a shared PXRD loader/peak picker, and a 12-pattern experimental benchmark with a mismatched-pattern control. Each wrapper was checked against the authors' own example, benchmarked on an RTX 4090, and reviewed against the pinned upstream code by Codex (gpt-5.6-sol and gpt-6-astra); every review finding was verified before it was fixed or rejected.

Material changes:

- Added a verified **CrystaLLM-π** wrapper. The released XRD checkpoints condition on picked peaks; the wrapper picks peaks and converts them to the averaged Cu Kα wavelength used in training.
- Replaced the **deCIFer** script. The previous script prompted with the reduced formula (`CeO2`), which gave 0/24 correct CeO2 structures versus 22/25 with the full-cell formula (`Ce4O8`) that the model was trained on. The previous checkpoint link served a different file; the wrapper now downloads the published `decifer_v1_ckpt.pt` and verifies its checksum.
- Replaced the **Uni3DAR** local and Modal scripts. They passed a raw profile without wavelength conversion, conditioned on distinct elements instead of the primitive-cell atom list, and skipped upstream's composition filtering and ranking. The new wrapper reproduces the paper's MP-20 PXRD-guided result (0.750 top-1 on 40 test records vs 75.08% reported).
- Fixed `utils/parse_cifs.py`: processed wavelengths take precedence, standard uncertainties are parsed, observed columns are preferred over calculated ones, net intensities are not background-subtracted, and neutron data are rejected.
- Recorded that `exp_pxrd_data/decifer/HEO/crystalline_CeO2_BM31.xye` is 2θ at 0.2545 Å (not Q, as upstream's README states), and excluded a two-phase pdCIF (`av5088sup4`) from the benchmark.
- Replaced the **Crystalyze**, **DiffractGPT**, and **PXRDnet** scripts with wrappers in the same layout. Crystalyze now converts wavelengths and runs on current GPUs (torch 1.13.1 with a documented torch-geometric shim); 5 of the paper's 8 example compounds give raw matches before refinement. DiffractGPT's weights were re-uploaded in October 2025 and now expect peak-list prompts with JARVIS-style formulas, which the old script did not produce; the wrapper reproduces upstream's own inference but its output barely depends on the pattern on our benchmark, so it is marked `reproduced` rather than `verified`. PXRDnet now calls upstream's experimental pipeline directly, with primitive-cell atom counts as upstream uses.
- Added `inference/TRIAGE.md` with the feasibility status of every other catalogued solver (XRDSol, Ab-PXRD-Solver, CrySTARNet, XtalNet, Xrd2Mof, and OpenAlphaDiffract feasible; RealPXRD-Solver, PXRDGen, XRDiff, AGAPI-XRD, CrystalNet, and DeepStruc blocked or out of scope).
- Codex (gpt-6-astra) drafted the benchmark sections of the Crystalyze, DiffractGPT, and PXRDnet READMEs from the benchmark reports; every number was checked against the JSON before committing.

## October 5 2026 biweekly refresh

18. **Codex primary-source and artifact audit - Oct 5 2026**
    Started from a clean checkout and fast-forwarded `main` to `07c087f`, including the merged Sep 21 refresh. Searched inclusively from the catalog's Sep 21 date because the cutoff has no timestamp. The official arXiv searches returned five broadly matched records; two became catalog entries and one withdrawn benchmark remains on the watchlist. The competing `Bin-Cao/awesome-xrd2crystal` board still had no commit after Jul 14 and supplied no new candidate. Technical claims were checked against papers, official repositories, publisher metadata, and official archives rather than copied from discovery indexes.

Material additions and corrections:

- Added **PhiGen** as a `pipeline_module` for generative crystallographic phasing from reflection amplitudes. The powder result is zeolite-specific: the preprint reports framework-map recovery for 84.2% of 1,854 held-out simulated 3 A datasets versus 1.0% for Superflip, plus two experimental phase-seeding demonstrations. No public code, data, or model was found. Source: https://arxiv.org/abs/2609.28987.
- Added **HyPhID** as a `pipeline_module` for crystal-system/space-group classification and ranked phase retrieval. The apparent external test is not raw RRUFF measurement: it comprises 750 augmented simulated patterns generated from 50 RRUFF CIFs. The paper-linked repository supplies code and notebooks but omits large data, has no LICENSE file despite an LGPL-3.0 README claim, and links a Zenodo record that was not public during the audit. Sources: https://arxiv.org/abs/2609.31888 and https://github.com/lab-mids/xrd_classification.
- Added **RealBind** as a `dataset`. It contains 3,288 structures, 1,468 measured PXRD queries, and leakage-controlled prototype/composition splits. The ChemRxiv abstract and release both expose the simulation-to-measurement gap: one contrastive baseline falls from 78.5% Recall@10 on simulated queries to 5.3% on measured queries, while model-free masked correlation reaches 82.8% on the 492-candidate test library. The 1.1.3 Zenodo release includes code, manifests, per-query protocols, expected results, data arrays, and checkpoints; opXRD/RRUFF-derived measured arrays must be rebuilt under their source terms. The bundled 104-query smoke test passed locally. Sources: https://doi.org/10.26434/chemrxiv.15009668/v1 and https://doi.org/10.5281/zenodo.23142866.
- Added the **ERAF4XRD benchmark** as a `dataset` after its formerly unavailable DOI became public on Sep 25. The CC-BY-4.0 archive covers 273 literature documents, extracted figure crops, staged/final JSON records, and analysis outputs. It is a literature-extraction benchmark, not a numeric PXRD-profile corpus. Source: https://doi.org/10.5281/zenodo.22683615.
- Added **PyXplore / PyWPEM** as a `utility`. Its Sep 18 package release was just before the prior cutoff but was missed then. The MIT package supports whole-pattern effect modelling, refinement, simulation, and decomposition; refinement still requires an initial structure/CIF, and author-reported paper benchmarks were not reproduced. Sources: https://arxiv.org/abs/2602.16372, https://github.com/Bin-Cao/PyWPEM, and https://pypi.org/project/PyXplore/.
- Added the Sep 29 MIT implementation for the **invariant lattice-bispectrum predictor**. It includes training/evaluation and inversion code, tests, and exact split IDs, but not datasets, checkpoints, or saved inversion results. Source: https://github.com/atomicarchitects/bispectrum-xrd-ml.
- Corrected **AGAPI-XRD** to the now-live official AtomGPTLab reproducibility repository; it has no declared license and still needs an AGAPI key plus external databases/refinement tools. Added the published journal records for **RADAR-PD** and **XRD-Rust**, and added the peer-reviewed experimental evaluation of **deCIFer**, which recovers Si and CeO2 in four-case testing but exposes limitations for lower-symmetry Fe2O3 and nanocrystalline CeO2. Sources: https://github.com/atomgptlab/agapixrd, https://doi.org/10.1063/5.0345499, https://doi.org/10.1107/S1600576726005273, and https://doi.org/10.1039/d6dd00088f.
- Rechecked **XRDiff**, **Xrd2Mof**, **XMatcher**, **XCCP**, **AIdex-R2**, and **MatDiffract** against their primary records and current artifact searches. Their release status did not materially change. Reworded the **GALAXI** service note as audit-network inconclusiveness rather than evidence of a server certificate defect.

Availability and review boundaries:

- Checked all 119 unique external catalog URLs after editing: 99 returned HTTP 200, three returned HTTP 202, sixteen publisher/DOI endpoints returned HTTP 403, and the GALAXI service produced one TLS connection failure. The 403 responses were treated as anti-bot/inconclusive and cross-checked through primary metadata APIs where relevant. No catalog URL returned 404.
- Large data/model archives and full inference/refinement pipelines were not downloaded or run. RealBind's 2.5 MB release archive and bundled miniature smoke-test data were inspected; the multi-gigabyte arrays and checkpoints were not downloaded. Author-reported performance is not presented as independently reproduced.
- An independent Claude Opus 5.5 review at high effort received the search brief without Codex's candidate list. It independently found RealBind, PhiGen, the lattice-bispectrum code, the ERAF4XRD release, and the AGAPI-XRD/RADAR-PD/XRD-Rust/deCIFer corrections; it also agreed that X2SBench should not be listed while withdrawn. Its more conservative recommendation to omit HyPhID was not followed because a paper-linked public implementation exists, but the licensing, synthetic-evaluation, and unavailable-data limits are explicit. Its recommendations to hold repository-only Phasentic and the unvalidated Afruz workbench were accepted.

Candidates reviewed but not added:

- **X2SBench** (`arXiv:2609.29751`) was withdrawn on Sep 29 because all coauthors' public-posting consent had not been confirmed. Its 591-record prerelease remains live without a declared license, and the repository omits the simulated set and model/inference runners. Revisit only after a consent-cleared repost and licensing update. Sources: https://arxiv.org/abs/2609.29751 and https://github.com/CleverPhysician/X2SBench.
- **Phasentic** is an in-scope `pipeline_module` candidate whose aggregate receipts report 74/200 strict and 99/200 compound-family matches; those totals and Wilson intervals were independently recomputed. It remains a three-day-old repository without a paper or tagged release, does not publish per-case predictions, and needs an external POW_COD database and raw scans. Source: https://github.com/qaemu/phasentic.
- **Afruz PXRD Analyzer** is an in-scope `utility` candidate with a Windows release and synthetic tests, but its own audit states that those fixtures are not experimental scientific certification. It overlaps established refinement tools and was kept off the catalog pending independent experimental validation. Source: https://doi.org/10.5281/zenodo.23119993.
- **PXRD2Seq** remains a preliminary data-construction repository without the announced model, checkpoints, processed data, or exact evaluation manifests. PeakMatch remains a preview with its full database and Rietveld support unfinished. Format converters, plotting-only tools, single-crystal/electron-diffraction methods, and repository stubs were excluded as peripheral, out of scope, or not yet reusable.

Representative discovery queries included:

- official arXiv API queries for `powder diffraction`, `Rietveld`, `phase identification`, and diffraction-conditioned structure determination, bounded to Sep 21-Oct 5;
- official GitHub repository searches for `PXRD`, `powder X-ray diffraction`, `Rietveld`, `XRD crystal structure`, and `phase identification` with post-cutoff creation/update filters;
- exact artifact searches for XRDiff, XCCP, AIdex-R2, MatDiffract, XMatcher, PXRD2Seq, the invariant lattice-bispectrum predictor, PhiGen, HyPhID, X2SBench, ERAF4XRD, and PyXplore;
- 2026 PXRD, indexing, refinement, and structure-prediction searches on arXiv, ACS, Nature, Wiley, IUCr, AIP, RSC, ChemRxiv, Zenodo, PyPI, and Hugging Face, followed by primary-source checks.

Validation passed: `python3 scripts/catalog.py render`; `python3 scripts/catalog.py check` (66 resources); `python3 -m unittest discover -s tests -v` (8 passed); and `git diff --check`.

## October 5 2026 scope correction

19. **Codex full-catalog PXRD scope audit - Oct 5 2026**
    Classified all 66 post-refresh entries by their actual diffraction input rather than their title or possible downstream use, using their cataloged primary records plus targeted source checks for boundary cases. Existing `verified_at` dates were retained when the underlying metadata and links were not reopened. Two Claude Opus 5.5 review sessions with follow-ups checked the classification and corrective diff; their MP-20, CHILI, PhiGen, AutoXRD, opXRD-HKUST, and schema findings were adopted, and the final review reported no blocking issue. High effort was requested and the model was confirmed as `claude-opus-5-5`, but the CLI does not report whether the requested effort was honored. The temporary invocation records were `/tmp/pxrd-scope-audit-claude.json`, `/tmp/pxrd-scope-correction-review-brief.md`, `/tmp/pxrd-scope-correction-review.json`, `/tmp/pxrd-scope-correction-rereview-brief.md`, `/tmp/pxrd-scope-correction-rereview.json`, `/tmp/pxrd-scope-correction-final-review-brief.md`, `/tmp/pxrd-scope-correction-final-review.json`, `/tmp/pxrd-scope-correction-approval-brief.md`, and `/tmp/pxrd-scope-correction-approval-review.json`; each review exited successfully. These files document the delegation, not the scientific evidence, which comes from the primary sources cited below.

Material scope corrections:

- Retained **PhiGen** as a powder-derived pipeline module, not a raw-profile PXRD solver. Its general model consumes indexed structure-factor amplitudes plus a known unit cell and space group. The powder-specific evidence comes from a separately trained 3 A zeolite branch; its simulated benchmark models reflection overlap, while only the two experimental demonstrations first extract amplitudes by Le Bail fitting. The preprint's broader 210-space-group results are not powder results. Source: https://arxiv.org/abs/2609.28987.
- Retained **HyPhID** as direct PXRD because its released workflow consumes one-dimensional simulated powder patterns. Its RRUFF evaluation remains explicitly labeled as simulation from RRUFF CIFs rather than measured-profile testing. Sources: https://arxiv.org/abs/2609.31888 and https://github.com/lab-mids/xrd_classification.
- Removed **DeepStruc** and **diffpy/PDF tools** from the canonical PXRD list. They operate on atomic pair distribution functions from total scattering, an adjacent inverse problem rather than conventional Bragg PXRD. Sources: https://pubs.rsc.org/en/content/articlelanding/2023/dd/d2dd00086e, https://github.com/EmilSkaaning/DeepStruc, and https://www.diffpy.org/.
- Removed **ERAF4XRD** and its benchmark from the canonical PXRD list. They extract figures and metadata from publications and do not provide numerical diffraction-pattern-to-structure tasks. Sources: https://arxiv.org/abs/2609.18583, https://github.com/niaz60/ERAF4XRD, and https://doi.org/10.5281/zenodo.22683615.
- Removed **Perov-5** and **Carbon-24** because the linked artifacts are generic structure-generation benchmarks and no retained PXRD workflow was verified to use them for a powder task. Sources reviewed: https://figshare.com/articles/dataset/Perov5/22705189 and https://huggingface.co/datasets/albertvillanova/carbon_24.
- Removed the repository-local **parse_cifs.py** entry from the external-resource catalog; the tool remains documented beside the runnable inference scripts.
- Retained **MP-20-PXRD** as a direct simulated-PXRD benchmark after confirming that PXRDnet releases precomputed unbroadened patterns in pickled PyTorch tensors. The files carry `.csv` names but are not structure-only CSV records. PXRDGen instead starts from the same MP-20 structures and calculates a different GSAS-II pattern representation. Sources: https://github.com/gabeguo/cdvae_xrd/tree/main/data/mp_20, https://arxiv.org/abs/2406.10796, and https://arxiv.org/abs/2409.04727.
- Reclassified **JARVIS-DFT/JARVIS-XRD** and **COD** as supporting substrate rather than standalone PXRD datasets. JARVIS-DFT provides structures alongside a separate simulation module, while COD is primarily a structure database with optional deposited diffraction content. Sources: https://pages.nist.gov/jarvis/ and https://www.crystallography.net/cod/.
- Reclassified **CHILI-3K/100K** as supporting substrate. Its own Debye-equation XRD channel describes finite-cluster total scattering, but deCIFer uses periodic CHILI-100K CIFs as an out-of-distribution structure set and calculates Bragg PXRD from them. Sources: https://github.com/UlrikFriisJensen/CHILI and https://arxiv.org/abs/2502.02189.
- Replaced the generic **pymatgen XRDCalculator** and GSAS-II links with their direct official documentation/repository pages. Corrected the **opXRD-HKUST and literature** row to the data card's 1,277-pattern composition. The XCCP paper explicitly links that collection plus a separate 22-MPEA CIF repository in its data-availability statement, so both are attached to XCCP while the absence of public source code remains explicit. Sources: https://pymatgen.org/pymatgen.analysis.diffraction.html, https://github.com/AdvancedPhotonSource/GSAS-II, https://huggingface.co/datasets/caobin/opxrd_hkust_expdata, https://github.com/George-JieXIONG/Materials-Dataset/tree/main/XRD-Files, and https://www.nature.com/articles/s41524-026-02015-y.

The corrected canonical catalog contains 59 resources: 44 direct PXRD, four powder-derived, eight multimodal with PXRD, and three supporting substrates. Pair distribution function/total-scattering, single-crystal, electron-diffraction, literature-mining, and generic structure-only resources are now explicitly outside the catalog scope. The schema is version 2 because `scope_relation` is now required, and README rendering now keeps the displayed update date synchronized with `data/resources.json:last_updated`.

Validation passed: `python3 scripts/catalog.py render`; `python3 scripts/catalog.py check` (59 resources); `python3 -m unittest discover -s tests -v` (11 passed); and `git diff --check`.

## October 5 2026 inference follow-up

20. **Claude Code inference wrappers and branch review - Oct 5 2026**
    Extended the inference layout to two more solvers, narrowed the triage to general inorganic materials, and had the whole branch reviewed independently by Codex (gpt-6-astra) and Claude (Fable 5.1); every finding was verified before it was fixed or rejected.

Material changes:

- Added an **XRDSol** wrapper (`reproduced`): the paper's top-1-by-R_cos protocol is reproduced on MP-20, but the model compresses the pattern to one scalar and the mismatched-pattern control is not lower on the experimental benchmark.
- Added an **Ab-PXRD-Solver** wrapper (`limited`, a new status): upstream's example reproduces exactly, but on experimental data most runs exceed memory, fail to index, time out, or crash inside upstream; non-Cu data are rejected because refinement uses a fixed Cu Kα instrument model.
- **AlphaDiffract** is referenced to its authors' own resources (OpenAlphaDiffract code, Hugging Face weights and example script, live demo) instead of being wrapped here; MOF- and structure-family-specific models (XtalNet, Xrd2Mof, CrySTARNet) are recorded as out of focus.
- Cu Kα2 handling now looks at the data: wavelength labels proved unreliable (four benchmark files declared as Kα1 contain the doublet). Stripped peaks are expressed at averaged Cu Kα, the merge window is limited to half the doublet splitting, and the peak-based benchmarks were rerun.
- Benchmark harness: resumed runs are checked against the command and wrapper code, partial (`--only`) runs must go to a separate report, and error entries no longer contain local paths. pdCIF input no longer needs a solved structure, and `_pd_proc_wavelength`-only files are accepted.

## October 16 2026 weekly refresh

21. **Codex primary-source and artifact audit - Oct 16 2026**
    Started from a clean checkout on an up-to-date `main` and searched inclusively from the catalog's Oct 5 cutoff because `last_updated` records a date rather than a timestamp. The official arXiv query returned 23 broad PXRD/diffraction candidates. Publisher searches, official GitHub repository searches, and exact artifact searches were checked against original papers, repositories, release pages, and model/data pages. The competing `Bin-Cao/awesome-xrd2crystal` board had no commit after Jul 14 and supplied no post-cutoff candidate.

Material additions:

- Added **Bragglite** as a `core_solver` and **PXRD-Bench** as its dataset/benchmark. For Bragglite trained on PXRD-Bench, 100 experimental RRUFF patterns with known composition yield a mean 44.2% top-1 match over five seeds, 24.6 percentage points above its strongest retrained prior baseline under strict unrefined structure matching. Source and single-phase corpus-building machinery are public, but pretrained Bragglite/two-phase checkpoints and the experimental/two-phase evaluation inputs are not distributed. The two-phase benchmark is MP-20-derived rather than part of the 4.26-million-structure corpus. The dataset's own contributions are CC BY-NC 4.0, and AFLOW imposes additional bulk-retrieval, repackaging, and nonacademic-use restrictions. Sources: https://arxiv.org/abs/2610.16480 and https://github.com/dongyeop3813/PXRD-Bench.
- Added **AriadneX** as a `pipeline_module` for known-phase assignment and unknown-phase anomaly recovery. MIT source, an approximately 820 MB checkpoint, and 56 measured example patterns are public. Reproducing the examples also requires user-supplied PCD or ICSD structures and a Gurobi license. Sources: https://doi.org/10.26434/chemrxiv.15010300/v1 and https://github.com/lrcfmd/AriadneX.
- Added **XDecomposer** as a `pipeline_module` after its Oct 6 preprint revision and inference-app release. The entry records its current two-to-four-phase design range and that its five-fold RRUFF tests use software-composed mixtures of measured single-phase patterns. The paper calls that benchmark zero-shot while the repository documents a five-fold fine-tuning command, so the exact evaluation path remains ambiguous. Both repositories are MIT-licensed; the paper-linked project publishes a checkpoint and MP500 database, while the Gan Jiang project adds a notebook, FastAPI service, and local browser interface. Mixing coefficients are not treated as quantitative mass fractions because components are max-normalized without scale-factor calibration. Sources: https://arxiv.org/abs/2605.05866, https://github.com/Licht0812/XDecomposer, and https://github.com/DeltaGanjiang/XDecomposer.
- Added **PhaseMatcher** as a `pipeline_module`. Its reported exact-set results use author-constructed one-to-four-phase mixtures, including mixtures generated from RRUFF single-phase patterns rather than raw multiphase observations. All splits contain the same phase identities with different perturbations. No public code, checkpoints, or PhaseMix-135K download were found. Source: https://arxiv.org/abs/2610.05844.
- Added **Gan Jiang** as a `pipeline_module` and **DeltaXRDbench** as its associated dataset. The three headline results are closed-library identification, not open-ended structure solution. The candidate library is drawn from the same sources as the tests (1,159 RRUFF structures versus 1,164 test pairs; 848 combined opXRD/private structures versus 880 opXRD test pairs), but the paper does not document ID-level exclusion or how many of the 848 are opXRD. Public benchmark and component repositories are available, but no complete agent download was public on Oct 16. DeltaXRDbench's 62,044 records include 50,000 generated linear mixtures, exposes answers beside pattern pointers in its manifests, and declares no project or dataset license. Sources: https://arxiv.org/abs/2610.07862, https://ganjiang.asia/, and https://github.com/DeltaGanjiang/deltaxrdbench.
- Added **PXtal** as a `pipeline_module` for simulated PXRD-to-crystal retrieval and transferable representation learning. The catalog distinguishes its simulated benchmark results from experimental validation and notes that the million-pair experiments used 16 GPUs across four nodes. No public code, pretrained encoders, or prepared paired datasets were found. Source: https://arxiv.org/abs/2610.10653.
- Added **kaisetsu** as a `utility`. It is a Japanese-first Python and Windows application for Rietveld/Le Bail/Pawley refinement, pair-distribution-function fitting, and maximum-entropy analysis. The LICENSE file and package metadata specify MIT, although one stale README section says the license is undecided. The repository publishes alpha releases and comparisons with GSAS-II and diffpy.pdffit2, but no paper or independent experimental certification; v0.1.13 fixed five result-affecting defects. Source: https://github.com/kinjo-tohoku/kaisetsu.

Availability audit and unchanged blockers:

- Rechecked 124 catalog URL references representing 114 unique URLs before editing: 105 checks returned HTTP 200, two returned HTTP 202, sixteen publisher endpoints returned HTTP 403, and the GALAXI service produced one TLS failure. The 403 responses were treated as anti-bot/inconclusive rather than broken; no URL returned 404.
- Rechecked **RealPXRD-Solver**, **AGAPI-XRD**, **CrystalNet**, **PXRD2Seq**, **HyPhID**, **XRDiff**, **X2SBench**, and the invariant lattice-bispectrum predictor. Their previously recorded artifact blockers did not change. Existing entries kept their prior `verified_at` dates because the audit did not reopen their full technical claims.
- Large model and dataset archives were not downloaded, and author-reported performance was not presented as independently reproduced.

Candidates reviewed but not added:

- `qiaoqinyu/pxrd-space-group-predictor` is a molecular-crystal space-group classifier without a software license, released checkpoints/data, or a paper; its repository describes only a synthetic smoke test.
- `milesdougan/crystal_clear` is a one-line repository stub without a paper, license, or release.
- `Dong-li-y/XRD-Rietveld-Skill-MCP` is an unlicensed bundle with unresolved upstream licenses, absent scripts, and only Windows-local validation.
- `owenxyzhang-seseTJ/pxrd-chemistry-refine` is a specialized MOF-oriented skill with synthetic checks but no paper or public experimental validation artifact.
- `jmigartua/diff-ref-struct-site` is only a rendered site for a private macOS Rietveld application; no source, license, paper, or inspectable validation artifact is public.

Representative discovery queries included:

- official arXiv API queries for `powder diffraction`, `PXRD`, `Rietveld`, `phase identification`, and diffraction-conditioned structure determination, bounded inclusively to Oct 5-16;
- official GitHub searches for `PXRD`, `powder X-ray diffraction`, `Rietveld`, `XRD crystal structure`, and `phase identification` with post-cutoff creation/update filters;
- exact searches for PhaseMatcher, Gan Jiang, PXtal, PXRD-Bench/Bragglite, AriadneX, XDecomposer, XRDiff, RealPXRD-Solver, AGAPI-XRD, CrystalNet, PXRD2Seq, HyPhID, X2SBench, and the invariant lattice-bispectrum predictor;
- 2026 PXRD, phase-decomposition, indexing, refinement, and structure-prediction searches on arXiv, IUCr, ACS, Nature, Wiley, and official project pages.

Two independent Claude Opus 5.5 passes checked the diff and primary sources without receiving Codex's conclusions. They confirmed the classifications and headline numbers, found no material literature omission, and identified method, closed-library, licensing, availability, release-link, and blind-evaluation caveats that were corrected above. The reviewers did not download or run the large model/data artifacts; Gan Jiang's candidate-library relationship is reported from aggregate counts rather than an ID-level comparison, and XDecomposer's experimental fine-tuning path remains ambiguous between the paper and repository.

Validation passed: `python3 scripts/catalog.py render`; `python3 scripts/catalog.py check` (68 resources); `python3 -m unittest discover -s tests -v` (11 passed); and `git diff --check`.

## October 16 2026 inference triage

22. **Post-catalog wrapper feasibility and duplicate audit - Oct 16 2026**
    After opening draft catalog PR #11, searched open and closed issues, implementation pull requests, and repository-local wrappers by catalog ID, model name/aliases, and upstream repository. No prior issue or wrapper was found for the new candidates; the only search result was the pending catalog PR itself. No inference issue was opened because no candidate both needed a wrapper and met the feasibility requirements.

- **Bragglite** is blocked because the public repository explicitly marks its pretrained Bragglite and two-phase checkpoints TBA.
- **XDecomposer** is referenced rather than wrapped because its authors already maintain source, checkpoints, an MP500 candidate database, a notebook, a FastAPI service, and a local browser app.
- **Gan Jiang** is blocked because no complete downloadable agent release was public on Oct 16; the official paid-credit site listed the download as coming soon.
- **PXtal** is blocked because no public code, pretrained encoders, or prepared paired datasets were found.
- **PhaseMatcher** was excluded because it identifies/decomposes a set of known phases rather than producing a crystal structure, and its code, checkpoints, and PhaseMix-135K data are not public.
- **AriadneX** was excluded because it assigns known phases and recovers anomaly patterns rather than producing a crystal structure; its authors already publish the runnable workflow, checkpoint, and examples.
- **PXRD-Bench**, **DeltaXRDbench**, and **kaisetsu** are a dataset, dataset, and utility respectively, so they do not qualify for solver-wrapper issues.
- Previously blocked **RealPXRD-Solver**, **AGAPI-XRD**, **CrystalNet**, and **XRDiff** still lacked the artifacts needed to change their status.

## October 23 2026 weekly refresh

23. **Codex primary-source and artifact audit - Oct 23 2026**
    Started from a clean checkout, fast-forwarded `main` to the merged Oct 16 catalog, and searched inclusively from Oct 16 because the catalog cutoff is a date rather than a timestamp. Technical claims were checked against arXiv or publisher pages, official repositories and releases, official data/model records, and the `Bin-Cao/awesome-xrd2crystal` board. That board's latest commit remained Jul 14 and supplied no new candidate.

Material additions and correction:

- Added **diffPXRD** as a `utility`. The Oct 20 arXiv paper introduces a BSD-3-Clause PyTorch engine for differentiable constant-wavelength PXRD and reports more than sevenfold batched-fitting speedup plus a 68.4% reduction in lattice-parameter variability for one low-count operando example. Public source includes synthetic CPU examples and reproduction scripts, but not the raw experimental inputs or large reference arrays; the separate data deposit named in the documentation was not publicly linked when checked. Sources: https://arxiv.org/abs/2610.28564 and https://github.com/AdvancedPhotonSource/DiffPXRD.
- Added **HEXRD / HEXRDGUI** as a multimodal `utility`. The Oct 18 paper covers powder, Laue, and high-energy diffraction microscopy workflows, including whole-pattern fitting. HEXRD 0.10.7, HEXRDGUI 1.2.6, and the 97 MB validation deposit are public under BSD/CC BY terms. Sources: https://arxiv.org/abs/2610.24989, https://github.com/HEXRD/hexrd/releases/tag/0.10.7, https://github.com/HEXRD/hexrdgui/releases/tag/1.2.6, and https://doi.org/10.5281/zenodo.23440009.
- Added **topas-editor / TOPilot** as a multimodal `utility`. The Oct 16 paper demonstrates AI-assisted TOPAS workflows from indexing through structure solution and refinement, phase identification, and total-scattering analysis. The MIT `topas-inp-writer` v1.2.0 skill and editor extension are public, but operation requires separately licensed TOPAS and a configured language-model provider. Sources: https://arxiv.org/abs/2610.23512, https://github.com/johnsoevans/topas-inp-writer/releases/tag/v1.2.0, and https://marketplace.visualstudio.com/items?itemName=johnsoevans.topas-editor.
- Added **QualX** as a `pipeline_module` for database-backed qualitative phase identification after the v1.0.8 release. Source and cross-platform packages are public, and open COD-derived databases are available; PDF-2 remains separately licensed. The repository's `LICENSE` and GitHub detector say GPL-3.0 while the README says LGPL-3.0, so the catalog records the conflict rather than selecting one. Sources: https://github.com/ccorrado71/qualx3, https://github.com/ccorrado71/qualx3/releases/tag/v1.0.8, and https://doi.org/10.1107/S1600576715002319.
- Added **XRD Phase Finder** as a `utility` after its v1.6.6 release. It provides source plus Windows and Apple-silicon macOS packages for interactive database search-match and residual inspection. The official tutorial marks its scores illustrative; no paper or independent validation benchmark was found. Sources: https://github.com/ABKuznetsov/XRD_Analysis_Toolkit and https://github.com/ABKuznetsov/XRD_Analysis_Toolkit/releases/tag/v1.6.6.
- Added the **XRD-CLIP organic retrieval benchmark** as a `dataset`. The Oct 18 Zenodo record contains measured-pattern truth sets, reference-code lists, per-pattern ranks, verification scripts, and an open COD replica. CSD structures, CSD-derived patterns, and the CSD-trained checkpoint are excluded by the CSD license. The associated article was submitted but had no public publisher or preprint page, so the catalog treats the deposit as a dataset rather than promoting XRD-CLIP as a method entry. Sources: https://doi.org/10.5281/zenodo.23446290 and https://github.com/fronkt/xrd-clip.
- Reverified **Gan Jiang** after its advertised launch date. The official release service now publishes v0.1.0 Apple-silicon macOS and x86-64 Windows installers, and the manual documents phase identification, decomposition, refinement, simulation, and visualization. The complete agent source and model weights remain closed; use requires an account, hosted credits, and separate model-token charges. Sources: https://ganjiang.asia/, https://ganjiang.yangtzeailab.com/, and https://ganjiang.asia/booklet/index.html.

Availability audit and unchanged blockers:

- Rechecked all 135 previously cataloged unique URLs: 115 returned HTTP 200, two returned 202, sixteen publisher/DOI endpoints returned anti-bot HTTP 403, the GALAXI site failed local TLS verification, and the Gan Jiang landing page failed `curl` transport but remained readable in an independent browser fetch. No URL returned 404. New links were checked directly through their official APIs or pages.
- Exact repository and release checks found no new usable checkpoint or license for **Bragglite**, **RealPXRD-Solver**, **AGAPI-XRD**, or **CrystalNet**, and no official code/weights repository for **XRDiff** or **PXtal**. Their catalog claims were not reopened, so their `verified_at` dates were intentionally left unchanged.
- Large installers, model files, and dataset archives were not downloaded or executed. Performance statements remain attributed to their authors; no paper result is presented as independently reproduced.

Candidates reviewed but not added:

- `qiaoqinyu/pxrd-space-group-predictor` released one approximately 19 MB molecular-crystal checkpoint on Oct 21, changing its artifact status, but the repository still has no software/model license or public paper and requires separate ChemBERTa, BOMLIP, and MACE components for its full candidate pipeline.
- `gabegraves/phase_eval` is a new Apache-2.0 expert-review workbench with an associated Hugging Face run dataset, but it has no tagged release or citation record and documents major task-building and search components as incomplete.
- `anuarmincache/rie-agent` is an unreleased, paperless BiFeO3-focused GSAS-II agent whose benchmarking is explicitly in progress.
- `fronkt/pxrd-diff` currently exposes only a Phase 0 data pipeline, not the proposed generative model, and has no license.
- `drthyang/materia-platform` and `yue-here/rietx` were active during the interval, but their latest releases predated the Oct 16 cutoff; neither supplied a new publication or release requiring a catalog change this week.

Representative discovery queries included the official arXiv API for `powder diffraction`, `PXRD`, `Rietveld`, `phase identification`, and diffraction-conditioned structure determination over Oct 16-23; GitHub repository and release searches for those terms plus exact candidate names; Zenodo records linked by official projects; and exact blocker searches for every unwrapped core solver. The arXiv interval yielded six broad records: the three added tools above and three material-specific or non-method studies outside catalog scope.

An independent Claude Opus review was requested without receiving Codex's conclusions, but the installed Claude session could not authenticate because its OAuth session had expired. No substitute was represented as cross-family review.

## October 23 2026 inference triage

24. **Post-catalog wrapper feasibility and duplicate audit - Oct 23 2026**
    After opening draft catalog PR #12, searched open and closed issues, pull requests, and repository-local wrappers for `Gan Jiang`, `GanJiang`, `gan-jiang`, both official domains, and the `DeltaGanjiang` organization. The only matches were catalog PRs #11 and #12; no inference issue or wrapper exists.

- No new `core_solver` was added. **QualX** is database-backed phase identification rather than crystal-structure production, and the other new entries are a dataset or utilities, so they do not qualify for inference-wrapper issues.
- **Gan Jiang** was reconsidered because its Oct 21 installers changed the prior availability blocker. It is now listed as author-maintained rather than blocked: the official desktop client and manual are public, but inference remains a closed, account- and credit-metered service without public complete agent source or model weights. An independent wrapper would not reproduce the maintained service, so no `needs-inference` issue was opened.
- **topas-editor / TOPilot** can orchestrate structure-solution workflows but is an author-maintained utility around separately licensed TOPAS, not a cataloged core solver or structure-producing pipeline module. No wrapper issue was opened.
- The new **XRD-CLIP** artifact is a retrieval benchmark and does not produce structures. **diffPXRD**, **HEXRD/HEXRDGUI**, and **XRD Phase Finder** are analysis utilities. None qualifies for an inference wrapper.
- The newly released `qiaoqinyu/pxrd-space-group-predictor` checkpoint did not trigger an issue because the project remains outside the catalog pending a public paper and a software/model license.

## October 30 2026 weekly refresh

25. **Codex primary-source and artifact audit - Oct 30 2026**
    Started from a clean checkout, pruned stale remote branches, and fast-forwarded `main` to the merged Oct 23 catalog. Searches were inclusive of Oct 23 because the catalog records a date rather than a timestamp. Technical claims were checked against official arXiv, publisher, repository, release, data, model, and thesis pages. The competing `Bin-Cao/awesome-xrd2crystal` board still had no commit after Jul 14 and supplied no new candidate.

Material additions and corrections:

- Added **JEPA for PXRD** as a `pipeline_module` from the Oct 23 arXiv submission. The paper evaluates masked joint-embedding predictive pretraining on simulated MP-20 patterns, then freezes the encoder for space-group and lattice probes. Its depth-8 result is reported with the supervised comparisons that limit the claim: the advantage is parameter efficiency, not best absolute accuracy. No public source, weights, or prepared pattern data were found. Source: https://arxiv.org/abs/2610.33310.
- Added the **Mineral-mixture XRPD phase-picking data** as a `dataset`. The CC BY 4.0 deposit contains 37 profiles with 3,001 intensities from 5 to 65 degrees 2theta at 0.02-degree spacing and a workbook of mineral-group weights. A direct workbook check found 4-15 nonzero groups per deposited profile (median 9), with an amorphous component in 8 of 37. Radiation, wavelength, instrument, reference structures, split, and evaluation protocol are absent. A 2025 BYU thesis appears to describe the same 37-profile cohort, but the deposit does not link it, so the relationship remains unconfirmed. Sources: https://doi.org/10.5281/zenodo.23692859 and https://scholarsarchive.byu.edu/etd/11389/.
- Added **diff-ref-struct Web** as a `utility`. The Apache-2.0 Rust/WebAssembly application performs browser-local visualization and analysis of powder-diffraction series. It was first released on Oct 27 by one author, the public repository is a generated mirror of a private upstream repository, and no independent validation benchmark is published. Sources: https://github.com/jmigartua/diff-ref-struct-web, https://github.com/jmigartua/diff-ref-struct-web/releases/tag/v1.1.0, and https://doi.org/10.5281/zenodo.23683238.
- Corrected **GALAXI** and its experimental benchmark after the authors changed the public ground truth. Ten pristine patterns formerly named Li4Ti7O16 were renamed to Li4Ti5O12, and a Li4Ti5O12 CIF and model were added directly to the repository. The live example now has 366 references/models, while the paper and Figshare snapshot use 365. The authors report unchanged group-level results because the two phases fall in the same profile-similarity group, but exact-phase labels and filenames differ from the published snapshot. Source: https://github.com/Szymanski-Group/galaxi.
- Reverified **XRD Phase Finder** at v1.6.7. Its current Windows, macOS, and Linux amd64 packages add manual peak lists, background-aware detection, reversible angle calibration, and measured-range-limited search/reference display. Source: https://github.com/ABKuznetsov/XRD_Analysis_Toolkit/releases/tag/v1.6.7.

Availability audit and unchanged blockers:

- Rechecked 156 unique catalog URLs before editing: 130 returned HTTP 200, two returned 202, eighteen publisher or data endpoints returned anti-bot HTTP 403, five timed out or failed TLS, and the TOPAS Marketplace URL returned 404 to a scripted HEAD request but loaded correctly in a browser. No catalog link was confirmed dead. The GALAXI service and Gan Jiang pages were also checked in an independent browser; service availability is not inferred from a failed audit-network request.
- Exact artifact searches found no newly usable checkpoint for **Bragglite** or **RealPXRD-Solver**, no standalone model for **AGAPI-XRD**, no released weights for **CrystalNet**, and no official public code or weights for **XRDiff** or **PXtal**. Their catalog claims were not fully reopened, so their `verified_at` dates were not changed.
- Large model archives and installers were not downloaded or executed. The small mineral workbook was parsed directly; reported model performance remains author-reported rather than independently reproduced.

Candidates reviewed but not added:

- **PhaseEval** remains excluded. Post-cutoff commits changed its interface, not the prior evidence gap: there is still no tagged release, citation, expert-labeled evaluation set, public candidate library, or public reinforcement-learning wrapper.
- `spotato-1/DSH-XRD` v0.9.1 is an author-maintained Windows DeepSeek Harness plug-in that orchestrates FullProf, lmfit, and GSAS-II, but its release explicitly provides no sample data or test set and no paper or independent scientific validation was found.
- **XRD-AutoAnalyzer** is MIT-licensed source with a submitted but unavailable paper; its tests use synthetic data only, and the README retains a placeholder repository URL. **XRD Phase Analyzer** and **XRD Mixture Generator** are preliminary applications without publication-backed validation.
- **PXRD2Seq** still publishes preliminary data construction only; the model, code, and checkpoints remain planned. `qiaoqinyu/pxrd-space-group-predictor` still has no software/model license or public paper. `Kishan-No1/pxrd-physics-augmentation` offers code only on request and uses a private 20-pattern dataset.
- **DGGP** was excluded because its generative search is not primarily PXRD-conditioned; the deposited beta-S8 neutron example is an application rather than the method's defining input. Teaching applications and material-specific analysis scripts were also outside scope.

Representative discovery queries included official arXiv API searches for `powder diffraction`, `PXRD`, `Rietveld`, `phase identification`, and diffraction-conditioned structure determination over Oct 23-30; GitHub repository, commit, and release searches for those terms plus exact candidate and blocker names; Hugging Face model and dataset searches for PXRD and powder diffraction; Crossref and Zenodo searches for new methods, software, and datasets; and the competing board's commit history.

An independent Claude Opus 5.5 review received the diff and primary-source set without Codex's conclusions. It rejected the proposed PhaseEval addition, identified the exact GALAXI ground-truth consequence, and tightened the JEPA comparison, dataset limitations, and diff-ref-struct maturity caveats. Those findings were verified against the artifacts and incorporated. The requested high reasoning effort could not be confirmed from the command output; the model identity was confirmed.

Validation passed: `python3 scripts/catalog.py render`; `python3 scripts/catalog.py check` (77 resources); `python3 -m unittest discover -s tests -v` (11 passed); and `git diff --check`.

## October 30 2026 inference triage

26. **Post-catalog wrapper feasibility and duplicate audit - Oct 30 2026**
    After opening draft catalog PR #13, searched all open and closed issues, all implementation pull requests, and repository-local wrappers by catalog ID, model name and aliases, paper identifier, and upstream repository. The repository has no issues of either state. Merged PR #9 contains the eight existing wrappers; no duplicate wrapper or implementation pull request was found for the candidates below. No `needs-inference` issue was opened because this refresh added or materially changed no eligible structure-producing model.

- **JEPA for PXRD** predicts space group and lattice parameters from a frozen representation but does not produce a crystal structure. It also has no public code or weights. **GALAXI** identifies phases from a supplied reference library and performs refinement; the ground-truth correction did not turn it into a structure-producing module.
- The new mineral-mixture record is a dataset, and **diff-ref-struct Web** and **XRD Phase Finder** are utilities. None qualifies for an inference-wrapper issue.
- **Bragglite** still marks its pretrained single- and two-phase checkpoints TBA and has no release assets. **RealPXRD-Solver** still has no release or checkpoint file. **AGAPI-XRD** still has no repository license or standalone model. **CrystalNet** still has no project license or released weights; its only repository license file belongs to the bundled PointNet dependency.
- Exact GitHub repository and code searches still found no official public implementation or weights for **XRDiff** or **PXtal**. The **PXRDGen** Code Ocean capsule remained inaccessible to the audit client, and no new public checkpoint location was found. None of these blockers changed, so no existing issue needed reconsideration.

## November 6 2026 weekly refresh

27. **Codex primary-source and artifact audit - Nov 6 2026**
    Started from a clean checkout, pruned stale remote branches, and fast-forwarded `main` to the merged Oct 30 catalog. Searches were inclusive of Oct 30 because the catalog records a date rather than a timestamp. Technical claims were checked against official arXiv or publisher pages, repositories, releases, model/data records, and the `Bin-Cao/awesome-xrd2crystal` board. The competing board still had no commit after Jul 14 and supplied no post-cutoff candidate.

Material additions and corrections:

- Added **InformedXRD** as an evaluation `utility` and its fixed benchmark suite as a `dataset` from the Nov 1 arXiv release. The framework maps 230 space groups to 99 extinction groups and supplies RRUFF-473, its cleaner RRUFF-325 subset, and an opXRD-98 stress test. The catalog records the input-blind frequency baselines because they nearly match or exceed several classifiers: 12.9%/51.4% Top-1/Top-5 on RRUFF-473, 12.6%/43.7% on RRUFF-325, and 22.45%/66.33% on opXRD-98. The 31.6 MB benchmark release and 271.8 MB checkpoint repository are public; the synthetic training corpus and raw ICSD structures are not. Sources: https://arxiv.org/abs/2611.01525, https://github.com/scattering/InformedXRD, https://huggingface.co/datasets/informedxrd/informedxrd-benchmarks, and https://huggingface.co/informedxrd/informedxrd-checkpoints.
- Added **Attention Is Not All You Need for Diffraction** as a symmetry-prediction `pipeline_module`, correcting an earlier omission exposed by InformedXRD. The paper's best RRUFF-473 Top-1 and Top-5 values, 16.70% and 52.22%, come from different checkpoints and decoders and only modestly exceed the later input-blind oracle-prior baseline. The exact checkpoints behind those numbers are in the original 556.1 MB MIT-licensed archive; a later 65.7 MB revision record contains different checkpoints and reference results. Sources: https://arxiv.org/abs/2604.23811, https://github.com/scattering/paper-ai-diffraction, and https://doi.org/10.5281/zenodo.19558452.
- Added **POWnet** as a profile-sharpening `pipeline_module`, not a structure solver. On 33 experimental profiles, the authors report indexing efficiency increasing from 69.7% to 81.8% and mean EXPO combined likelihood probability increasing from 19.5% to 31.0%. The MIT repository provides inference/training code, a 198.7 MB Git LFS checkpoint, experimental examples, and a multi-part CHNO training archive. The output is an idealized profile; final structures still require solution and refinement against the measured pattern. Sources: https://doi.org/10.1107/S2052252526008444 and https://github.com/f48r1/pownet.
- Added **rietx** as a `utility` after its Nov 4 v1.11.0 release. It provides indexing, Le Bail/Pawley extraction, Rietveld refinement, sequential analysis, and structured reports. The repository publishes a real-data acceptance matrix with measured bounds and explicit gaps, but no independent benchmark or peer-reviewed software paper was found. Sources: https://github.com/yue-here/rietx, https://github.com/yue-here/rietx/releases/tag/v1.11.0, and https://github.com/yue-here/rietx/blob/v1.11.0/docs/VALIDATION.md.
- Reverified **Bragglite** after its single- and two-phase checkpoints were released on Zenodo. The 1.58 GB archive is CC BY 4.0 and the code remains split between MIT and retained CC BY-NC 4.0 components. The Zenodo record has no repository DOI; its archive was not downloaded, so internal filenames and configuration compatibility remain unverified. Sources: https://github.com/dongyeop3813/PXRD-Bench/commit/2a791ca33d2adc10ec1f247817cddd8adb9f6fc1 and https://zenodo.org/records/23878332.
- Updated **QualX** to v1.1.0 and corrected its license to GPL-3.0 after the README was brought into agreement with the license file. The release keeps background in the displayed and searched pattern while computing its figure of merit from net intensities, so values can differ from earlier releases. Source: https://github.com/ccorrado71/qualx3/releases/tag/v1.1.0.
- Updated **XRD Phase Finder** to v1.7.0, recording the new reusable SQLite libraries, portable archives, platform-version split, and disclosed close-window crash. Updated **PowderLine** to v0.2.0, correcting TOPAS 7 to TOPAS 6 and recording its engine-specific recipe break, GSAS-II migration helper, constant-wavelength X-ray scope, and proprietary TOPAS requirement. Sources: https://github.com/ABKuznetsov/XRD_Analysis_Toolkit/releases/tag/v1.7.0 and https://github.com/NSLS2/PowderLine/tree/v0.2.0.

Availability audit and unchanged blockers:

- Rechecked all 162 catalogued external URLs before editing: 142 returned HTTP 200, two returned 202, seventeen publisher/data endpoints returned anti-bot HTTP 403, and the GALAXI site failed local TLS negotiation. No link was confirmed dead. New and replacement links were then checked through their official pages or APIs; a proposed Bragglite DOI was rejected because the Zenodo record has no repository DOI.
- **RealPXRD-Solver**, **AGAPI-XRD**, and **CrystalNet** still lack independently usable released checkpoints or licenses. Exact searches still found no official code/weights for **XRDiff** or **PXtal**, and the **PXRDGen** capsule remained inaccessible to the audit client. The invariant lattice-bispectrum repository added release-model support but still points users to a placeholder archive, so its missing-weight blocker did not change. These entries were not assigned new `verified_at` dates.
- Large model and dataset archives were inventoried through official APIs but not downloaded or executed. Performance values remain author-reported, not reproduced in this audit.

Candidates reviewed but not added:

- `spotato-1/DSH-XRD` advanced to v0.10.2 with cross-platform source archives and a bundled Windows package, but it remains an orchestration plug-in around FullProf, GSAS-II, and a bounded engine without a paper or independent end-to-end scientific benchmark.
- `SuperMatics-Inc/supermatics-xrd` was excluded because its required reference manifest is not public and its checks use generated silicon rather than a measured validation set. `FaiyazJamil/rietveld-studio`, `ZengLLQ/cryo-crystal`, and several new plotting, instrument-control, and refinement-skill repositories lacked a release-backed scientific evaluation or duplicated a catalogued engine.
- `fronkt/pxrd-diff` remains a data-pipeline scaffold without a model release or license. **PhaseEval** still has no tagged release, citation, expert-labeled evaluation set, or complete search wrapper. Material-specific studies returned by the date-bounded arXiv query were outside the reusable-resource scope.

Representative discovery queries included official arXiv API searches over Oct 30-Nov 6 for `powder diffraction`, `PXRD`, `Rietveld`, and `XRD pattern` by both submission and update date; GitHub repository, commit, and release searches for those terms plus exact blocker and candidate names; Hugging Face and Zenodo searches for model/data releases; publisher searches on IUCr and arXiv; and the competing board's repository history.

An independent Claude Opus 5.5 review received the diff and primary-source links without Codex's conclusions. It found the dead Bragglite DOI, the mismatch between the original Attention paper and its later Zenodo revision, the resolved QualX license, the missing frequency-only baselines, and PowderLine scope/migration caveats. Each finding was rechecked against the official APIs, repositories, or arXiv HTML and corrected. The requested `xhigh` effort is not exposed by Claude's output; the model identity was confirmed.

Validation passed: `python3 scripts/catalog.py render`; `python3 scripts/catalog.py check` (82 resources); `python3 -m unittest discover -s tests -v` (11 passed); and `git diff --check`.

## November 6 2026 inference triage

28. **Post-catalog wrapper feasibility and duplicate audit - Nov 6 2026**
    After opening draft catalog PR #14, searched all open and closed issues, all pull requests, and repository-local wrappers by catalog ID, model name/aliases, paper identifier, Zenodo record, and upstream repository. The only Bragglite matches were catalog PRs #11, #13, and #14; no existing wrapper issue or implementation was found.

- **Bragglite** now meets the initial feasibility requirements because public source, evaluation entry points, licenses, and official single-/two-phase weights are available. Opened [issue #15](https://github.com/xyin-anl/awesome_pxrd2xtal_generation/issues/15), **Wrap Bragglite for inference**, labelled `needs-inference`. The issue scopes the first implementation to single-phase known-composition inference, pins upstream commit `2a791ca33d2adc10ec1f247817cddd8adb9f6fc1`, records the 1.58 GB archive and deposited checksum, distinguishes code/data/model licenses, specifies the required profile/composition inputs, and marks inference hardware unknown. Archive contents, checkpoint/configuration mapping, runtime memory, and any inference-time cache dependency must be established during implementation.
- **POWnet** transforms a broadened profile into an idealized profile and relies on downstream EXPO for indexing and structure solution. Its authors already provide inference code and a checkpoint, but it does not itself emit a structure, so no wrapper issue was opened. **Attention Is Not All You Need for Diffraction** predicts extinction-group probabilities rather than atomic coordinates.
- **InformedXRD** is evaluation infrastructure and a dataset; **rietx**, **QualX**, **XRD Phase Finder**, and **PowderLine** are utilities or refinement/search tools. None qualifies for a structure-generation wrapper issue.
- Reconsidered the previously blocked core solvers. **RealPXRD-Solver** still has no checkpoint; **AGAPI-XRD** has no licensed standalone model; **CrystalNet** has no project license or released weights; exact searches still found no official code/weights for **XRDiff** or **PXtal**; and the **PXRDGen** Code Ocean artifact could not be independently audited. No existing issue needed reopening for those unchanged blockers.

## November 7 2026 inference build

29. **Claude Code Bragglite wrapper build and Codex review - Nov 7 2026**
    Built the single-phase Bragglite wrapper for [issue #15](https://github.com/xyin-anl/awesome_pxrd2xtal_generation/issues/15) on the maintainer's RTX 4090 (Claude Opus 5.5), following `inference/AGENTS.md`, and had it reviewed read-only against the pinned upstream by Codex (gpt-5.6-sol, high effort). Every finding was checked on the code path or with a test run before it was fixed or kept.

Material changes:

- Added a **Bragglite** wrapper (`inference/bragglite/`, status `verified`) for the two single-phase modes, known composition and element set + atom count, with the PXRD-Bench (default, up to 52 atoms) and MP-20 (up to 20 atoms) checkpoints. Upstream PXRD-Bench is pinned at `2a791ca33d2adc10ec1f247817cddd8adb9f6fc1`; `setup.sh` downloads the 1.58 GB Zenodo archive, checks the deposited md5 and its sha256, and extracts only the four single-phase checkpoints. The pattern goes through upstream's own experimental (opXRD) loader and the candidates through upstream's evaluation sampler; nothing upstream is patched or vendored. The README states the CC BY-NC 4.0 restriction on upstream's retained FlowMM-derived helpers.
- Mapped the archive: four single-phase checkpoints with per-checkpoint settings files, the two-phase Bragglite and XDecomposer checkpoints, and XDecomposer dependencies. The shipped element-set settings use anti-annealing (0, 10, 10), not the (4, 4, 4) of the paper's Table 16; they reproduce the paper's element-set result.
- Upstream reproduction: upstream ships no single-pattern example, and the paper's experimental sets (RRUFF-148 from the XRDiff authors, frozen opXRD archives) are not public. `reproduce_upstream.py` approximates the paper's simulated MP-20 test evaluation with upstream's simulator, features, sampler, scorer, target order, and per-target seeds (features recomputed from the CDVAE CIFs because the frozen caches are not public). The MP-20 known-composition checkpoint gives 74.45% top-1 and 84.45% top-20 on the full 9,046-target test (paper 70.85/82.59), and the element-set checkpoint 49.6/72.5 on 2,000 targets (paper 47.48/71.51). Sending 100 targets through `run.py` as rendered profiles agrees on top-20 (80 vs 78, 73 vs 73).
- Benchmark (PXRD-Bench checkpoint, composition + Z + space group): 10/12 cases matched, mean match fraction 0.73 (0.72 with a second seed); with another case's pattern 7/12 and 0.17, and the correct-space-group fraction falls from 0.33 to 0.01. The MP-20 checkpoints score higher on these small cells (11/12, 0.81). No runs failed; a rerun after the review fixes reproduced every case exactly. Inference takes 2.4 s and 0.9 GB of torch GPU memory for 20 candidates; CPU also works.
- Review fixes: rejection of elements beyond Pu (upstream's vocabulary; element-set mode silently turned them into Pu), narrower Cu wavelength windows (a declared Kα2 was remapped as Kα1), element-set atom counts no longer tied to the formula, upstream's per-target seeds and a 0.1 Å primitive tolerance in the reproduction script (all reproduction numbers rerun), and configuration checks, failure counts, and same-target comparisons in its summaries. Uncompiled sampling was kept (upstream's README asks for it in reproducibility checks).
- Left open: the two-phase pipeline (XDecomposer, mixture artifacts, reference and predicted-phase caches) is later scope and recorded under "Later scope" in `inference/TRIAGE.md`; the paper's experimental sets (RRUFF-148 from the XRDiff authors, frozen opXRD archives) are not public, so its experimental numbers could not be rerun.

Merged into `main` on Nov 20 2026 after the Nov 13 and Nov 20 catalog refreshes; the Bragglite catalog entry, README tables, and `inference/TRIAGE.md` were reconciled with those refreshes, which are kept as merged.

## November 13 2026 weekly refresh

30. **Codex primary-source and artifact audit - Nov 13 2026**
    Started from a clean checkout and fast-forwarded `main` to the catalog merged on Nov 7. Searches were inclusive of Nov 6 because the catalog records a date rather than a timestamp. Technical claims were checked against official publisher or arXiv pages, author repositories, releases, model/data records, and the `Bin-Cao/awesome-xrd2crystal` board. The competing board still had no commit after Jul 14 and supplied no post-cutoff candidate.

Material additions and corrections:

- Added **EXPO** as a `core_solver` after its developers opened a work-in-progress documentation repository and current downloads. This corrects a longstanding omission: the catalog's categories are defined by scientific function, so an integrated classical solver belongs with full structure solvers even though the existing entries are machine-learning methods. EXPO covers peak extraction, indexing, space-group determination, reciprocal- and direct-space solution, and Rietveld refinement. Version 2.3.13 is available for Windows, Apple-silicon macOS, and two Ubuntu releases, with source and a Docker image; noncommercial use is free and commercial use is licensed. Linux and macOS need Wine for DICVOL or McMaille, and those optional indexers are unavailable in the Docker image. Sources: https://doi.org/10.1107/S0021889813013113, https://github.com/ccorrado71/expo-docs, and https://ccorrado71.github.io/expo-docs/download.html.
- Reverified the **invariant lattice-bispectrum predictor** against arXiv v2, the final Acta Crystallographica A metadata, the repository, and the Nov 9 Zenodo release. The fixed-architecture MP-20 comparison is 11.08% to 2.43% length MAPE and 12.15% to 2.45% angle MAPE, correcting the arXiv v1 values previously recorded. Inversion uses nearest-neighbor initialization followed by L-BFGS-B, not dynamic programming. The whole Zenodo release is approximately 11.7 GB, of which 8.84 GB is the prepared-data archive; dense training profiles of about 64 GB remain regenerable rather than deposited. Sources: https://doi.org/10.1107/S2053273326010284, https://arxiv.org/abs/2607.21829, https://github.com/atomicarchitects/bispectrum-xrd-ml, and https://doi.org/10.5281/zenodo.24091709.
- Added **Verifiable pXRD** as a `dataset`: two public 100-case single-phase structure-solution benchmarks, a disjoint 50-case adaptation curriculum, a 20-case inference-scaling panel, and 15 measured multiphase Precursor Genome scans with result bundles. Solvers receive a simulated pattern and reduced composition. pXRD-100 deliberately samples structures exposed to several models' training sets, while the four pXRD-ood streams make no claim of stability, synthesizability, or universal novelty. Public reference CIFs must be hidden from evaluated solvers; reproducing the agent conditions also requires a Codex login and a separately supplied DICVOL14 executable. Sources: https://github.com/sache07/verifiable-pxrd and https://doi.org/10.5281/zenodo.21285546.
- Added **Physics-informed PXRD augmentation** as a `pipeline_module`, not a structure solver, because a technical author manuscript became public even though its implementation remains unavailable. The manuscript, reported by its authors as accepted at IEEE ONCON 2026, gives Top-5 of 6/20 for the clean model, 11/20 with augmentation, and 7/20 for an input-blind class-prior baseline; the same 20 patterns informed development and are not a sealed test set. Synthetic Top-5 decreases from 82.92% to 79.63%. The primary fold-0 comparison has five augmentation-only successes and no clean-only success, reproducing the exact two-sided McNemar p = 0.0625. The repository is unlicensed, and code, checkpoints, derived arrays, and measured profiles remain unavailable; the Nov 13 external-validation protocol is preregistered but not yet evidence. Sources: https://github.com/Kishan-No1/pxrd-physics-augmentation/blob/main/paper.pdf, https://github.com/Kishan-No1/pxrd-physics-augmentation, and https://doi.org/10.5281/zenodo.24208531.
- Added the proceedings DOI for **JEPA for PXRD** without changing its simulation-only claims or missing-artifact status. Updated the **XRD-CLIP organic retrieval benchmark** because its live repository now corrects one query with three packing-equivalent CSD reference codes, while the frozen Zenodo snapshot does not; the repository also records rejection and repair of the original RSC Advances submission, so no public article supports its method claims. Sources: https://doi.org/10.1609/aaaiss.v10i1.43460, https://github.com/fronkt/xrd-clip, and https://doi.org/10.5281/zenodo.23446290.
- Updated **XRD Phase Finder** to v1.7.1. The release preserves CIF identities during library transfer, validates imported archives, clarifies search controls, and refuses quantitative fractions for nearly indistinguishable phases. A later preview-display hotfix does not change Match/Gain calculations. Source: https://github.com/ABKuznetsov/XRD_Analysis_Toolkit/releases/tag/v1.7.1.

Availability audit and unchanged resources:

- Rechecked all 188 unique catalogued external URLs after editing: 164 returned HTTP 200, two returned 202, twenty publisher/data endpoints returned anti-bot HTTP 403, and one IUCr endpoint returned rate-limit HTTP 429. The GALAXI site again failed local TLS negotiation. No link was confirmed dead; every new or replacement link returned HTTP 200 or resolved through its official API or DOI metadata.
- The approximately 11.7 GB lattice-bispectrum release and other large archives were inventoried through official metadata rather than downloaded or executed. Performance remains author-reported except for the exact McNemar calculation reproduced from the published paired outcomes.
- **QualX** remains v1.1.0. A Nov 11 source change fixes silent Windows crashes on CPUs without AVX2, but all v1.1.0 release assets predate the fix, so the catalog now records that package limitation. **rietx**, **HEXRD**, **CrystaLLM-pi**, **xrdkit**, and **PowderLine** had repository activity but no new release or material catalog claim. Their `verified_at` dates were not changed.

Candidates reviewed but not added:

- The date-bounded arXiv API returned one language-model reasoning paper containing the phrase "phase identification", one material-specific neutron study, and one molecular-dynamics phase classifier without diffraction input; none is a reusable PXRD resource. The Nov 9 AIP perspective on physics-constrained machine learning for powder diffraction was reviewed as literature, not added as a tool, model, dataset, or utility.
- **PXRD Space Group Predictor** now has MIT-licensed source and one 19.4 MB classifier checkpoint, but still has no public paper, historical candidate pools, or public predictive evaluation, and the weight license remains pending. Its only released example checks execution. The structure-producing molecular-crystal workflow uses a one-dimensional PXRD profile plus SMILES and depends on separately configured BOMLIP-CSP, academic-use-only MACE-OFF23-small, and optionally licensed CCDC software; it was not promoted to the catalog until an evaluated pathway is public. Sources: https://github.com/pic-ai-robotic-chemistry/pxrd-space-group-predictor and https://github.com/pic-ai-robotic-chemistry/pxrd-space-group-predictor/releases/tag/weights-v1.
- `fronkt/pxrd-diff` remains a Phase-0 data scaffold without model code or a license. `XinProf/XinMatch`, `XinProf/XinRefinement`, and `youngboong/DARA-Desktop` are new applications, but no publication-backed validation or stable official release establishes them as catalog resources; DARA-Desktop is also an unofficial implementation not linked by the DARA authors. The Nov 12 MYTHEN flat-field record is an instrument-specific calibration dataset outside the catalog's reusable PXRD-to-structure scope.
- Several new plotting, teaching, instrument-control, and material-specific repositories were out of scope or lacked a release-backed scientific evaluation. No Hugging Face model or dataset matching PXRD, powder diffraction, or XRD was newly released after the cutoff.

Representative discovery queries included official arXiv API searches over Nov 6-13 for `powder diffraction`, `PXRD`, `Rietveld`, `phase identification`, and diffraction-conditioned structure determination; Crossref searches for new PXRD articles and software; GitHub repository, commit, and release searches for those terms plus exact catalog repositories and known blockers; Hugging Face model and dataset searches; Zenodo searches for new PXRD records; and the competing board's commit history.

An independent Claude Opus 5.5 review received the uncommitted diff, repository policy, date range, and primary-source constraint without Codex's conclusions. It found the incorrect JEPA venue label, the missing class-prior and development-set context for the augmentation study, the EXPO version and documentation caveats, the QualX release-package limitation, and the inconsistent proposed admission of PXRD Space Group Predictor. Each finding was checked against the official manuscript, repositories, release metadata, or arXiv record and corrected; the proposed predictor entry was removed. The requested `xhigh` effort is not exposed by Claude's output; the model identity was confirmed.

Validation passed: `python3 scripts/catalog.py render`; `python3 scripts/catalog.py check` (85 resources); `python3 -m unittest discover -s tests -v` (11 passed); and `git diff --check`.

## November 13 2026 inference triage

31. **Post-catalog wrapper feasibility and duplicate audit - Nov 13 2026**
    After opening draft catalog PR #17, searched all open and closed issues, all pull requests, and repository-local wrappers by catalog ID, model name and aliases, paper identifier, upstream repository, and artifact location. The only issue is Bragglite #15. The implementation pull requests are merged wrapper PR #9 and draft Bragglite PR #16; no EXPO issue, implementation, or local wrapper exists.

- **EXPO** is technically runnable from public source or packages, but no new inference issue was opened. Its authors maintain the current EXPO 2.3.13 application, examples, and command-line, no-GUI, automatic-run, and MPI interfaces. Under the local rule for author-maintained applications, the official application is linked under "Referenced, not wrapped here" rather than duplicated. The noncommercial license, incomplete migrated documentation, and Docker indexing limitation remain explicit.
- **Bragglite** already has [issue #15](https://github.com/xyin-anl/awesome_pxrd2xtal_generation/issues/15) and draft implementation [PR #16](https://github.com/xyin-anl/awesome_pxrd2xtal_generation/pull/16). The draft reports a verified clean setup, upstream reproduction, two single-phase input modes, and a matched/control benchmark; maintainer review is pending. `main` has no Bragglite wrapper until that PR merges, so triage now records it as implementation in review rather than opening a duplicate.
- The changed lattice-bispectrum model emits lattice parameters rather than a structure. Physics-informed augmentation and JEPA are classifiers or representation learners without released implementations; Verifiable pXRD and XRD-CLIP are benchmarks; QualX and XRD Phase Finder are search-match utilities. None qualifies for a structure-generation issue. The excluded molecular **PXRD Space Group Predictor** is not a catalog entry, lacks a public predictive evaluation and licensed weights, and is specialized to molecular crystals, so it also did not trigger an issue.
- Reconsidered every blocked model. **RealPXRD-Solver** still has no release or checkpoint; **AGAPI-XRD** remains an unlicensed API-dependent reproduction repository with no standalone model; and **CrystalNet** still has no project license, release, or checkpoint. Exact repository and code searches found no official implementation or weights for **XRDiff** or **PXtal**. The **PXRDGen** Code Ocean capsule still returned HTTP 403 to the audit client. No blocker changed and no existing issue needed reopening.
- No `needs-inference` issue was created in this pass.

## November 20 2026 weekly refresh

32. **Claude primary-source and artifact audit - Nov 20 2026**
    Started from a clean checkout of `main` at the catalog merged from PR #17. Searches covered Nov 12-20, overlapping the previous cutoff by one day because the catalog records a date rather than a timestamp. Technical claims were checked against arXiv records and full text, Europe PMC full text of open-access articles, Crossref and Semantic Scholar metadata where publisher pages refused the audit client, author repositories, releases, figshare and Zenodo records, and the `Bin-Cao/awesome-xrd2crystal` board. The competing board still had no commit after Jul 14 and supplied no candidate.

Material additions and corrections:

- Added **XCAPE** as a `core_solver` with a powder-derived-input scope, because it consumes peak lists rather than measured profiles. Given a known composition, unit cell, space group, and Z, it runs a symmetry-constrained evolutionary search over Wyckoff-site configurations, relaxes candidates with the SevenNet universal interatomic potential, and selects by diffraction agreement and energy. The Nov 18 preprint reports recovering 71 of 77 database-derived structures from noise-free simulated patterns and all 12 reference structures from experimental ICDD patterns, and proposes 12 assignments for PDF entries without ICSD matches. The MIT v0.1.0 source reads its reference only from an ICDD PDF XML card or a CIF; no raw-profile input is documented. The CC BY 4.0 figshare record holds configurations and candidate structures, while ICDD and ICSD content is only identified. Sources: https://arxiv.org/abs/2611.23760, https://github.com/yslim1/XCAPE, and https://doi.org/10.6084/m9.figshare.34981633.
- Admitted **PXRD Space Group Predictor** as a `core_solver`, reversing the Nov 13 exclusion now that its evaluated pathway is public. The Nov 17 ChemRxiv preprint (Qiao et al.) describes the workflow from experimental PXRD and molecular structure: a classifier ranks ten common space groups (an eleventh, aggregate Others class is not searchable), and BOMLIP-CSP generation, MACE-OFF relaxation, and peak matching search the ranked groups in order until a candidate matches. In a retrospective evaluation of 11 molecular-crystal systems, nine candidate sets contained the experimental packing, with a 97.9% median cost reduction relative to exhaustive search over 22 space groups. The preprint full text returned HTTP 403 to every audit client, so these claims come from the abstract registered with Crossref and from the repository's manuscript-to-code map; the repository's author matches the preprint's first author. The weight license is still pending, MACE-OFF23-small is academic-use only, and the candidate pools are not public. Sources: https://doi.org/10.26434/chemrxiv.15012291/v1 and https://github.com/pic-ai-robotic-chemistry/pxrd-space-group-predictor.
- Added **COF-PEAK** as a `dataset`: 11,445 covalent organic framework PXRD curves digitized from figures in 2,370 papers by a vision language model plus classical computer vision, of which 7,558 are in the clean admission class. Against hand digitization of 60 panels, the preprint reports a median peak-position difference of 0.07 degrees. Curves carry source DOIs but no structure labels. Code is MIT and data CC BY 4.0. Sources: https://arxiv.org/abs/2611.23680, https://github.com/AaronG211/pxrd_PEAK, and https://github.com/AaronG211/pxrd_PEAK/releases/tag/data-2026-11-11.
- Corrected **hMOF-100 / hMOF-400**. The catalog gave their sizes as 100 and 400, but in the XtalNet paper those numbers are the maximum atoms per unit cell. The benchmarks hold 73,332 / 9,117 / 9,081 and 109,836 / 13,730 / 13,729 train/validation/test structures, and the hMOF-400 generation test used 3,220 randomly chosen structures. The paper link was added. Source: Europe PMC full text of https://doi.org/10.1002/advs.202410722.
- Replaced the **EXPO** documentation and download links. The documentation repository moved from `ccorrado71` to `iccnr-xtal` on Nov 18, and both old GitHub Pages addresses now return HTTP 404; the migration notice the Nov 13 entry described was removed on Nov 16. Sources: https://github.com/iccnr-xtal/expo-docs and https://iccnr-xtal.github.io/expo-docs/download.html.
- Added the Nov 12 arXiv preprint to **Verifiable pXRD**, noting that its 200-problem "pXRD-Bench" is unrelated to the catalogued PXRD-Bench corpus. Source: https://arxiv.org/abs/2611.17539.
- Corrected **XRDiff**, recorded since Oct 5 as having no public code. Its arXiv preprint names `learningmatter-mit/xrdiff` as the code and data location, and that MIT repository, created on Oct 24, was public at this audit; the Nov 13 pass did not report it. The repository provides DiffCSP-based training, evaluation, and GSAS-II Rietveld ranking for the 148-structure RRUFF benchmark. It releases no trained checkpoint, and its datasets are announced for a Zenodo record that is not yet linked. Sources: https://arxiv.org/abs/2606.14003 and https://github.com/learningmatter-mit/XRDiff.
- Updated **DeltaXRDbench** to v1.1.0, which adds 7,500 simulated Co, Mo, Cr, Fe, and Ag Kα patterns for the MP500 structures and mixtures (69,544 patterns in total); **XRD Phase Finder** to v1.7.2, now current on Linux as well; and **rietx** to v1.12.0, whose Le Bail convergence and weighting changes can alter fitted values. XRD Phase Finder's repository cites a forthcoming Journal of Applied Crystallography DOI that did not resolve, so no article link was added. Sources: https://github.com/DeltaGanjiang/deltaxrdbench/releases/tag/v1.1.0, https://github.com/ABKuznetsov/XRD_Analysis_Toolkit/releases/tag/v1.7.2, and https://github.com/yue-here/rietx/releases/tag/v1.12.0.

Bounded reverification of the 15 oldest entries:

- Rechecked CrystalNet, Crystalyze, PXRDnet, PXRDGen, DiffractGPT, Uni3DAR, XRDSol, RealPXRD-Solver, XQueryer, hMOF-100 / hMOF-400, the XRDSol benchmarks, SimXRD-4M, SIMPOD, the RealPXRD-Solver corpus, and the AlphaDiffract corpus against arXiv records and full text (including Uni3DAR v3 and RealPXRD-Solver v2), Europe PMC full text, or registered abstracts. Apart from hMOF, every recorded number matched its source. `verified_at` was advanced for these entries except **CrystalNet**: its abstract confirms the 93.4% SSIM figure, but the publisher page returned HTTP 503 throughout the audit, so the 74.1% trigonal figure could not be rechecked. Its repository still has no license or release.
- The **PXRDGen** article still names the MIT Code Ocean capsule as its code and data source; the capsule again returned HTTP 403 to the audit client and was not confirmed either live or dead.

Availability audit and unchanged resources:

- Checked all 64 catalogued GitHub repositories for transfers and for releases after Nov 12. Only `ccorrado71/expo-docs` had moved. New releases were limited to DeltaXRDbench, XRD Phase Finder, rietx, and the physics-informed augmentation repository. The last of these published only hashes for its preregistered external validation (an amendment and blind prediction hashes, both on Nov 20); no result is public yet, so its entry is unchanged. QualX, XDecomposer, HEXRD, GSAS-II, PowderLine, and AtomGPT had commits but no release or material change.
- Every new or replacement link returned HTTP 200 or 202, except the ChemRxiv DOI (anti-bot HTTP 403); that DOI is registered with Crossref and OpenAlex. The Wiley link added to hMOF is the same URL the XtalNet entry already uses; it returned anti-bot HTTP 403.

Candidates reviewed but not added:

- Deferred, not rejected: **PXRD-CompleteSetBench** (`NSNJ1/pxrd-complete-set-bench`, created Nov 19) is an MIT/CC BY 4.0 benchmark for complete phase-set retrieval over 1,921 measured multiphase queries. Its executable input is a frozen table of precomputed candidate scores rather than PXRD profiles, which must be regathered from six source publications, and its accompanying manuscript is not yet public; it should be reconsidered at the next pass with that documentation. **AiMat-DRX**, a JAX differentiable Rietveld engine on Zenodo, is in scope as a refinement utility, but its only evaluation is a manuscript under submission bundled in a one-day-old reproduction archive; it was deferred one pass to see whether the article or a maintained release appears, following the treatment of other new unpublished tools. **POWDOK** (guest-centred refinement of confined molecules) has a Zenodo software record with no files, so there was no artifact to verify.
- The Nov 12 continual-learning preprint for two-dimensional XRD classifies only body-centered cubic, face-centered cubic, and hexagonal close-packed metal patterns from detector images, and its repository has no license; it is not a reusable PXRD-to-structure resource. The Nov 13 crystal-structure-prediction survey was read as literature. The Nov 18 constrained crystal-structure-prediction article in Crystal Growth & Design uses lattice parameters indexed from PXRD to narrow organic searches, but the audit found no public implementation, and the publisher page refused the audit client. The Nov 7 Chemical Engineering Science article on reciprocal-space PXRD structure identification exposed no abstract or artifact to the audit client; it is recorded for the next pass.
- **Eir** (bond-valence screening of CIFs) and **TAL** (single-crystal visualization) do not consume PXRD. **Völva** (crystallite size and microstrain from line broadening) and `bolevin/rietesd-demo` (correcting Rietveld standard uncertainties) analyze profiles for microstructure or error estimates rather than structure. `yrousselin/gsasii-phasematch`, a five-day-old GSAS-II search-match plugin, documents only an installation test and no evaluation; a synchrotron baseline-correction tool and beamline-specific Igor macros are preprocessing or instrument-specific. **EasyDiffraction**, which published a new Zenodo release, is an established powder and single-crystal refinement package and a PowderLine backend. It is an in-scope omission that predates this window, flagged for the next pass rather than added unverified. No relevant Hugging Face model, dataset, or Space was created in the window.

Representative discovery queries included official arXiv API searches over Nov 12-20 for `powder diffraction`, `PXRD`, `powder X-ray`, `Rietveld`, `phase identification`, `XRD` with machine-learning, generative, language-model, and structure-determination terms, `diffractogram`, and `space group` with `diffraction`; Crossref bibliographic searches restricted to records indexed Nov 12-20; GitHub repository searches for repositories created since Nov 12 matching PXRD, powder diffraction, XRD structure, Rietveld, and phase-identification terms, plus release and transfer checks of every catalogued repository; Hugging Face model, dataset, and Space searches; Zenodo searches for PXRD, powder diffraction, XRD, and Rietveld records created since Nov 12; and the competing board's commit history.

An independent Codex (OpenAI) review received the uncommitted diff, the scope rule, and verbatim primary-source excerpts, without the auditor's conclusions, and a second round checked the fixes and the later XRDiff correction. It confirmed the headline numbers and found that XCAPE consumes peak lists and so belongs under powder-derived input; that COF-PEAK keeps 204 model-derived calculated curves and needs its absolute-angle and 2θ-coverage cautions; that the predictor's aggregate Others class cannot be searched; that Linux is the predictor's only tested platform, not a requirement; that rietx's retry condition and XRDiff's public-release date were overstated; and that several exclusion reasons went beyond the written scope rule. Each was checked against the sources and corrected, and the affected candidates are now recorded as deferred with rule-based reasons. Its remaining point, that excerpts for the deferred candidates were not supplied to it, concerns the review packet; those records were read directly in this audit.

Validation passed: `python3 scripts/catalog.py render`; `python3 scripts/catalog.py check` (88 resources); `python3 -m unittest discover -s tests -v` (11 passed); and `git diff --check`.

## November 20 2026 inference triage

33. **Post-catalog wrapper feasibility and duplicate audit - Nov 20 2026**
    After opening draft catalog PR #18, searched all open and closed issues, all pull requests, and repository-local wrappers for `XCAPE`, `xcape`, `yslim1`, arXiv `2611.23760`, and the upstream repository. No existing issue, pull request, or wrapper matched.

- **XCAPE** is eligible for a wrapper: it targets general inorganic materials, its source and the SevenNet potential package are public under MIT, and it has a command-line entry point. Opened [issue #19](https://github.com/xyin-anl/awesome_pxrd2xtal_generation/issues/19) (`needs-inference`). Open points recorded there: XCAPE reads its reference only from an ICDD PDF XML card or a CIF and needs the known cell, space group, and Z, so a wrapper must define a user-pattern input path that does not leak reference coordinates; the SevenNet checkpoint's size, checksum, and license and the inference hardware are not yet established.
- The **PXRD Space Group Predictor** handles molecular crystals only (PXRD plus SMILES), its classifier weights have no license yet, and full runs need BOMLIP-CSP and the academic-use MACE-OFF23-small potential; it is recorded under "out of focus" without an issue.
- **XRDiff**'s blocker changed: paper-linked MIT training and evaluation code is public, but no trained checkpoint is released and its datasets are announced for a Zenodo record not yet linked. **RealPXRD-Solver**, **PXRDGen**, **AGAPI-XRD**, **CrystalNet**, and **PXtal** are unchanged. Bragglite draft PR #16 was not touched.

## November 27 2026 weekly refresh

34. **Claude primary-source and artifact audit - Nov 27 2026**
    Started from a clean checkout of `main` at the merge of PR #16. Searches covered Nov 18-27, overlapping the previous cutoff by two days. Technical claims were checked against arXiv records and full text, Nature and Europe PMC full text, Crossref and OpenAlex metadata where publisher pages refused the audit client (Cloudflare challenges at Wiley, ACS, OUP, IUCr, and Elsevier), author repositories, releases and commits, Zenodo records and their files, Hugging Face cards, and the `Bin-Cao/awesome-xrd2crystal` board. The competing board still had no commit after Jul 14 and supplied no candidate.

Material additions and corrections:

- Added **EasyDiffraction** as a `utility` with multimodal scope, closing the omission flagged on Nov 20. It calculates diffraction patterns from a structural model and fits the model to powder or single-crystal, neutron or X-ray data, including magnetic structures, through browser and desktop applications, a Python package, and a command line, and its tutorials include constant-wavelength X-ray powder refinements. The official site now links the `enhantica/edi` monorepo (created Nov 10) as its source, and the Python tutorial refines the Rietveld round robin's laboratory Cu Kα PbSO4 pattern to Rwp 8.40% (reduced χ² 2.98); its v2026.11.31 release (Nov 25) is archived under the Zenodo software record the project asks users to cite. The source is BSD-3-Clause and the built application GPL-3.0. The PyPI package is still 0.21.1 (Sep 22) from `easyscience/diffraction-lib`, the version PowderLine pins. Sources: https://github.com/enhantica/edi, https://easydiffraction.org/about/citation/, https://doi.org/10.5281/zenodo.24538371, and https://pypi.org/project/easydiffraction/, https://easydiffraction.org/python/tutorials/cases/pd-xray-cwl_pbso4-lab/, and the PowderLine README.
- Corrected **Ab-PXRD-Solver**. The catalog cited "demonstrations on complex or noisy experimental cases", but neither arXiv version reports an evaluation on a measured pattern; the worked example is Eu3Al2O7 and the large test uses 1,136 MP-20 structures drawn from the 1,156 top-20 failures shared by PXRDGen and Uni-3DAR, excluding 2D monolayer and triclinic cases. With the space group inferred, the reported success rates are 100% (cubic), 99.2% (hexagonal), 98.1% (trigonal), 98.4% (tetragonal), 94.0% (orthorhombic), and 60.1% (monoclinic), at minutes to hours per structure on one CPU. Source: https://arxiv.org/html/2605.24594v2.
- Corrected **XRed**. After an Aug 1 commit its CSV pattern files fell from 186 to three and its CIFs from 42 to six, leaving three two-phase titanium and titania examples, and the README now says the project has ended and the data moved to an Xchange site. That site could not be verified from the audit network, so no link was added. Source: https://github.com/WPEM/XRED (commit `9167266`).
- Corrected **opXRD** links. The Zenodo link pointed to version 4 of 9; it now uses the concept DOI the paper cites. The paper was published online in Advanced Intelligent Discovery 2(2) on 2025-06-20, now linked beside the KITopen copy. The latest Zenodo version is a single 1.40 GB archive whose pattern count was not recounted. Sources: https://doi.org/10.5281/zenodo.14254270, https://doi.org/10.1002/aidi.202500044, and https://publikationen.bibliothek.kit.edu/1000182521.
- Updated **XRDiff**: its Alex-MP-20-Poly and OQMD-Poly splits, the RRUFF-148 test set, and the RRUFF calibration set were released on Nov 26 as a 3.7 GB CC BY 4.0 Zenodo archive, now linked. No trained checkpoint is released. Sources: https://doi.org/10.5281/zenodo.24571197 and https://github.com/learningmatter-mit/XRDiff.
- Updated **XRD-CLIP organic retrieval benchmark** to its version 2 deposit (Nov 20), which applies the label corrections the previous entry said were missing from Zenodo, re-simulates 37 disordered CSD library entries with occupancies, adds a space-group-aware model, and reruns the critic2 re-rank; version 1 stays available. The corpus list in the deposit holds 308,862 CSD reference codes (309,080 library entries with the external set's 218 additions), replacing the earlier 308,861; 196 identified patterns, 188 CSD queries, and 19 external patterns were counted from the deposit files. Source: https://doi.org/10.5281/zenodo.24407260.
- Updated **XRD Phase Finder** to v1.7.4 (Nov 25), which adds Le Bail refinement of the accepted phases' cells and profiles, Rwp and convergence reporting, and phase fractions from the refined cells without changing the published Match/Gain formulas. The cited Journal of Applied Crystallography DOI (10.1107/S1600576726011489) still returned HTTP 404. Source: https://github.com/ABKuznetsov/XRD_Analysis_Toolkit/releases/tag/v1.7.4.
- Added the paper-reproduction repository to **CrystaLLM-π**: since v2.0.0 (Sep 29) the paper notebooks, configurations, and Prepend/Raw baselines live in `C-Bone-UCL/CrystaLLM-pi-paper`, and the published MP-20 numbers correspond to the `benchmark` screening profile rather than the main repository's `application` default. The wrapper pins an earlier upstream commit and is unaffected. Source: https://github.com/C-Bone-UCL/CrystaLLM-pi/releases/tag/v2.0.0.
- Updated **EXPO** to 2.3.15 (Nov 24), now also packaged for Ubuntu 26.04. Version 2.3.14 rescales counts under the SCALE directive to start at zero, returns simulated annealing to the unweighted scale factor used before 2.3.13, and changes low-angle background handling in intensity extraction, so results can differ from 2.3.13. Sources: https://iccnr-xtal.github.io/expo-docs/download.html and https://iccnr-xtal.github.io/expo-docs/changelog.html.
- Refined the **Dara** artifact note: BGMN files are bundled with the developers' permission, COD structures can be fetched online or read from a local copy, and ICSD use needs a local folder of downloaded ICSD CIFs. Source: https://github.com/CederGroupHub/dara (`docs/index.md`, `src/dara/structure_db.py`). Recorded in **XQueryer simulated database** that the simulated dataset is distributed through a OneDrive share and that a May 12 release adds an RRUFF database file. Source: https://github.com/Bin-Cao/XQueryer.

Bounded reverification of the 15 oldest entries:

- Rechecked CrystalNet, the XQueryer simulated database, PowBase, XRed, Ab-PXRD-Solver, XtalNet, CrystaLLM-π, PhaseDifformer, XRDStudio, CrySTARNet, Dara, AIF, RAPID, XRDBench, and opXRD. A same-family subagent read the sources first, and every correction above and the CrystalNet and CrystaLLM-π numbers were then reopened by the auditor. The CrystalNet trigonal figure the Nov 20 pass could not reach is confirmed in the Nature full text ("average value 0.741"). CrySTARNet still has no paper or preprint in arXiv, Crossref (0 results), or Europe PMC searches. The other entries' numbers and claims matched their sources.
- Also reverified **EXPO**, **AutoXRD**, and **AlphaDiffract**, the last two because their arXiv records were revised on Nov 24 and Nov 25: the v2 abstracts repeat every catalogued number (57.8, 61.9, and 53.7 over 1,340 runs; 81.7% and 66.2% on RRUFF). AutoXRD still has no license or tag.

Availability audit and unchanged resources:

- Checked all 61 catalogued GitHub repositories for transfers, archiving, releases, and commits since Nov 19. None moved or was archived. New releases were limited to XRD Phase Finder and the physics-informed augmentation repository, whose Nov 20 tags publish only preregistration hashes; that entry is unchanged. Commits to rietx, QualX, HEXRD, COF-PEAK (which now cites its arXiv preprint), and AutoXRD changed no catalogued claim.
- Every new or replacement link returned HTTP 200 or a DOI redirect, except the Wiley DOI for opXRD, which returns a Cloudflare challenge; it is registered with Crossref.

Candidates reviewed but not added:

- Deferred again: **PXRD-CompleteSetBench** published seven releases between Nov 19 and Nov 27 (now v0.8.0, with a Zenodo DOI), but its executable input is still a frozen table of precomputed candidate scores and no manuscript is public. **AiMat-DRX** produced neither an article nor a release after v1.5.1 (Nov 17), so it stays out until one appears. **POWDOK**'s Zenodo record still has no files. The Nov 7 Chemical Engineering Science article (10.1016/j.ces.2026.125532) again exposed no abstract, and no artifact was found.
- Created in the window, too new or undocumented to admit, and recorded for the next pass: `CynthiaUkagha/xrd-bench` (synthetic phase-identification traps over nine materials) and `CynthiaUkagha/phasemapper` (shift-aware NMF phase mapping on a simulated library), both created Nov 21 with only their author's own simulated evaluation; `smgjch/xrd_inverse` (PXRD-LatticeBench, a simulated two-prototype lattice-inversion pilot with Apache-2.0 data on Hugging Face and an unlicensed repository); `Xiaoxu-Han/xrd-rietveld-refinement`, an MIT GSAS-II staged-refinement procedure published the day of the audit whose only evaluation is a fit to GSAS-II tutorial data; **Wavenum**, a Raman, FTIR, and XRD mineral-identification workbench first released Nov 20; and `jliu-science/XRD-data-bridge`, a lossless format converter without a scientific evaluation.
- Not in scope or not reusable: **XRD-VEC DB** (6.6M simulated pairs on Hugging Face) documents no evaluated PXRD workflow. The xrdcif skill is an unlicensed client for a credit-metered retrieval service. T&T Le Bail Lab is a browser research preview whose repository holds only all-rights-reserved built files. `cheminfo/xrd-analysis` v2.0.0 parses files and simulates patterns from structures with no named PXRD workflow. The two-archive holdout audit on Zenodo (24410415) is the analysis companion of an unpublished study of public mixture archives, one of which is already catalogued. Size-strain, single-crystal, neutron single-crystal, SAED, HEDM, and Raman-only repositories were outside scope. The only new arXiv papers in scope were XCAPE and COF-PEAK, already added on Nov 20.

Representative discovery queries included official arXiv API searches over Nov 18-27 for `powder diffraction`, `PXRD`, `powder X-ray`, `Rietveld`, `phase identification`, `XRD` with machine-learning, generative, language-model, and crystal-structure terms, `diffractogram`, `space group` with `diffraction`, and keyword scans of all cond-mat.mtrl-sci and physics.chem-ph submissions in the window; version checks of all 32 catalogued arXiv papers; Crossref bibliographic searches; GitHub repository searches for repositories created since Nov 19 matching PXRD, powder diffraction, powder XRD, Rietveld, Le Bail, phase identification, search-match, and crystal-structure terms; Hugging Face model, dataset, and Space searches; Zenodo searches for PXRD, powder diffraction, powder X-ray, Rietveld, XRD, Le Bail, and diffractogram records created since Nov 19; and the competing board's commit history.

An independent Codex (OpenAI) review received the uncommitted diff, the scope rule, and verbatim excerpts of the primary sources for every changed claim, without the auditor's conclusions. It confirmed the changed numbers and found that the XRed removal was stated as 186 files removed rather than a fall from 186 to three; that XRD-CLIP's checkpoint wording overgeneralized and its manuscript-status remark was unnecessary; that XRD Phase Finder's phase-fraction calculation is separate from its Le Bail refinement; that Dara's ICSD requirement is a local CIF folder, with no license term stated in its code; and that EasyDiffraction's admission needed an evaluated pathway, its migration a primary source, and its PowderLine link evidence beyond this catalog. Each point was checked against the sources and corrected; the EasyDiffraction entry now cites its PbSO4 round-robin refinement and PowderLine's README, and the checkpoint absence for XRDiff (no releases, no Hugging Face model) and the absence of a measured-pattern test in Ab-PXRD-Solver's arXiv v1 were rechecked directly. Its remaining points, that excerpts were not supplied for unchanged entries, exclusions, and catalog-wide link and release checks, concern the review packet; those records were read directly in this audit, by the auditor or, for the unchanged entries among the 15 oldest, by the same-family subagent.

Validation passed: `python3 scripts/catalog.py render`; `python3 scripts/catalog.py check` (89 resources); `python3 -m unittest discover -s tests -v` (11 passed); and `git diff --check`.

## November 27 2026 inference triage

35. **Post-catalog wrapper feasibility and duplicate audit - Nov 27 2026**
    No `core_solver` or structure-producing pipeline module was added this week. EasyDiffraction is a refinement utility, and the Ab-PXRD-Solver and CrystaLLM-π changes concern already wrapped models. Searched all open and closed issues and pull requests and the repository-local wrappers for `XRDiff`, `xrdiff`, `learningmatter`, `EasyDiffraction`, and `Ab-PXRD`; nothing matched apart from the existing wrappers.

- **XRDiff**'s blocker changed: its training and RRUFF evaluation splits are now public on Zenodo, but no trained checkpoint is released, so it stays blocked; a wrapper would have to train the model first, which `inference/AGENTS.md` places out of scope. No issue was opened.
- **XCAPE** ([issue #19](https://github.com/xyin-anl/awesome_pxrd2xtal_generation/issues/19)) had no upstream commit since the issue was opened. **RealPXRD-Solver**, **PXRDGen**, **AGAPI-XRD**, **CrystalNet**, and **PXtal** are unchanged.

## December 4 2026 weekly refresh

36. **Claude primary-source and artifact audit - Dec 4 2026**
    Started from a clean checkout of `main` at the merge of PR #20. Searches covered Nov 24-Dec 4, overlapping the previous cutoff by three days. Technical claims were checked against arXiv records and full text, the open-access Clays and Clay Minerals article, Crossref and OpenAlex metadata, author repositories, releases and commits, Zenodo records and the files they hold, and the `Bin-Cao/awesome-xrd2crystal` board, which still had no commit after Jul 14 and supplied no candidate.

Material additions and corrections:

- Added **RockJockML association analysis** as a `pipeline_module`. The Clays and Clay Minerals article (Evans et al., published online Nov 27) weights forward full-pattern-summation phase picking by mineral co-occurrence mined from the Mineral Evolution Database; on simulated patterns and three sets of prepared mixtures it reports better next-mineral selection than correlation alone, a higher share of minerals found in a four-mixture set, and fewer false positives but no gain in minerals found on the RockJock practice and Reynolds Cup sets; larger weights favor fewer false positives and smaller weights more correct identifications. Both linked datasets are CC BY 4.0. Its beta web application on a Brigham Young University server did not respond, and no source code was found. Its data-availability statement names the concept record of the catalogued mineral-mixture deposit as the empirical input patterns, so that entry now links the article while noting that the deposit's own deep-learning manuscript is still unpublished. Sources: https://doi.org/10.1017/cmn.2026.10061, https://doi.org/10.5281/zenodo.17109480, and https://doi.org/10.5281/zenodo.23692858.
- Updated **PXRD-Bench**: on Dec 4 the repository began shipping its measured evaluation sets with presets, RRUFF-148 as supplied by the XRDiff authors (split by PXRD-Bench into 48 validation and 100 test records) and opXRD CNRS and HKUST records (40 validation and 83 test records up to 52 atoms; 24 and 56 up to 20 atoms); the XRDiff archive and opXRD release list CC BY 4.0, while RRUFF states no standardized data license, and the two-phase mixture inputs are still not distributed. The corpus size, training split, Cu Kα 5-90° simulation, two-phase counts, and licensing were reverified in the arXiv full text and repository. Source: https://github.com/dongyeop3813/PXRD-Bench (commit `61401e8`).
- Updated **Physics-informed PXRD augmentation**: on Dec 4 the repository released the training, scoring, and analysis code under MIT in `code/`, with Kishan Paschapur's single-author journal extension submitted to the Journal of Applied Crystallography that re-tests the result on a preregistered cohort of 1,759 measured opXRD and RRUFF patterns (count read from the cohort archive); its checkpoints, cohort manifest, and predictions are a CC BY 4.0 Zenodo record, now linked. The extension manuscript is not public, so no result from it is catalogued; the repository root still has no license, and the conference result's numbers are unchanged. Sources: https://github.com/Kishan-No1/pxrd-physics-augmentation/releases/tag/journal-submission and https://doi.org/10.5281/zenodo.24844357.
- Updated **XRD-CLIP organic retrieval benchmark**: a ChemRxiv preprint was posted on Nov 25, replacing the catalog's remark that no public article page existed, and version 3 of the deposit (Dec 4) adds a model trained on the open COD replica alone, with its CC BY 4.0 checkpoint, and per-pattern ranks for XtalNet's hMOF-400 checkpoint used as released; the other archives are identical to version 2. Sources: https://doi.org/10.26434/chemrxiv.15012789/v1 and https://doi.org/10.5281/zenodo.24819139.
- Renamed **topas-editor / TOPilot** to **topas-editor / TopasAId**, following arXiv version 2 and skill v1.3.0 (Dec 2), and moved its release link to v1.3.0, whose integrated menu wizard and prompt lists need topas-editor 2.1.0 or later. Sources: https://arxiv.org/abs/2610.23512 and https://github.com/johnsoevans/topas-inp-writer/releases/tag/v1.3.0.
- Updated **rietx** to 1.13.0 (Nov 29): default plans now stop when no parameter would move by 0.1 esd, Le Bail partitioning reaches its fixed point (answers move by up to 0.66 esd), parameters the data do not determine get no esd, and 1.12.0 cannot open files 1.13.0 writes. Source: https://github.com/yue-here/rietx/releases/tag/v1.13.0.
- Updated version facts for **EasyDiffraction** (releases renumbered by year and sequence from v26.17, published Nov 28, latest v26.18 on Dec 1, with wheels attached to each GitHub release; PyPI still at 0.21.1) and **XRD Phase Finder** (releases through 1.7.7 change the interface and project handling, and 1.7.7 also keeps measured intensities under plot normalization and independent axes in nearly cubic cells during indexed refinement; its cited Journal of Applied Crystallography DOI still returned 404). These two entries keep their earlier `verified_at` dates because their other claims were not reopened. Sources: https://github.com/enhantica/edi/releases and https://github.com/ABKuznetsov/XRD_Analysis_Toolkit/releases.
- Added to **GSAS-II** that a Nov 30 report by Reeves-McLaren (data and code on Zenodo) found two errors in the unit-cell standard uncertainties reported by v5.11.0 (revision 5849), and that the developers committed fixes to lattice-parameter derivatives and these uncertainties the same day (`cf4048d`) before tagging v5.11.1 (revision 5850). The report says `cf4048d` lacked two parts of the correction, in `getCellSU` and in `getCellEsd` for rhombohedral axes; a follow-up commit (`7054de2`) changed both functions before the tag, but whether it completes them was not checked. Sources: https://doi.org/10.5281/zenodo.24691838 and https://github.com/AdvancedPhotonSource/GSAS-II/commits/main.
- Corrected **AGAPI-XRD**'s inputs: the chemical formula or element set is required, not optional. The paper's Fig. 1 says "an experimental powder XRD pattern and chemical formula/elements are submitted", and the API documentation marks `formula` as required. Sources: https://arxiv.org/abs/2607.08890 and https://atomgpt.org/xrd.
- Added **HyPhID**'s ECML PKDD 2026 chapter (Lecture Notes in Computer Science, published Oct 17), found through Crossref; the chapter is paywalled, so the catalogued numbers still cite the preprint. Source: https://doi.org/10.1007/978-3-032-37679-4_31.
- Corrected **RRUFF**: rruff.info now redirects permanently to the official rruff.net portal instead of the unrelated Gale Crater database, and the portal answers automated clients with a human-verification page, so its contents were not reverified. Recorded that the **MatDiffract** service did not respond on Dec 4. Added the **deCIFer** checkpoint and data archive cited by its paper (the repository's wrapper already downloads its checkpoint from there). Source: https://doi.org/10.17894/ucph.09053d97-19e9-437f-8256-ddfb410dff45.

Bounded reverification of the 15 oldest entries:

- Rechecked ChatXRD, RRUFF, xrdkit, AGAPI-XRD, AIdex-R2, CHILI-3K/100K, COD, deCIFer, GSAS-II, HyPhID, JARVIS-DFT/JARVIS-XRD, MatDiffract, MP-20-PXRD, opXRD-HKUST, and PhiGen. A same-family subagent read the sources first, and the auditor reopened every source behind a change above and spot-checked the AGAPI-XRD numbers in the arXiv text. Their other claims matched the sources and their dates were advanced, except for two entries that keep their old dates: ChatXRD, whose Wiley full text refused the audit client (the Crossref abstract still supports the accuracy and R² ranges, and the Zenodo record is unchanged), and COD, whose site timed out from the audit network while an official mirror responded. The PhiGen main text states a reference-selected best-of-10 protocol for its 210-space-group comparison but does not restate it for the zeolite powder benchmark; the entry makes no claim either way and was left unchanged.
- Also reverified **PXRD-Bench**, **Physics-informed PXRD augmentation**, **XRD-CLIP organic retrieval benchmark**, **topas-editor / TopasAId**, and **rietx**, whose upstream records changed this week. RockJockML association analysis was verified from its article and data records on the day of the audit.

Availability audit and unchanged resources:

- Checked all 70 catalogued GitHub repositories for transfers, archiving, releases, and commits since Nov 26. None moved or was archived. Releases outside the entries above were limited to CrystaLLM-pi-paper v3.0.0 (Nov 30), a re-release of the paper reproduction code that changes no catalogued claim. Commits to HEXRD (calibration fit reports and texture functions), AutoXRD, EXPO's documentation, and XRDiff changed no catalogued claim, and no blocked model released a checkpoint.

Candidates reviewed but not added:

- Deferred: **CrystalDB** v1.0 (Zenodo 24652819, Nov 30), 3,760 measured powder profiles from COD, RRUFF, POWBASE, opXRD, and Dara with 62,986 reference CIFs and four powder tasks (phase character, 1,297 records; crystal system, 1,518; indexing, 1,514; PXRD-CIF reference pairs, 1,518). Counted from the checksum-verified download, the pair task holds 797 COD, 700 RRUFF, 19 POWBASE, and 2 opXRD profiles, 664 strict and 854 conditional. Its dataset cards state that no algorithm, training, performance evaluation, or split is supplied, and no paper was found, so it does not yet show the evaluated PXRD pathway the scope rule requires; it carries no overall license, POWBASE material is restricted to noncommercial use without data massaging, and the cards say RRUFF and POWBASE redistribution permission is unverified. It is recorded for admission once a benchmark or paper evaluates a PXRD workflow on it.
- Created in the window, too new or undocumented to admit, and recorded for the next pass: **NaturalPhaseBench** (`NSNJ1/naturalphasebench`, Nov 30), the successor to the deferred PXRD-CompleteSetBench, which ships manuscript PDFs in the repository but still evaluates a table of precomputed candidate scores and does not redistribute the measured spectra, with no preprint found; **AlphaDiffract-OpenEns10** (`ShaneLogic/AlphaDiffract-OpenEns10`, Dec 2), an unlicensed third-party ten-model AlphaDiffract ensemble trained on Materials Project and COD with only a repository technical report; and **PorousXRD** (`owenxyzhang-seseTJ/PorousXRD`, created on the day of the audit), a BSD-3-Clause MOF and COF hypothesis-comparison and fragment-search tool around GSAS-II whose only demonstration is a synthetic two-site pattern.
- Deferred again: PXRD-CompleteSetBench (no release after v0.8.0), AiMat-DRX (no article or release after v1.5.1), POWDOK (Zenodo record still without files), the Nov 7 Chemical Engineering Science article (no abstract or artifact), `CynthiaUkagha/xrd-bench`, `CynthiaUkagha/phasemapper`, `smgjch/xrd_inverse`, and `Xiaoxu-Han/xrd-rietveld-refinement` (no substantive change). **Wavenum** now has a Zenodo software record (v0.12.7, MIT) but still no evaluation.
- Not in scope or not reusable: T&T Le Bail Lab's new public repository (`yidong970706-star/le-bail-lab-public`) still holds only all-rights-reserved built files. `BrookZeng2023/xrd-practical` and AprXRD are front ends to GSAS-II and QualX validated only on bundled or synthetic examples. The Zenodo companion "Paired oracle floors and diffraction-blind controls" (24641221, version 2) supports a manuscript under submission. The Materials & Design MAX-phase and MXene XRD atlas, the coal-ash XRD and FTIR kernel extreme-learning-machine article, and the dynamic-compression powder-intensity methods article exposed no evaluated reusable PXRD-to-structure resource. Hugging Face spaces `HuggingFriends/agentic-xrd-demo` (a course demonstration) and `basharalbaz/materials-sem-xrd-analyzer`, SAED (INRIMA), polarized-neutron (CrysPy), HEDM, grazing-incidence, single-crystal, SAXS, and size-strain resources were outside scope. The arXiv window contained no new in-scope paper.

Representative discovery queries included official arXiv API searches over Nov 24-Dec 4 for `powder diffraction`, `PXRD`, `powder X-ray`, `Rietveld`, `Le Bail`, `phase identification` with `diffraction`, `XRD` with machine-learning, generative, crystal-structure, and agent terms, `diffractogram`, `space group` with `diffraction`, and `diffraction pattern` with `neural network`, plus keyword scans of cond-mat.mtrl-sci, physics.chem-ph, and physics.comp-ph submissions; Crossref bibliographic searches of records created since Nov 24; GitHub repository searches for repositories created since Nov 25 matching PXRD, powder diffraction, powder XRD, powder x-ray, Rietveld, Le Bail, phase identification, search-match, XRD, x-ray diffraction, and diffractogram terms; Hugging Face model, dataset, and Space searches; Zenodo searches for PXRD, powder diffraction, powder X-ray, Rietveld, XRD, Le Bail, diffractogram, and phase identification records created since Nov 25; and the competing board's commit history.

An independent Codex (OpenAI) review received the uncommitted diff, the scope rule, and verbatim excerpts of the primary sources for every changed claim, without the auditor's conclusions. Its points were checked against the sources. Adopted: CrystalDB lacked the evaluated pathway the scope rule requires and was deferred; RRUFF's terms were wrongly folded into PXRD-Bench's CC BY 4.0 statement, and its split counts are PXRD-Bench's assignments; POWBASE also forbids data massaging; the augmentation journal extension is single-author; the GSAS-II fix commit lacked two parts at the time of the report; the TopasAId wizard needs topas-editor 2.1.0; XRD Phase Finder 1.7.7 changes intensity handling and nearly cubic cell refinement; the RockJockML result conflated small and large weights and omitted its data licenses; EasyDiffraction v26.17 was published Nov 28. Not adopted, with reasons: the RockJockML 16-pattern count and its difference-pattern correlation are stated in the article's methods ("yielding 16 total patterns"; "the correlation between each individual mineral pattern in the database and the difference pattern"), which the review packet had truncated; the date advances for the unchanged reverified entries rest on the same-family subagent's source reads, which the packet did not include; and EasyDiffraction and XRD Phase Finder keep their earlier dates because their other claims were not reopened.

Validation passed: `python3 scripts/catalog.py render`; `python3 scripts/catalog.py check` (90 resources); `python3 -m unittest discover -s tests -v` (11 passed); and `git diff --check`.

## December 4 2026 inference triage

37. **Post-catalog wrapper feasibility and duplicate audit - Dec 4 2026**
    No `core_solver` or structure-producing pipeline module was added or materially changed this week: RockJockML association analysis identifies phases without producing structures, the augmentation study classifies space groups, and the AGAPI-XRD and deCIFer changes correct inputs and link an already wrapped checkpoint. Searched all open and closed issues and pull requests and the repository-local wrappers for `CrystalDB`, `RockJock`, `AGAPI`, and `XRDiff`; nothing matched apart from the existing wrappers and issue #19.

- No blocker changed. **XRDiff** still has no released checkpoint (no release, Hugging Face model, or new Zenodo record), and **RealPXRD-Solver**, **PXRDGen**, **AGAPI-XRD**, **CrystalNet**, and **PXtal** are unchanged. **XCAPE** ([issue #19](https://github.com/xyin-anl/awesome_pxrd2xtal_generation/issues/19)) had no upstream commit since Nov 17.

## December 11 2026 weekly refresh

38. **Claude primary-source and artifact audit - Dec 11 2026**
    Started from a clean checkout of `main` at the merge of PR #21. Searches covered Nov 30-Dec 11, overlapping the previous cutoff by four days. Technical claims were checked against arXiv records and full text, Crossref and OpenAlex metadata (ChemRxiv, Wiley, ACS, AIP, IUCr, and Taylor & Francis pages refused the audit client), the Nature full text, author repositories, releases and commits, PyPI, the Figshare and Zenodo APIs, Hugging Face, and the `Bin-Cao/awesome-xrd2crystal` board, which still had no commit after Jul 14 and supplied no candidate.

Material additions and corrections:

- Added **PRISM** as a `core_solver` with direct PXRD scope. The preprint (Cai and Mo, arXiv 2612.11138, Dec 7) combines a space-group, Z, and Wyckoff hypothesis predictor with a symmetry-manifold flow-matching generator guided by forward-diffraction calculations, inside a closed-loop agent that revises symmetry hypotheses, anchors cells by differentiable Pawley fitting, and refines candidates; chemical input is a molecular graph, a reduced stoichiometry, or a periodic quotient topology. On a frozen 1,000-crystal benchmark of simulated patterns, blind PRISM with early stopping solves 53.7% (Top-1 within 2 Å heavy-atom packing RMSD) at 53 s per target on a single-A800 timing panel, and its generator reaches 69.3% when the true symmetry is supplied; on 206 unseen measured COD patterns (one A800 GPU, 1,800 s per target) it solves 44.7% blind and 50.5% with known space groups, against 13.1% for GALLOP-Pawley (its peak, at 120 s) and 6.3% for CPU FOX parallel tempering given pre-indexed hypotheses. Code, the four checkpoints, and evaluation scripts are promised at `WENDI-CAI/PRISM` upon publication; the repository returned 404, so `artifact_links` is empty with a dated note. Source: https://arxiv.org/abs/2612.11138.
- Added **EXODUS** as a `utility`: a GPL-3.0 Python package and Windows and macOS application that fits the cells of known phases (JCPDS files) frame by frame across large time-resolved, high-pressure powder series by Pawley-style refinement seeded by a third-order Birch-Murnaghan equation of state, reading Dioptas-integrated patterns and a pyFAI calibration. Its High Pressure Research article was published Dec 10 and is paywalled, so the only result recorded is the README's statement of agreement with GSAS-II lattice parameters within experimental uncertainties. Sources: https://github.com/bernhardmassani/EXODUS, its v0.1.4 GUI guide, and https://doi.org/10.1080/08957959.2026.2762283 (Crossref metadata).
- Updated **Physics-informed PXRD augmentation**: the single-author journal extension was posted on ChemRxiv on Dec 8 and is now linked. Its abstract reports that 55 hash-locked models under a preregistered protocol, scored once without label access on 1,104 measured opXRD and RRUFF patterns (one per structure cluster), gain 13.1 points of top-5 space-group accuracy from augmentation (37.4% to 50.5%), 22.0 points on 327 patterns with no formula-and-space-group match in training, and 28.5 points for a one-dimensional network; dropping peak broadening or background costs 8.6 and 9.0 points. The entry's conference result and other claims were not reopened, so it keeps its Dec 4 date. Sources: https://doi.org/10.26434/chemrxiv.15013534/v1 (Crossref abstract) and the repository README (commit `1420a52`).
- Updated **PhiGen** to arXiv version 2 (Dec 10), which settles the question the catalog had left open: the 84.2% zeolite powder recovery uses the best of 20 draws scored against the reference map (a single draw averages CC of about 0.54), against Superflip's internally selected map at 1.0%. The successful TNU-9 endpoint was the only one of 40 showing a connected framework on visual inspection, and the authors leave the success rate for an unknown powder to be determined. Code and data are still promised after publication. Source: https://arxiv.org/abs/2609.28987v2.
- Recorded **XRD Phase Finder** 1.7.8 (Dec 9), which restores online COD search and CIF download through the University of Granada mirror with failover; its cited Journal of Applied Crystallography DOI still returned 404. The entry keeps its earlier date. Source: https://github.com/ABKuznetsov/XRD_Analysis_Toolkit/releases/tag/v1.7.8.

Bounded reverification of the 15 oldest entries:

- Rechecked ChatXRD, the COD structure source, pymatgen XRDCalculator, PyXplore / PyWPEM, RADAR-PD, RealBind, XCCP, XMatcher, XRD-Rust, Xrd2Mof, AriadneX, kaisetsu, PhaseMatcher, PXtal, and XDecomposer. A same-family subagent read the sources first; the auditor reopened every source behind a change below and spot-checked the RADAR-PD (232/291 versus 187/291) and PXtal (74.45% versus 67.26%) numbers in the arXiv text.
- Corrections: **PyXplore**'s WPEM is whole-pattern expectation-maximization, not "whole-pattern effect modelling", and its PyPI release is now 2026.10.16 (https://arxiv.org/abs/2602.16372, https://pypi.org/project/PyXplore/). **XCCP**'s dual-expert encoder is the XRD encoder's small- and wide-angle branches with a KAN fusion head, paired with a CGCNN crystal encoder, and its 22 MPEA structures are VASP files, not CIFs (https://www.nature.com/articles/s41524-026-02015-y, `George-JieXIONG/Materials-Dataset`). **kaisetsu** now releases through v0.1.17, and its README no longer calls the license undecided; v0.1.14 to v0.1.16 disclose further result-affecting fixes (https://github.com/kinjo-tohoku/kaisetsu/releases). **RealBind** links ChemRxiv version 2 (Oct 7), whose abstract is identical to version 1, and its smoke-test statement now names the Oct 5 audit that ran it. **XDecomposer** records that the Gan Jiang repository publishes its own checkpoint and MP500.db releases. The **COD** entry now cites the PRISM preprint's 206 measured COD powder scans for its statement that powder diffractograms are optional deposits.
- Unchanged and advanced to Dec 11: pymatgen XRDCalculator, RADAR-PD, XRD-Rust, Xrd2Mof, AriadneX, PhaseMatcher, and PXtal (no code, checkpoint, or dataset release found for the last two). Kept at their old dates: **ChatXRD**, whose Wiley full text again refused the audit client (the abstract still supports the >97% and R² claims), and **XMatcher**, whose Figshare API record reports no license, so the catalog's CC-BY-4.0 label could not be reconfirmed; its other claims matched. A new `AI4Cryst/xmatcher` repository holds only a landing page, not source. RADAR-PD's README clone command points to a nonexistent repository, while the catalogued repository is live.

Availability audit and unchanged resources:

- Checked all 63 catalogued GitHub repositories for transfers, archiving, releases, and commits since Dec 3. None moved or was archived. Releases were limited to XRD Phase Finder 1.7.7 and 1.7.8. GSAS-II tagged v5.11.2 on Dec 6 for a sequential-refinement fix; whether the Nov 30 cell s.u. corrections are complete was not checked. Commits to rietx (development toward 1.14), HEXRD, EasyDiffraction, XRD-CLIP (preregistration records behind the Dec 4 deposit), and PXRD-Bench changed no catalogued claim. arXiv versions of all 32 catalogued papers were checked; only PhiGen and topas-editor / TopasAId (covered Dec 4) changed.

Candidates reviewed but not added:

- Deferred: **CemQuant-XRD** (Zenodo 24967427, Dec 8), data, benchmarks, and a Windows build for an unpublished study of Rietveld quantification of overlapping cement polymorphs, with no paper found; **RietVLM** (`dls-sdl/RietVLM`, Dec 10), an unlicensed Windows GSAS-II front end with optional vision-language review whose only evaluation is one measured three-phase demonstration.
- Deferred again with no substantive change: CrystalDB, NaturalPhaseBench, AlphaDiffract-OpenEns10, PXRD-CompleteSetBench, AiMat-DRX, POWDOK, `CynthiaUkagha/xrd-bench`, `CynthiaUkagha/phasemapper`, `smgjch/xrd_inverse`, `Xiaoxu-Han/xrd-rietveld-refinement`, and Wavenum (v0.13.1 on Zenodo, Dec 10, still without an evaluation). **PorousXRD** released 0.3.0 and 0.4.0 (multi-vendor import) but still demonstrates only a synthetic two-site pattern.
- Not in scope or not reusable: the Rongzai agent (Digital Discovery) refines neutron diffraction data; **XRD Combine** (`ofussr/XRD-Combine` 3.0.4) is a general XRD viewer and peak-fitting application with no evaluated PXRD workflow; the IJACSA review of machine learning for powder XRD in mining is a review; `susdecoder/xrd-kernel-scaling`, ThermoMatFusionAI (property prediction), `mufeedkeenari/field-modulated-diffraction`, Dioke-XRD (2D integration), xrdplot, and other repositories created in the window were plotting, teaching, or unrelated projects. `WENDI-CAI/SALA`, by PRISM's first author, generates molecular crystals without PXRD conditioning. The arXiv window's other hits concerned pair distribution functions, magnetism, or materials synthesis and characterization.

Representative discovery queries included official arXiv API searches over Nov 30-Dec 11 for `powder diffraction`, `PXRD`, `powder X-ray`, `Rietveld`, `Le Bail`, `phase identification` with `diffraction`, `XRD` with machine-learning, generative, language-model, agent, and neural-network terms, `diffractogram`, `space group` with `diffraction`, `X-ray diffraction` with `crystal structure` and learning or diffusion terms, and `diffraction pattern` with `neural network`; Crossref searches of journal articles created since Dec 1; GitHub repository searches for repositories created since Dec 3 matching PXRD, powder diffraction, powder XRD, powder x-ray, Rietveld, Le Bail, phase identification, search-match, XRD, x-ray diffraction, diffractogram, and structure-determination terms; Hugging Face model, dataset, and Space searches; Zenodo searches for PXRD, powder diffraction, powder X-ray, Rietveld, XRD, Le Bail, diffractogram, phase identification, and crystal structure determination records created since Dec 3; and the competing board's commit history.

An independent Codex (OpenAI, gpt-5.6-sol, high effort) review received the uncommitted diff, the scope rule, and verbatim excerpts of the primary sources for every changed claim, without the auditor's conclusions; its sandbox could not run commands on the audit host, so the files were supplied inline. Its points were checked against the sources. Adopted: PRISM's 53 s comes from a separate 100-crystal timing panel and the 69.3% from the generator alone at 1,024 samples; GALLOP-Pawley's 13.1% is its peak at 120 s and FOX ran on CPU at 1,800 s; the augmentation models were hash-locked under a preregistered protocol rather than themselves preregistered. Not adopted, with reasons: PRISM's predictor does output Wyckoff hypotheses and its corpus is "led by the Cambridge Structural Database" (both stated in the preprint's Results and Data availability, which the packet truncated); kaisetsu v0.1.14 lists eight result-affecting fixes, v0.1.13 states five ("解析結果に影響する 5 件を修正しました"), and v0.1.16 makes GUI standard-procedure results equal the command line's ("CLI の結果と同じになります"), all in release notes the packet truncated; EXODUS's v0.1.4b release carries `.exe` and `.app.zip` assets; the augmentation cohort's 1,759 patterns and RealBind's smoke test were verified from the deposits in the Dec 4 and Oct 5 audits; and EXODUS stays a `utility` like the other refinement packages (rietx, GSAS-II, EasyDiffraction), although the scope rule's wording would also allow `pipeline_module`. The date advances for unchanged reverified entries rest on the same-family subagent's source reads and the auditor's spot checks, which the packet did not include.

Validation passed: `python3 scripts/catalog.py render`; `python3 scripts/catalog.py check` (92 resources); `python3 -m unittest discover -s tests -v` (11 passed); and `git diff --check`.

## December 11 2026 inference triage

39. **Post-catalog wrapper feasibility and duplicate audit - Dec 11 2026**
    **PRISM** is the only new `core_solver`; it is blocked because its code and checkpoints are promised only upon publication and the named repository returned 404, so no issue was opened and it was added to the blocked table in `inference/TRIAGE.md`. EXODUS is a lattice-refinement utility, and the PhiGen change concerns a model with no public code. Searched all open and closed issues and pull requests and the repository-local wrappers for `PRISM`, `2612.11138`, `flow matching`, `EXODUS`, `PhiGen`, and `WENDI-CAI`; nothing matched.

- No other blocker changed. **XRDiff** still has no released checkpoint (no commit since Dec 3, no Hugging Face model, no new Zenodo record), and **RealPXRD-Solver**, **PXRDGen**, **AGAPI-XRD**, **CrystalNet**, **PXtal**, and **PhaseMatcher** are unchanged. **XCAPE** ([issue #19](https://github.com/xyin-anl/awesome_pxrd2xtal_generation/issues/19)) had no upstream commit since Nov 17.

## May 9 2026 detailed record

### Search strategy for the May 9 2026 pass

Representative search targets included:

- `PXRD crystal structure determination machine learning 2026`
- `powder X-ray diffraction structure generation diffusion model 2026`
- `XRDSol powder X-ray diffraction crystal structure GitHub`
- `RealPXRD-Solver experimental powder X-ray diffraction crystal structure determination`
- `SIMPOD benchmark PXRD machine learning dataset`
- `AlphaDiffract PXRD space group lattice prediction`
- `XQueryer intelligent PXRD structure identifier`
- `XCCP PXRD contrastive learning space group retrieval`
- `PhaseDifformer multi-phase XRD decomposition`
- `XRD-Rust XRDCalculator powder diffraction simulation`
- `machine learning Rietveld refinement powder X-ray diffraction 2026`

### Main additions from the May 9 2026 pass

The README was updated with the following new or substantially expanded resources:

- **XRDSol** — equivariant diffusion solver for inorganic crystal structure determination from PXRD; added as a core PXRD-to-structure method.  
Paper: https://www.nature.com/articles/s41467-026-70035-9  
Code/data: https://github.com/ai4mat-zhu/XRDSol

- **RealPXRD-Solver** — generative solver for experimental PXRD, with lattice-conditioned and lattice-free modes and experiment-mimicking augmentation; added as a core PXRD-to-structure method.  
Paper: https://arxiv.org/abs/2603.00965  
Code: https://github.com/liqi-529/RealPXRD-Solver

- **SIMPOD** — COD-derived benchmark with 467,861 structures, simulated 1D PXRD, and radial 2D images; added as a major benchmark dataset.  
Paper: https://www.nature.com/articles/s41597-025-05534-3  
Code/data landing page: https://github.com/BCV-Uniandes/SIMPOD

- **AlphaDiffract** — deep model for crystal system, space group, and lattice parameter prediction from PXRD; added as a related module rather than a full structure generator.
Paper: https://arxiv.org/abs/2603.23367
Open model: https://huggingface.co/linked-liszt/OpenAlphaDiffract
Training code: https://github.com/AdvancedPhotonSource/OpenAlphaDiffract

- **XQueryer** — neural search-match / PXRD structure identification system with real-time diffractometer integration; added as a related retrieval/identification method and dataset source.  
Paper: https://academic.oup.com/nsr/article/12/12/nwaf421/8268901  
Code/data landing page: https://github.com/Bin-Cao/XQueryer

- **XCCP** — contrastive PXRD-candidate matching and space-group identification with elemental pre-screening; added as a related retrieval method and metric reference.  
Paper: https://www.nature.com/articles/s41524-026-02015-y  
Experimental dataset: https://huggingface.co/datasets/caobin/opxrd_hkust_expdata

- **PhaseDifformer** — generative model for single-observation multi-phase XRD decomposition; added as a related front-end for mixture analysis, not a full structure generator.  
Paper: https://www.nature.com/articles/s41524-026-02087-w

- **XRD-Rust** — Rust-accelerated PXRD simulator compatible with pymatgen-style workflows; added to simulation/refinement utilities.  
Paper: https://arxiv.org/abs/2602.11709  
Package: https://pypi.org/project/xrd-rust/

- **Machine-learning automated Rietveld refinement** — convolutional-network refinement workflow; added as a related refinement method and metric reference.  
Article: https://ora.ox.ac.uk/objects/uuid:f25209eb-c034-4ef5-9056-6cab8cf303d1

### Editorial changes from the May 9 2026 pass  

The README was reorganized to avoid conflating different levels of the PXRD pipeline:

- Core PXRD → full-structure generation / solution methods.
- Related modules: lattice/symmetry prediction, retrieval/search-match, phase decomposition, refinement, and simulation.
- Datasets and benchmarks.
- Metrics and evaluation recommendations.
- Simulation, refinement, and utility tools.

### Evaluation guidance added in the May 9 2026 pass  

- top-k structure recovery;
- crystallographic structure matching;
- RMSD / site-wise RMSD / MaxDist;
- lattice MAE and unit-cell errors;
- crystal-system and space-group accuracy;
- PXRD profile similarity metrics including cosine/Rcos, Pearson correlation, SSIM, Wasserstein distance, and peak-overlap scores;
- Rietveld reliability factors such as Rwp, Rp, Rexp, and χ²;
- retrieval top-k hit rate, MRR, confidence, and open-set rejection;
- experimental transfer benchmarks;
- robustness to noise, background, peak broadening, 2θ range, preferred orientation, impurity phases, and scanning step;
- throughput and computational cost;
- validity, uniqueness, novelty, and coverage for generative CIF outputs.

### Known uncertainty / follow-up items  

- Some experimental datasets depend on restricted databases such as ICDD/PDF or ICSD. The README flags restricted or partially restricted resources where relevant.
- For **XCCP**, public data were found, but public source code was not found during the May 9 2026 pass.
- For **PhaseDifformer**, code/data were not found during the May 9 2026 pass.
- For **RealPXRD-Solver**, GitHub code was found. The availability and stability of linked external data/model weights should be rechecked before adding inference scripts.
- Author-reported performance values are not directly comparable because models differ in required inputs, test sets, tolerance thresholds, post-refinement procedures, and experimental-vs-simulated settings.
- The README should keep the distinction between complete structure generation and auxiliary tasks explicit.

### Open Gaps and Suggested Contributions

- Add a runnable inference wrapper for **RealPXRD-Solver** once a checkpoint is released (see `inference/TRIAGE.md`).
- Normalize input/output schemas across CIF-generating methods: CIF text, pymatgen `Structure`, lattice+fractional coordinates, and PXRD arrays.
- Add a small, open, experimental smoke-test set that can be used without ICDD/PDF/ICSD license restrictions.
- Add a common structure-matching script with configurable tolerances and clear reporting of lattice/composition assumptions.
- Add common PXRD profile metrics: Rcos/cosine, Pearson correlation, Wasserstein distance, peak F1, and post-refinement Rwp/Rp.
- Add robustness tests for 2θ range shifts, wavelength variation, background, noise, preferred orientation, impurity peaks, crystallite-size broadening, and scanning step.
- Track whether each method requires formula, elements, composition, lattice parameters, space group, or unit cell.
- Separate **retrieval/search-match** methods from **open-ended generation** methods in future benchmarks.

### Recommended future curation workflow 

1. Search for new papers and repositories using both broad and named queries.
2. Classify each candidate as core structure solver, related module, dataset, metric, or utility.
3. Verify whether code, weights, and data are public.
4. Record required inputs: PXRD only, composition, formula, lattice parameters, unit cell, space group, candidate database, or experimental metadata.
5. Record whether reported metrics are simulated, experimental, or mixed.
6. Prefer reproducible links to papers, repositories, model cards, data cards, CodeOcean/Zenodo artifacts, and Hugging Face pages.
7. Add or change inference wrappers only by following [`inference/AGENTS.md`](inference/AGENTS.md), and log the pass here.
8. Edit [`data/resources.json`](data/resources.json), which is the canonical source for resource tables; do not edit generated README rows directly.
9. Set `verified_at` on every reviewed resource, update the catalog-level `last_updated` date when content changes, and allowlist only intentionally shared external URLs in `shared_urls`.
10. Run `python3 scripts/catalog.py render`, then `python3 scripts/catalog.py check` and `python3 -m unittest discover -s tests -v` before opening a pull request.

The Nodeology resource board should consume this same catalog rather than maintain a second hand-edited copy. Website-specific presentation fields can remain in the website repository, but factual resource metadata should flow from this repository after review and merge.
