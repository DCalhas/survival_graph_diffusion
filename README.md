# PPMI DIFERRE prediction of PD symptom progression

## Setup

There are two ways of setting up the environment:
- Install all the modules;
- Install only the necessary modules.

#### All modules

To setup the virtual environment with all the modules please run:
```bash
make all
```

After installing all modules correctly please do these final adjustments:
- add BertOnlyHead in ```venv/lib/python-3.11/site-packages/transformers/models/bert/__init__.py```

#### Only necessary modules


You can also setup the virtual environment with only the necessary modules. To do this first install the base with ```make base``` and then install the modules you want. The list of currently available modules is:
- [x] ANTs: ```make ants```
- [x] FSL: ``` make fsl```
- [x] scGPT: ```make scgpt```
- [x] GeneFormer: ```make geneformer```
- [x] scFoundation: ```make scfoundation```
- [x] TEDDY: ```make teddy```
- [x] NicheFormer: ```make nicheformer```


## Reproducing the rate-map ODE (PET twin) results

The rate-map ODE couples regional tau/amyloid PET dynamics on a Desikan-68 cortical graph with an interval-censored hazard of dementia. Source code is in `autocurve/survival/ode` (model, training, prediction), `autocurve/survival/eval.py` (C-index, IBS, KM), `autocurve/mri/datasets/_regional.py` (cohort builder), `autocurve/mri/pet.py` (PET preprocessing), `autocurve/multiomics` (plasma) and `autocurve/genetics` (GWAS, PRS, MR). Every model, table and figure has its own folder in `experiments/` with a `script.py` and a Slurm `job.sh`.

### 1. Environment

```bash
make base
make twin        # torchdiffeq, lifelines, scikit-learn, statsmodels (pinned in setup/twin.sh)
make ants        # PET registration (only for experiments/twin_pet_mni)
make genetics    # plink 1.9/2, liftOver, Java 21, Beagle 5.5, conform-gt (only for the genetics experiments)
```

FreeSurfer's `fsaverage` subject is needed once to build the surface graph (step 3).

### 2. Data

No data are included. Access is through the data owners:

- **ADNI** (adni.loni.usc.edu): `UCBERKELEY_TAU_6MM`, `UCBERKELEY_AMY_6MM`, `CDR`, `PTDEMOG`, `APOERES`, `ADSP_PHC_T1_FS` (gzipped CSVs in one raw directory), `UPENN_PLASMA_FUJIREBIO_QUANTERIX.csv` (plasma), the raw tau/amyloid PET images (image embeddings only) and the ADNI GWAS arrays (genetics only).
- **NACC/SCAN** (naccdata.org): `investigator_nacc75.csv` and the SCAN PET/MRI tables (`investigator_scan_*_nacc75.csv`).
- **ENIGMA Toolbox** HCP structural connectivity (`strucMatrix_ctx.csv`, `strucLabels_ctx.csv`).
- **Public GWAS summary statistics** for MR, fetched from the GWAS Catalog by `experiments/mr_exposures/fetch.sh`.

The `job.sh` defaults point to the paths on our cluster. Pass your own paths as positional arguments, in the order given on the `#sbatch job.sh ...` line at the top of each `job.sh`, and replace the python path in the last line of the script with your environment's.

### 3. Pipeline

Run from inside each experiment folder (`cd experiments/<name> && sbatch job.sh ...`). Outputs are written to the folder given as the last argument (default `./`); later steps read earlier ones through relative paths (`../twin_cohort`, `../twin_cv`, ...).

| step | folder | produces |
|---|---|---|
| graphs | `twin_graph` | `graph_dk68.npz` (fsaverage surface graph), `graph_sc68.npz` (HCP connectome) |
| cohort | `twin_cohort` | `regional_adni.pt`, `regional_nacc.pt`, landmark feature and plasma CSVs (ADNI 673 / NACC 721) |
| ADNI cross-validation | `twin_cv` | 5 seeds x 5 folds (array 0-24), Cox baselines and rate-map ODE arms |
| NACC external validation | `twin_nacc` | models trained on all ADNI, evaluated on NACC |
| Table 1 | `twin_table` | C-index and IBS with CIs (ADNI CV, NACC with bootstrap) |
| graph null | `twin_graph_null` | 100 degree-preserving rewired graphs (`rw0 ...`), no-diffusion arm, then `summary` |
| Cox on the simulated state | `twin_sim_cox` | ADNI array, NACC, then `summary` |
| variants | `twin_trajectory_only`, `twin_learned_graphs`, `twin_plasma_rates` | equivalence summaries of the variant arms (run `twin_cv`/`twin_nacc` with the variant arms first, see `arm_options` in `autocurve/survival/ode/train.py`) |
| figures | `twin_figures`, `twin_region_stability` | brain maps, progression profiles, spread skill, region stability |
| PET images (optional) | `twin_pet_mni` (`index`, `atlas`, `static`, `template`, `mni` stages), then `twin_embeddings` | SUVR maps in MNI 2 mm and BrainIAC/MedSigLIP embeddings for the image-conditioned arms |
| plasma | `plasma_compartment`, `plasma_decoder`, `plasma_feedback` (array + `aggregate`) | plasma compartment, plasma-to-PET decoder, plasma feedback |

Minimal run (Table 1):

```bash
cd experiments/twin_graph && sbatch job.sh <fsaverage> <enigma_connectivity_dir> ./
cd ../twin_cohort && sbatch job.sh <adni_raw_dir> <nacc_dir> ../twin_graph/graph_dk68.npz <plasma_csv> dementia ./
cd ../twin_cv && sbatch job.sh "cox_scalar,cox_regional rm_pet rm_feat_nocdr" paola homotopic ../twin_cohort ./
cd ../twin_nacc && sbatch job.sh "cox_scalar cox_regional rm_pet rm_feat_nocdr" paola homotopic ../twin_cohort ./
cd ../twin_table && sbatch job.sh ../twin_cohort ../twin_cv ../twin_nacc 1000 ./
```

### 4. Genetics (optional)

`genetics_qc` -> `genetics_imputation` (one job per array: adni1, go2_1st, go2_2nd, adni3_1st, adni3_2nd, adni4) -> `genetics_panel` (merge, PCA, European subset) -> phenotypes from the frozen fits (`twin_phenotypes`, `ratemap_phenotypes`, `plasma_phenotypes`, `missing_modality_phenotypes`) -> GWAS (`gwas_twin`, `gwas_ratemap`, `gwas_plasma`, `gwas_missing_modality`, `gwas_summary`) -> `prs` -> MR (`mr_exposures/fetch.sh` on a node with internet, then `mr`, `mr_screen`, `mr_lancet`, `mr_scatter`).

### 5. Reproducibility notes

- The refactored code was checked against the original analysis scripts: cohorts, landmark features, frozen-model forecasts, Table 1, NACC validation, plasma models, phenotypes and the genetics outputs are identical (forecasts within 3e-8). Training is deterministic on a given machine; across code versions float-level differences (about 4e-9) can grow to about 1e-2 in the parameters of the feature arm after 400 epochs (C-index within 0.001).
- Fits use fixed-step RK4 (step 0.05 y); `simulate` defaults to adaptive dopri5 (rtol 1e-5, atol 1e-6), which gives the same results.
- ANTs registration in `twin_pet_mni` is not seeded, so SUVR maps and image embeddings are not bit-reproducible across reruns.
- ADNI and NACC data use agreements: do not publish counts below 11 participants; the cohort summaries mask them, check any new output before sharing it.


## Contact 

For any questions please enquire at david DOT calhas AT fri DOT uni MINUS lj DOT si
-
