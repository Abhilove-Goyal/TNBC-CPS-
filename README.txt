CPS++ Pilot Validation Project
===============================

A fully-automated analysis pipeline implementing the CPS++ scoring algorithm
as specified in the "Pilot Validation of CPS++: An MSI-Integrated Spatial
PD-L1 Scoring Algorithm" protocol document.

═══════════════════════════════════════════════════════════════════════════════
 QUICK START (3 commands)
═══════════════════════════════════════════════════════════════════════════════

  pip install -r requirements.txt
  python pipeline.py
  open outputs/dashboard.html      # macOS
  # or: xdg-open outputs/dashboard.html    (Linux)
  # or: start outputs/dashboard.html       (Windows)

That's it. The pipeline reads pipeline_data.json, runs the full analysis,
writes all output files into outputs/, and prints a complete report.

═══════════════════════════════════════════════════════════════════════════════
 PROJECT STRUCTURE
═══════════════════════════════════════════════════════════════════════════════

  cps_plusplus_project/
  ├── pipeline.py              ← Main analysis script (run this)
  ├── pipeline_data.json       ← Input: 168 TMA cores + patient aggregate
  ├── requirements.txt         ← Python dependencies
  ├── README.txt               ← This file
  └── outputs/                 ← Generated after running pipeline.py
      ├── core_level_results.csv      Protocol §19A — per-core data table
      ├── patient_summary.csv         Protocol §19A — patient-level record
      ├── statistical_results.json    Protocol §19D — all statistical outputs
      ├── cores_enriched.json         Enriched core data (used by dashboard)
      ├── roc_data.json               ROC curve point data
      └── dashboard.html              Interactive visualisation dashboard

═══════════════════════════════════════════════════════════════════════════════
 WHAT THE PIPELINE DOES (step by step)
═══════════════════════════════════════════════════════════════════════════════

Step 1 — Load Data
  Reads pipeline_data.json:
    • 168 per-core records (TMA cores from patient 02-008, TNBC)
    • Patient-level aggregate record

Step 2 — Compartment-specific PD-L1 Scoring (Protocol §17)
  Validates and normalises:
    TC_PDL1  = Σ PDL1_i (TC cells) / Total TC        [clips to 0–1]
    IC_PDL1  = Σ PDL1_i (IC/LC cells) / Total IC
    ST_PDL1  = Σ PDL1_i (stromal cells) / Total ST

Step 3 — Standard CPS (Protocol §14)
  Recomputes from cell counts and compartment fractions:
    CPS = (PDL1+ TC + PDL1+ IC) / Total viable TC × 100

Step 4 — MSI Index (Protocol §18)
  MSI_raw        = tumor_boundary_interaction  (upstream spatial metric)
  MSI_normalized = MSI_raw / immune_density    (normalised by random baseline)
                   [capped at 10× enrichment to limit outlier inflation]

  This faithfully implements the protocol formula:
    MSI = (IC-TC interactions within radius r) / Total_TC
    MSI_normalized = MSI / Expected_random_interaction   (§18 Step 7)

Step 5 — CPS++ (Protocol §17)
  CPS++ = α₁·TC_PDL1 + α₂·IC_PDL1 + α₃·MSI_norm + α₄·ST_PDL1

  Weights used (α₁..α₄ sum to 1.0):
    α₁ = 0.30  (TC compartment)
    α₂ = 0.35  (IC compartment — highest, per immune activation biology)
    α₃ = 0.25  (MSI spatial component)
    α₄ = 0.10  (Stroma compartment)

  Categorisation: Low / Intermediate / High (tertile thresholds).

Step 6 — Patient-level Summary (Protocol §19A)
  20-column record including all fields specified in the protocol.

Step 7 — Statistical Analysis (Protocol §§6–7, §15)

  PRIMARY ENDPOINT
  • ROC curve and AUC for CPS vs CPS++ against pdl1_label_gt ground truth
  • Bootstrap 95% CI for ΔAUC (1,000 resamples, seed=42)
  • One-tailed p-value for ΔAUC > 0

  SECONDARY ENDPOINTS
  • Logistic regression: OR, 95% CI, p-value for both CPS and CPS++
  • AIC comparison: ΔAIC = AIC(CPS model) − AIC(CPS++ model)
  • Cox PH proxy: Spearman correlation with stain_score_gt → approximate HR
    (full Cox requires PFS data with event indicators)
  • Kaplan-Meier proxy: stratified by CPSplusplus_category (Low/High)
    using stain_score_gt as surrogate event score; Mann-Whitney log-rank proxy

  REPRODUCIBILITY (Protocol §15)
  • ICC computed via odd/even core split (inter-run proxy)

  PERMUTATION TESTING (Protocol §18 Step 7)
  • 1,000 spatial permutations of MSI_raw values
  • One-sided p-value: P(permuted ≥ observed)

  SUBGROUP/BIAS ANALYSIS (Protocol §15)
  • AUC split by PDL1_positive vs PDL1_negative subgroups
  • Sensitivity analysis excluding borderline CPSplusplus_category cases

Step 8 — Outputs
  All results saved to outputs/ (described above).

Step 9 — Interactive Dashboard
  outputs/dashboard.html — open in any modern browser, no server needed.
  Contains 6 interactive panels:
    • ROC curves (CPS vs CPS++) with AUC overlay
    • Odds ratio forest plot
    • AIC / MSI permutation results
    • ICC / subgroup table
    • CPS++ formula with weights
    • Tabbed multi-chart view:
        – CPS vs CPS++ scatter (168 cores, colour-coded by PDL1 label)
        – Score distribution histogram (CPS vs CPS++)
        – Kaplan-Meier proxy step function (Low vs High CPSplusplus)
        – MSI per-core bar chart

═══════════════════════════════════════════════════════════════════════════════
 DATA DICTIONARY (pipeline_data.json per-core fields used)
═══════════════════════════════════════════════════════════════════════════════

  core_id                   TMA core identifier
  tumor_percent             Fraction of core area = tumour tissue
  immune_percent            Fraction of core area = immune cells
  stroma_percent            Fraction of core area = stroma
  TC_PDL1                   PD-L1 probability (tumour cells)
  LC_PDL1 → IC_PDL1         PD-L1 probability (immune/lymphocyte cells)
  ST_PDL1                   PD-L1 probability (stromal cells)
  PDL1_percent              Overall PD-L1+ fraction
  CPS                       Pre-computed CPS (upstream model)
  CPS_plus_plus             Pre-computed CPS++ (upstream model)
  tumor_boundary_interaction Spatial IC-TC proximity fraction → MSI_raw
  immune_density            Immune cell density fraction → MSI denominator
  spatial_modifier          Graph-based connectivity index
  pdl1_prob_he              HE-derived PD-L1 probability
  tc_count                  Tumour cell count in core
  lc_count                  Lymphocyte/immune cell count in core
  pdl1_label_gt             Binary ground-truth PD-L1 label (0/1)
  stain_score_gt            Continuous IHC stain intensity score

═══════════════════════════════════════════════════════════════════════════════
 NOTES ON SINGLE-PATIENT PILOT DATA
═══════════════════════════════════════════════════════════════════════════════

The pipeline_data.json contains 168 TMA cores from a single patient (02-008).
The protocol specifies a 50-patient cohort; this run analyses the single
patient's multi-core data as a proof-of-concept for the algorithm.

The pdl1_label_gt field (binary, per-core) serves as the ground truth for
ROC analysis. The stain_score_gt field (continuous) is used as a surrogate
for the PFS-based survival analysis until event data becomes available.

For the full 50-patient cohort:
  • Replace pipeline_data.json with the cohort-level JSON
  • Each patient should have one aggregated record
  • Ensure PFS_months and event indicator are populated for Cox PH / KM

═══════════════════════════════════════════════════════════════════════════════
 DEPENDENCIES
═══════════════════════════════════════════════════════════════════════════════

  numpy      ≥ 1.24
  pandas     ≥ 2.0
  scipy      ≥ 1.11
  scikit-learn ≥ 1.3

No internet connection required. No WSI images required (pipeline uses
pre-extracted spatial features from pipeline_data.json).
