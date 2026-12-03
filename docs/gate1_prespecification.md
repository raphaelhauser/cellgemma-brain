# Gate 1 Pre-Specification: BrainPerturbBench & Baseline Scoreboard

This specification locks dataset definitions, Perturb-seq quality-control rules, baseline models, and Gate 2 promotion criteria before running fine-tuning.

---

## 1. Datasets & Ground-Truth Construction

1. **Primary Microglia Cohort A (`GSE335887`, McQuade & Kampmann, *Neuron* 2026):**
   - Source files: `GSE335887_iTF_processed_merged_crop.h5ad`, `GSE335887_iMG_processed_cite_crop.h5mu`, `GSE335887_iTF_processed_cite_crop.h5mu`.
   - Scope: `31` transcriptional regulators + non-targeting controls (NTCs) in human `iTF` and `iMG` microglia.
2. **Primary Microglia Cohort B (`GSE178317`, Drager, Kampmann & Gan, *Nat. Neurosci.* 2022):**
   - Source archive: `GSE178317_RAW.tar` (4 paired 10x GEX `.h5` + sgRNA enrichment `.h5` lanes).
   - Scope: `39` druggable-genome CRISPRi genes (2 sgRNAs/gene) + `4` NTC sgRNAs in human `iTF-Microglia`.
   - Cell assignment rule (pre-specified): total guide UMIs `>= 5` and dominant guide UMI fraction `>= 0.70`.
3. **Primary Microglia Cohort C (`GSE289721`, Cardona et al., 2025):**
   - Source files: `GSE289721_feature_ref4.csv.gz` + `GSE289721_RAW.tar` (`SS001`/`AS001` vehicle, `SS002`/`AS002` `poly(I:C)`).
   - Scope: `6` AD-GWAS CRISPRi target genes (`AGFG2`, `EED`, `INPP5D`, `MS4A6A`, `PVR`, `RABEP1`) + NTCs, analyzed separately for `vehicle` and `polyIC` conditions.
   - Cell assignment rule (pre-specified): total guide UMIs `>= 5` and dominant target-gene UMI fraction `>= 0.70`.
4. **Optional Multi-Glia & Neuronal Context (`--datasets all`):**
   - `GSE182308` (`iAstrocytes`, `Veh` vs `ITC`, 4 lanes from `GSE182308_RAW.tar`).
   - `GSE152988` (`iNeurons`, 4 CRISPRi libraries `184` genes + 2 CRISPRa libraries `100` genes from `GSE152988_RAW.tar`).

---

## 2. Perturb-seq QC & Pseudobulk Normalization

- **Expression normalization:** Library-size normalize each cell to `10,000` counts (`CP10K`) followed by `log1p`.
- **Perturbation eligibility:** Require `n_cells >= 30` assigned cells per `(dataset, condition, target)` after single-guide filtering.
- **On-target knockdown audit:** Compute log2 fold change of the perturbed target gene relative to matched NTC cells (`target_log2fc`) and record it in `qc_table.csv`. Exclude perturbations failing knockdown sanity when constructing high-confidence evaluation subsets, while retaining full metrics in `qc_table.csv` for transparency.
- **Differential expression (`log2fc_vs_ntc`):** Difference of mean `log1p(CP10K)` divided by `ln(2)` (`(mean_pert - mean_ntc) / ln(2)`), paired with Welch t-test / Mann-Whitney p-values across single cells and Benjamini-Hochberg FDR.
- **Residual decomposition:** For each `(dataset, condition)`, compute `mean_delta_global` across eligible perturbations (excluding NTCs), and evaluate residual `true_lfc - mean_delta_global` to prevent shared stress priors from masquerading as perturbation-specific accuracy.

---

## 3. Gate 1 Baseline Scoreboard (4 Models)

All four models are graded identically on every eligible perturbation using gene-universe overlap:

1. **Mean-Shift Baseline:** Predicts `mean_delta_global` (out-of-fold mean log2FC of all other perturbations in the dataset) for every perturbation.
2. **Ridge / Linear Baseline (Strict 5-Fold Perturbation CV):** Uses TF-IDF + 64-dim TruncatedSVD features built from `kg_sentences.json` descriptions of the target gene (never leaking target gene identity or test perturbation LFCs across folds) to predict `log2fc_vs_ntc` with `RidgeCV`.
3. **Zero-Shot `google/cellgemma-e4b` (`T=0.0` Greedy, Native `bfloat16`):** Uses official Stage 1 prompt format + Stage 2 `ExpressionDecoder` (`k562` for CRISPRi). Evaluated separately with both `k562` `mean_delta_global` and brain-dataset `mean_delta_global` in the prompt.
4. **Vehicle-Calibrated `google/cellgemma-e4b`:** Removes predicted DEGs shared with the matched NTC prompt (`Non-Targeting`) and subtracts the Stage 2 NTC LFC vector.

### Core Metrics Reported in `results/gate1_scoreboard.csv`
- **Stage 1 Concordance Z** (1,000 length-matched permutations against top-150 true up/down DEGs).
- **Directional Sign Accuracy** over predicted DEGs with non-zero ground-truth log2FC.
- **Stage 2 Spearman & Pearson** (`total_lfc` vs. `true_lfc`).
- **Residual Spearman & Pearson** (`(pred_lfc - mean_delta)` vs. `(true_lfc - mean_delta)`), testing genuine perturbation-specific prediction above the dataset mean-shift prior.
- **NTC Hallucination Count** (number of DEGs predicted on `Non-Targeting` control prompts).
- **Zero-Expression Lineage Leakage Fraction** (% of predicted DEGs with `0` counts in the target baseline cell population).
- **Homeostatic Microglia Hit Rate** (fraction of 15 canonical microglial markers `P2RY12`, `TMEM119`, `CX3CR1`, `SALL1`, `CSF1R`, `HEXB`, `TREM2`, `C1QA`, `C1QB`, `C1QC`, `AIF1`, `ITGAM`, `SLC2A5`, `GPR34`, `OLFML3` captured cleanly).

---

## 4. Gate 2 Promotion & Success Criteria (Cross-Lab Split)

In Gate 2, training uses `GSE335887` (`iMG`/`iTF`) + `GSE289721` (`iMGL` vehicle/polyIC) + optionally `GSE182308`/`GSE152988`, holding out `GSE178317` (39 Drager/Kampmann iTF-Microglia genes, completely different lab) plus `GSE255658`/`GSE301269` zero-shot.

A fine-tuned checkpoint (`CellGemma-Brain`) passes Gate 2 only if it satisfies **all four criteria** on held-out `GSE178317`:
1. Outperforms **Zero-Shot CellGemma**, **Vehicle-Calibrated CellGemma**, **Mean-Shift**, and **Ridge/Linear** on held-out **Residual Spearman** and **Stage 1 Directional Sign Accuracy**.
2. Reduces **NTC Hallucination DEGs** from `~700-1,000` down to `< 50` median DEGs.
3. Reduces **Zero-Expression Lineage Leakage** from `~10%` down to `< 2%`.
4. Retains `>= 80%` directional sign accuracy on external `GSE255658` `IFNG` (no catastrophic forgetting of conserved cytokine biology).
