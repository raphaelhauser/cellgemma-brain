# Fine-tuning CellGemma on human brain Perturb-seq does not produce gene-specific predictions

Raphael Hauser, December 3, 2026

## Summary

`google/cellgemma-e4b` is a single-cell language model that predicts how a cell's gene expression changes after a perturbation. I asked whether fine-tuning on public human brain CRISPR screens teaches it to predict the effect of silencing a specific gene in brain cells. A model with that skill could rank candidate genes for a later brain-aging screen. I assembled 352,002 cells from 24 cohorts covering microglia, astrocytes, neurons and neural progenitors. I trained on part of this catalog and tested on held-out studies under pass criteria fixed before training. The fine-tuned model kept its existing skill on a known interferon response. On held-out genes it did not beat a baseline that predicts the average response of other perturbations. Its predictions scored no better for the correct gene than for a randomly reassigned gene. On three of the four held-out cohorts in the main test, it still predicted hundreds of changed genes for non-targeting control guides. The run met every validity requirement, and an independent audit of the result files confirmed the verdict. On the public brain data available today, this fine-tuning procedure does not give CellGemma gene-level predictive skill.

## Background

An earlier zero-shot evaluation of CellGemma on human microglia found that it predicted the interferon-gamma response well, with about 85% of gene directions correct. It failed on brain-specific gene knockouts and listed hundreds of changed genes for inert controls. A first benchmark on 101 microglia CRISPRi perturbations then showed that zero-shot CellGemma had no gene-specific skill. A dataset-mean baseline and a linear model both outperformed it. I therefore fine-tuned it on brain data.

## Data

The catalog combines 24 cohorts from 12 GEO accessions. It holds 352,002 cells and 513 distinct target genes, and 67,225 distinct gene symbols are measured in at least one cohort. I reduced each cohort to one pseudobulk profile per target and computed log2 fold changes against the cohort's own non-targeting control cells. A target counts as active when at least 100 genes change at FDR < 0.05. Only 151 of the 513 targets are active. I excluded one neuron accession with almost no measurable response from all fitting and kept one other accession for audit only.

## Method

Each example gives the model three inputs. The first is the cell's control expression. The second is the transfer prior: the mean effect of training perturbations in the same lineage and modality, without the example's own accession and target. The third is a text description of the target gene. The model replies with an ordered list of up-regulated and down-regulated genes. A small decoder then converts that list into a continuous expression change.

I compared four adapted variants against four baselines on identical prompts. The fine-tuned variants use low-rank adapters (LoRA) of rank 16, trained for 96 updates.

1. Decoder only: the frozen model with a brain-trained decoder.
2. LoRA only: the fine-tuned model with the original decoder, which was trained on K562 leukemia cells.
3. Joint, the primary arm: the fine-tuned model with a brain-trained decoder.
4. Microglia-only LoRA, trained without the other cell types, to test whether they help.

The first baseline, Mean-Shift, predicts the transfer prior itself. The second is a ridge regression that predicts a correction to the transfer prior from TF-IDF text features of the target description plus control expression. The other two are zero-shot CellGemma, and zero-shot CellGemma with its non-targeting control prediction subtracted. I trained the brain decoder only on lists that the generating model produced for data it had not seen. The locked design called for two-fold cross-fitting of the training accessions. A timing check projected that this would exceed 1.5 hours per fit, so the pre-registered fallback, a single 70/30 split, was used instead.

## Tests and pass rule

Split A holds out one study per cell type: a microglia CRISPRi screen (GSE311359), the iAstrocyte screens (GSE182308) and an iNeuron screen (GSE289235). Together they give 110 target pairs, 45 of them active. Split B holds out an independent microglia study from another lab (GSE289721, vehicle and poly(I:C) conditions, 5 active pairs from 3 genes). No held-out target appears in any training pool.

The primary score is the held-out residual correlation. For each target t, the reference h_t is the mean log2 fold change of all other targets in the same held-out cohort. The score is the Spearman correlation across all measured genes between (prediction − h_t) and (observed − h_t). This removes the response that all perturbations in a cohort share, so only gene-specific signal counts. I average conditions within each target, then weight targets equally within each accession. The Split A score is the equal-weight mean of its three accessions.

A second score, the signed concordance Z, uses the same residuals. It takes the top 150 up and top 150 down genes of the prediction and of the observation. It rewards genes that appear in the same direction in both lists and penalizes genes that appear in opposite directions. It then expresses this as a Z score against 1,000 random gene lists of the same length. Split C checks retention on the interferon-gamma microglia response and generation integrity on two cancer cell prompts from the original training domain.

The primary arm had to pass all 64 named checks, and any single failure stops the next stage. The checks fall into these groups:

- on each of Split A and Split B, a residual Z of at least 2.0, sign accuracy of at least 0.55 and residual Spearman of at least 0.05
- a margin over ridge of at least 0.02 in Spearman, 0.02 in sign accuracy and 1.0 in Z, and higher scores than Mean-Shift and both zero-shot baselines
- a score above the 95th percentile of a target-shuffle null, in which each target's prediction is reassigned to another target in the same cohort (1,000 shuffles per A accession, all 720 for B)
- for non-targeting control guides, a median below 50 predicted genes, no cohort above 100, and a small predicted magnitude relative to active targets
- fewer than 2% of predicted genes unexpressed in the cell's own control profile
- on Split C, an interferon-gamma Z of at least 22.064 (80% of the original 27.58) with sign accuracy of at least 0.80, and valid generation on both cancer cell prompts

## Result

The verdict is FAIL, with 30 of 64 checks failed. The run is valid. Every prediction was present and finite, and all statistical budgets ran in full, including 1,000 random lists per Z score and 10,000 bootstrap draws. The scorer sealed all predictions with a digest before it opened any outcome.

Active held-out residual Spearman correlation:

| Method | Split A | Split B |
|---|---|---|
| Mean-Shift baseline | 0.069 | 0.036 |
| Ridge baseline | 0.068 | 0.034 |
| Zero-shot CellGemma | 0.068 | 0.038 |
| Zero-shot, control-subtracted | 0.066 | 0.038 |
| Fine-tuned, decoder only | 0.069 | 0.036 |
| Fine-tuned, LoRA only | 0.068 | 0.037 |
| Fine-tuned, joint (primary) | 0.069 | 0.036 |

Every method lands near the Mean-Shift value. Mean-Shift uses only the transfer prior and reaches the same small positive correlation, so fine-tuning adds nothing measurable to it. Shuffled predictions scored at least as well as the real ones in 49% of permutations on Split A and 23% on Split B. On Split B under the same prior, the microglia-only adapter scored 0.038 and the multi-lineage LoRA scored 0.039. Adding the other cell types made no measurable difference. The signed concordance Z on Split B was strongly negative for both the primary arm and Mean-Shift (−22.7). All five active B pairs had a positive Spearman correlation, but four placed more top genes in the opposite direction than in the same direction.

Fine-tuning did not teach the model to stay quiet on controls. For non-targeting guides, three of the four Split A cohorts produced 884 to 956 predicted genes, and these replies hit the generation length cap. The Split B controls produced 5 genes each. About 8.5% of predicted genes were not expressed in the cell's own control profile, against a limit of 2%.

Retention held. Every fine-tuned adapter still predicted the interferon-gamma microglia response near the original level of 27.58. Concordance Z ranged from 25.5 to 28.1 against a threshold of 22.064, and about 85% of gene directions were correct. Generation stayed valid on both cancer cell prompts.

## Limits

The test is retrospective. During development, before an integrity audit, a dry run of the scorer displayed baseline scores on the real held-out cohorts. The thresholds, splits and held-out cohorts did not change after that exposure. Four implementation details did change afterward. They were the rebuild of the ridge prior inside its inner folds, the timing check for the fallback, the numeric representation of the prior and the learning-rate endpoints. The independent audit found no sign that the exposed scores guided these changes. The held-out cohorts are therefore not unopened.

Two smaller points do not change the verdict. Inner cross-validation selected the largest ridge penalty in its grid in all four folds, and validation loss was still falling slightly at that edge. Ridge scores therefore sit close to Mean-Shift, but 22 of the 30 failed checks do not involve ridge. The prompt builder also ranks tied genes with an unstable sort, so exact prompt bytes depend on the CPU type. I ran the scoring step on the CPU type that built the prompts, and it verified every stored prompt.

The result applies to this fine-tuning procedure on these cohorts. It does not show how a different architecture, more training updates or a larger brain perturbation atlas would perform. With only 151 active targets, the training signal for gene-specific effects is small.

## What this means

On new brain targets, zero-shot and fine-tuned `cellgemma-e4b` predictions carry no more gene-specific information than the average response of other perturbations. They should not be used to rank genes or drugs for brain aging. A screen built on this model would rank candidates without gene-specific evidence, so I stopped before running it. The interferon result shows that the base model's existing biology survives this fine-tuning.

Code, locked design, results and the audit are in this repository. The design is `docs/gate2_design.md`, the decision file is `results/gate2_pass_fail.json`, the scoreboards are `results/gate2_scoreboard.csv` and `results/gate2_summary.json`, and the pipeline is `scripts/gate2/`.
