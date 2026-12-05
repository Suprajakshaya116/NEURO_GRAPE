# Supplementary Material: Neuro-GRAPE
## Group-Robust Adaptive Data Mixture Optimization for Multimodal Neural Representation Learning

**PixelPioneers Research Group**  
**Date:** December 2026  
**Companion Document to:** *Neuro-GRAPE: Group-Robust Adaptive Data Mixture Optimization for Multimodal Neural Representation Learning* (IEEE Format Manuscript)

---

## S1. Detailed Architectural Specifications (Scaled 2,804-Trial Corpus)

Table S1 specifies the exact layer topology and tensor shapes implemented in `src/models/encoders.py`, `src/models/graph.py`, and `src/models/model.py` for the 256 Hz scaled dataset (`EEG_paired.npy`, `MEG_paired.npy`).

**Table S1: Layer-by-Layer Architectural Specifications.**

| Module | Component / Layer | Input Dimensions | Output Dimensions | Kernel / Stride / Heads | Activation / Norm |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **EEG Encoder** | Conv1d Block 1 | $(B, 63, 257)$ | $(B, 32, 129)$ | $k=7, s=2, p=3$ | BatchNorm1d, GELU, Dropout1d ($p=0.2$) |
| | Conv1d Block 2 | $(B, 32, 129)$ | $(B, 64, 65)$ | $k=5, s=2, p=2$ | BatchNorm1d, GELU, Dropout1d ($p=0.2$) |
| | Conv1d Block 3 | $(B, 64, 65)$ | $(B, 128, 65)$ | $k=3, s=1, p=1$ | GELU, Dropout1d ($p=0.2$) |
| | AdaptiveAvgPool1d | $(B, 128, 65)$ | $(B, 128)$ | Output length $=1$ | Squeeze |
| | Shared Head ($\mathbf{z}_s$) | $(B, 128)$ | $(B, 128)$ | Linear ($128 \to 128$) | Per-Sample LayerNorm, $L_2$ Norm ($\mathbb{S}^{127}$) |
| | Private Head ($\mathbf{z}_p$) | $(B, 128)$ | $(B, 128)$ | Linear ($128 \to 128$) | Per-Sample LayerNorm, $L_2$ Norm ($\mathbb{S}^{127}$) |
| | Private Decoder ($\mathbf{D}_{\text{eeg}}$) | $(B, 128)$ | $(B, 63)$ | Linear ($128 \to 63$) | Normalized RMS Channel Power MSE |
| **MEG Encoder** | Conv1d Block 1 | $(B, 310, 257)$ | $(B, 32, 129)$ | $k=7, s=2, p=3$ | BatchNorm1d, GELU, Dropout1d ($p=0.2$) |
| | Conv1d Block 2 | $(B, 32, 129)$ | $(B, 64, 65)$ | $k=5, s=2, p=2$ | BatchNorm1d, GELU, Dropout1d ($p=0.2$) |
| | Conv1d Block 3 | $(B, 64, 65)$ | $(B, 128, 65)$ | $k=3, s=1, p=1$ | GELU, Dropout1d ($p=0.2$) |
| | AdaptiveAvgPool1d | $(B, 128, 65)$ | $(B, 128)$ | Output length $=1$ | Squeeze |
| | Shared Head ($\mathbf{z}_s$) | $(B, 128)$ | $(B, 128)$ | Linear ($128 \to 128$) | Per-Sample LayerNorm, $L_2$ Norm ($\mathbb{S}^{127}$) |
| | Private Head ($\mathbf{z}_p$) | $(B, 128)$ | $(B, 128)$ | Linear ($128 \to 128$) | Per-Sample LayerNorm, $L_2$ Norm ($\mathbb{S}^{127}$) |
| | Private Decoder ($\mathbf{D}_{\text{meg}}$) | $(B, 128)$ | $(B, 310)$ | Linear ($128 \to 310$) | Normalized RMS Sensor Power MSE |
| **Graph Layer** | Multi-Head Attention (`apply_graph=True` train only) | $(B, 2, 128)$ | $(B, 2, 128)$ | $4$ heads, $d_k=32$ | Residual + LayerNorm + $L_2$ Norm |

---

## S2. Dataset Split & Subject Statistics (`data/splits/scaled_splits.csv`)

| Split | Trials | Unique Concepts | Animate Trials | Inanimate Trials | EEG Subject | MEG Subjects Represented |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Train (70%)** | 1,954 | 1,049 | 485 | 1,469 | `sub-12` | `sub-BIGMEG1`, `sub-BIGMEG2`, `sub-BIGMEG3`, `sub-BIGMEG4` |
| **Validation (15%)** | 424 | 224 | 90 | 334 | `sub-12` | `sub-BIGMEG1`, `sub-BIGMEG2`, `sub-BIGMEG3`, `sub-BIGMEG4` |
| **Test (15%)** | 426 | 226 | 92 | 334 | `sub-12` | `BIGMEG1` (12), `BIGMEG2` (369), `BIGMEG3` (10), `BIGMEG4` (35) |
| **Total Paired** | **2,804** | **1,499** | **667** | **2,137** | `sub-12` | **4 MEG Participants** |

* **Concept Disjointness:** Zero concept overlap across partitions ($\mathcal{C}_{\text{train}} \cap \mathcal{C}_{\text{val}} = \emptyset$, $\mathcal{C}_{\text{train}} \cap \mathcal{C}_{\text{test}} = \emptyset$, $\mathcal{C}_{\text{val}} \cap \mathcal{C}_{\text{test}} = \emptyset$).

---

## S3. Exact Evaluation Protocol Details (Tasks A–E)

1. **Task A (Binary Cross-Modal Matching & Exact 2AFC):** Analytic pairwise comparisons compare diagonal matching score $S_{i,i}$ against all 425 off-diagonal distractors $S_{i,j}$ ($j \neq i$), averaging across $426 \times 425 = 181,050$ pairs. Binary classification pairs $426$ positive pairs with $426$ non-matching pairs using validation-calibrated threshold $\tau^*$.
2. **Task B (Semantic Probe):** Balanced `LogisticRegression(class_weight="balanced", max_iter=1000)` trained on frozen 1,954 training embeddings with $C \in \{10^{-3}, \dots, 10^2\}$ tuned strictly on validation.
3. **Task C (Sensor-Energy Probes):** Multi-output `Ridge(alpha=alpha)` trained on frozen training embeddings ($\alpha \in \{10^{-3}, \dots, 10^3\}$ tuned on validation) predicting normalized RMS channel power (`compute_sensor_summary_targets`).
4. **Task D (Within-Category Retrieval):** Ranks MEG candidates by train-inductive centered cosine similarity and computes Category Top-1 (vs. $66.14\%$ gallery base rate), Category Recall@5, Category Precision@10, and Category MRR.
5. **Task E (Subject-Wise Robustness):** Aggregates Task A per-query 2AFC scores across the 4 independent MEG participants in test (`sub-BIGMEG1`–`4`), computing Worst-Group 2AFC and Disparity Gap ($\max_g - \min_g$).

---

## S4. Reproducibility Commands

Run the unified 5-task evaluation & leave-one-component-out ablation benchmark cleanly:
```powershell
python scripts/run_5tasks_component_ablation.py
```

Compile the updated research paper PDF:
```powershell
python scripts/convert_paper_to_pdf.py
```
