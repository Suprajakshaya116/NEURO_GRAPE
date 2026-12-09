# Neuro-GRAPE: Cross-Modal EEG–MEG Neural Representation Alignment with Group-Robust Adaptive Optimization

**Neuro-GRAPE** (**Neuro**imaging **G**roup-**R**obust **A**daptive **P**retraining & **E**mbedding) aligns single-trial human **EEG** and **MEG** brain recordings in a leakage-free, disentangled latent space while protecting minority subjects from representation collapse via **GroupDRO** over data-driven latent regimes.

---

## 1. Project Overview & Scientific Context

Neuro-GRAPE pairs un-averaged single-trial recordings from the OpenNeuro THINGS datasets across **2,804 paired EEG–MEG trials** spanning **1,499 visual object concepts** (`train=1,954` / 1,049 concepts, `val=424` / 224 concepts, `test=426` / 226 concepts in `data/splits/scaled_splits.csv`):

- **EEG:** 63 scalp electrodes, `(2804, 63, 257)` @ 256 Hz (`sub-12`, THINGS-EEG1).
- **MEG:** 310 axial/planar sensors, `(2804, 310, 257)` @ 256 Hz across 4 subjects (`sub-BIGMEG1`–`sub-BIGMEG4`, THINGS-MEG).

### Cross-Subject Alignment Design
EEG and MEG recordings come from **separate participants, instruments, and recording sessions**, paired solely by shared visual stimulus identity (`stimulus_id`). Consequently:
- Models cannot rely on temporal synchronization or within-subject correlations.
- All concept splits are strictly disjoint across `train`, `val`, and `test`.
- Preprocessing (`TrimodalNormalizer`), centering centroids ($\boldsymbol{\mu}_{\text{train}}$), and KMeans latent regimes ($K$) are fit **strictly on `train`**.
- Graph cross-attention is disabled at inference (`apply_graph=False`) so test queries never attend to the gallery.

---

## 2. Core Architecture

`Full_Neuro_GRAPE (K=4)` combines five key components in `src/models/`:
1. **Modality-Specific 1D-CNN Encoders + Anti-Collapse Normalization (`encoders.py`, `normalization.py`):** Independent 3-block 1D convolutional backbones followed by per-sample `LayerNorm` before $L_2$ unit-sphere projection ($\mathcal{S}^{127}$), eliminating positive-cone embedding collapse.
2. **Dual Shared/Private Heads + Orthogonal Separation (`model.py`, `losses.py`):** Projects each modality into a 128-D **shared** semantic space and a 128-D **private** modality-specific space, enforced with an orthogonal separation penalty ($\lambda_{\text{priv}} = 0.5$).
3. **Sensor-Energy Reconstruction (`model.py`, `losses.py`):** Reconstructs physical input representations from combined shared+private latents ($\lambda_{\text{recon}} = 0.2$).
4. **4-Head Cross-Modal Graph Interaction (`graph.py`):** `CrossModalGraphLayer` models cross-modal neighborhood structure during training (`apply_graph=True`), while remaining off at inference (`apply_graph=False`).
5. **GroupDRO Over Latent Regimes (`dro/clustering.py`, `dro/group_dro.py`):** Fits `KMeans(n_clusters=K)` on initial training embeddings and optimizes worst-regime loss via exponentiated gradient updates ($\eta_q$). Sweeping $K \in \{2, 3, 4, 5\}$ established **$K=4$** as optimal.

---

## 3. Five Downstream Evaluation Tasks & Key Results

All evaluations are run under a unified **Zero-Leakage Protocol** via [`scripts/run_5tasks_component_ablation.py`](scripts/run_5tasks_component_ablation.py):

| Task | Description | Chance / Baseline | `Full_Neuro_GRAPE (K=4)` Result |
| :--- | :--- | :---: | :--- |
| **Task A** | Binary Cross-Modal Matching & Exact 2AFC | `50.00%` | **52.72%** mean-centered 2AFC (**59.85%** raw F1; `K=2` reaches **52.11%** Bal. Acc / **0.5246** ROC-AUC) |
| **Task B** | Coarse Semantic Category Classification (Animate vs. Inanimate) | `50.00%` | **53.02%** EEG Balanced Accuracy (beats ERM `51.12%` & all ablations `44.50%–48.22%`) |
| **Task C** | Sensor-Energy Feature Reconstruction (Shared vs. Private Ridge Probes) | — | Private EEG **$R^2 = 0.5904$** ($r = 0.7591$), Private MEG **$R^2 = 0.3080$**; Shared invariant to amplitude offsets |
| **Task D** | Within-Category Cross-Modal Retrieval | `66.14%` | **68.54%** Category Top-1, **0.7889** MRR, **90.85%** Recall@5 (`K=5` reaches **96.95%** Recall@5) |
| **Task E** | Subject-Wise Distributional Robustness (4 MEG Cohorts) | `50.00%` floor | **52.15%** Worst-Group 2AFC, **8.19%** Disparity Gap (35% lower disparity than ERM `12.62%` / worst `44.19%`) |

### Controlled Leave-One-Component-Out Ablation (`K=4`)
Removing **Graph**, **GroupDRO**, or **Latent Regimes** collapses worst-subject 2AFC down to **37.60%–42.26%** (below the 50% chance floor), whereas full **`Full_Neuro_GRAPE_K4`** keeps every subject cohort above 50% (`52.15%` worst-group) while maintaining top EEG semantic separability (`53.02%`) and 2AFC (`52.72%`).

Full tables, methodology, and plots are available in:
- [`reports/NEURO_GRAPE_FIVE_TASKS_EVALUATION_AND_ABLATION.md`](reports/NEURO_GRAPE_FIVE_TASKS_EVALUATION_AND_ABLATION.md)
- [`reports/NEURO_GRAPE_FIVE_TASKS_PREDICTION_AND_RESULTS_GUIDE.md`](reports/NEURO_GRAPE_FIVE_TASKS_PREDICTION_AND_RESULTS_GUIDE.md) ([PDF](reports/NEURO_GRAPE_FIVE_TASKS_PREDICTION_AND_RESULTS_GUIDE.pdf))

---

## 4. Repository Structure

```text
NEURO_GRAPE/
├── checkpoints/
│   └── best_scaled_neurogrape_model.pt           # Best scaled Neuro-GRAPE checkpoint
├── data/
│   └── splits/
│       └── scaled_splits.csv                     # Concept-disjoint split manifest (1,954 / 424 / 426)
├── docs/                                         # Reference papers, integration contract & setup guide
├── reports/
│   ├── NEURO_GRAPE_FIVE_TASKS_EVALUATION_AND_ABLATION.md
│   ├── NEURO_GRAPE_FIVE_TASKS_PREDICTION_AND_RESULTS_GUIDE.{md,pdf}
│   └── artifacts/
│       ├── scaled/                               # Baseline & K=2 scaled checkpoints
│       ├── k_regime_study/                       # K in {2,3,4,5} checkpoints
│       ├── augmented/                            # Augmented training checkpoints
│       └── tasks_5_ablation/                     # 5-task & component ablation JSON, CSV & plots
├── scripts/
│   ├── train_scaled_model.py                     # Train baselines & scaled Neuro-GRAPE models
│   ├── run_k_regime_experiments.py               # Sweep K in {2,3,4,5} for GroupDRO latent regimes
│   ├── train_augmented_scaled_model.py           # Train with channel dropout / temporal cutout / noise
│   ├── run_5tasks_component_ablation.py          # Unified 5-task evaluation + 6-way component ablation
│   └── convert_paper_to_pdf.py                   # Headless Chrome + MathJax + Mermaid PDF renderer
├── src/
│   ├── data/                                     # Dataset loader & adaptive sampler
│   ├── dro/                                      # KMeans regime clustering, GroupDRO & evaluation
│   ├── evaluation/                               # Retrieval & evaluation utilities
│   └── models/                                   # 1D-CNN encoders, graph layer, losses & training loop
├── tests/                                        # Self-contained unit test suite (108 tests)
├── .gitignore
└── requirements.txt
```

*(Note: Local binary dataset arrays under `final/` and `*.npy`, as well as local `paper/` manuscripts, are excluded from Git via `.gitignore`.)*

---

## 5. Quickstart & Commands

```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Run unit test suite (108 tests)
python -m unittest discover -s tests -p "test_*.py"

# 3. Run the unified 5-task evaluation & component ablation suite
python scripts/run_5tasks_component_ablation.py

# 4. (Optional) Re-run training / K-regime sweep / augmented training
python scripts/train_scaled_model.py
python scripts/run_k_regime_experiments.py
python scripts/train_augmented_scaled_model.py
```

---

## 6. Data Licensing
The underlying OpenNeuro THINGS-EEG1, THINGS-MEG, and THINGS-fMRI datasets are licensed under **CC0 (Public Domain Dedication)**. Raw/large binary arrays remain outside Git version control.
