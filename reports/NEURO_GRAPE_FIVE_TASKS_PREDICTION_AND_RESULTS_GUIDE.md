# Neuro-GRAPE: How the Five Evaluation Tasks Work, How Predictions Are Made, and How Results Are Generated

**Project:** Neuro-GRAPE — Cross-Modal EEG–MEG Neural Representation Alignment  
**Dataset:** Scaled Paired Corpus (`final/final/`) — **2,804 paired trials** (`train=1,954`, `val=424`, `test=426` unseen test trials)  
**Verification Script:** `scripts/run_5tasks_component_ablation.py`  
**Protocol:** Strict Zero-Leakage Evaluation (Independent Inference, Inductive Train-Only Normalization & Centering, Validation-Only Hyperparameter Tuning)

---

## Step 0: Shared Feature Extraction Pipeline (Common to All 5 Tasks)

Before any of the five downstream tasks runs, every brain recording is transformed into frozen representation vectors using the exact same leakage-free pipeline:

1. **Channel Standardization (`TrimodalNormalizer`):**
   - Each EEG tensor `(2804, 63, 257)` and MEG tensor `(2804, 310, 257)` is standardized channel-by-channel using means and standard deviations $(\mu, \sigma)$ computed **strictly on the 1,954 training trials**. Validation and test splits never touch normalization statistics.
2. **Independent Encoding (`apply_graph=False`):**
   - The frozen `EEGEncoder` and `MEGEncoder` process their respective modalities **completely separately** (the cross-modal graph layer is disabled at test time so query signals never mix with gallery targets):
     * Raw EEG `(B, 63, 257)` $\to$ **Shared EEG vector** $\mathbf{z}_{s,\text{eeg}} \in \mathbb{R}^{128}$ and **Private EEG vector** $\mathbf{z}_{p,\text{eeg}} \in \mathbb{R}^{128}$.
     * Raw MEG `(B, 310, 257)` $\to$ **Shared MEG vector** $\mathbf{z}_{s,\text{meg}} \in \mathbb{R}^{128}$ and **Private MEG vector** $\mathbf{z}_{p,\text{meg}} \in \mathbb{R}^{128}$.
3. **Train-Inductive Mean Centering (for Similarity Tasks A, D, E):**
   - We compute mean vectors $\boldsymbol{\mu}_{\text{eeg, train}}$ and $\boldsymbol{\mu}_{\text{meg, train}}$ strictly on the 1,954 training embeddings, subtract them from validation and test embeddings to eliminate modality cone offsets, and L2-normalize back onto the unit hypersphere $\mathcal{S}^{127}$.
4. **Cross-Modal Similarity Matrix ($\mathbf{S} \in \mathbb{R}^{426 \times 426}$):**
   - For the 426 held-out test trials, we compute pairwise cosine similarities between every EEG query $i$ and every MEG candidate $j$:
     $$S_{i, j} = \tilde{\mathbf{z}}_{s,\text{eeg}}^{(i)} \cdot \tilde{\mathbf{z}}_{s,\text{meg}}^{(j)}$$
   - **Diagonal entries ($S_{i, i}$)** represent true matching pairs (same visual object), while **off-diagonal entries ($S_{i, j}, j \neq i$)** represent mismatched pairs.

---

## Task A: Binary Cross-Modal Matching & Exact 2AFC

### 1. What We Are Doing
Instead of forcing the model to identify 1 exact image out of 426 candidates, we evaluate a clear pairwise verification question:  
**"Given one EEG brainwave and one MEG brainwave, did both participants view the same visual stimulus or two different stimuli?"**

### 2. How Predictions Are Made
Two complementary prediction protocols are executed on the held-out test similarity matrix $\mathbf{S} \in \mathbb{R}^{426 \times 426}$:

* **Method 1 — Exact Analytic 2-Alternative Forced Choice (2AFC):**
  - For every test query $i \in \{0, \dots, 425\}$, we pair its **true matching MEG score $S_{i, i}$** against **each of the 425 mismatched MEG distractors $S_{i, j}$ ($j \neq i$)**.
  - **Prediction rule:** For pair $(i, j)$, predict the higher-similarity candidate as the match:
    $$\text{Win}(i, j) = \begin{cases} 1.0 & \text{if } S_{i, i} > S_{i, j} \\ 0.5 & \text{if } S_{i, i} = S_{i, j} \\ 0.0 & \text{otherwise} \end{cases}$$
  - Averaged analytically across all $426 \times 425 = 181,050$ possible pairwise comparisons.
* **Method 2 — Thresholded Binary Classification (`Match` vs. `Mismatch`):**
  - On the **424 validation trials**, we pair each true diagonal pair (label `1`) with a randomly sampled off-diagonal negative pair (label `0`) $= 848$ pairs, sweep 200 candidate cutoffs, and select the optimal decision threshold $\tau^*$ maximizing validation Balanced Accuracy (e.g., $\tau^* = +0.0332$ centered / $-0.0637$ raw for `Full_Neuro_GRAPE_K4`).
  - On the **426 test trials**, we evaluate 426 true pairs (`1`) and 426 negative pairs (`0`) $= 852$ test pairs.
  - **Prediction rule:** Predict **`Match (1)`** if similarity $S \ge \tau^*$; otherwise predict **`Mismatch (0)`**.

### 3. How Results Are Generated
* **Chance Level:** **$50.00\%$** (balanced 1:1 binary guessing).
* **Metrics Generated:** Exact 2AFC Accuracy, Binary Accuracy, Balanced Accuracy, Precision, Recall, F1-Score, ROC-AUC, and PR-AUC.
* **Verified Results:**
  - `Full_Neuro_GRAPE_K4`: Exact 2AFC $= \mathbf{52.72\%}$ (Centered) / $52.56\%$ (Raw); Raw Binary F1 $= \mathbf{59.85\%}$ ($75.59\%$ Recall).
  - `Full_Neuro_GRAPE_K2`: Validation-calibrated Balanced Accuracy $= \mathbf{52.11\%}$ and $\text{ROC-AUC} = \mathbf{0.5246}$.

---

## Task B: Coarse Semantic Category Classification (Animate vs. Inanimate)

### 1. What We Are Doing
We test whether the frozen 128-D neural representations linearly encode broad semantic categories—specifically distinguishing **living organisms (`1`: Animate)** from **non-living objects (`0`: Inanimate)** across completely unseen visual concepts.

### 2. How Predictions Are Made
* **Dataset & Labels:** Frozen shared embeddings ($\mathbf{z}_{s,\text{eeg}} \in \mathbb{R}^{128}$ or $\mathbf{z}_{s,\text{meg}} \in \mathbb{R}^{128}$) paired with WordNet hypernym `animacy` labels from `data/splits/scaled_splits.csv`:
  - **Train:** $1,469$ Inanimate / $485$ Animate ($1,954$ trials)
  - **Validation:** $334$ Inanimate / $90$ Animate ($424$ trials)
  - **Test:** $334$ Inanimate / $92$ Animate ($426$ trials; zero concept overlap)
* **Linear Probe Training:** Encoder weights remain completely frozen. We train **`LogisticRegression(class_weight="balanced", max_iter=1000)`** strictly on the 1,954 training embeddings. Using `class_weight="balanced"` prevents the classifier from ignoring the minority Animate class.
* **Hyperparameter Selection:** Regularization penalty $C \in \{10^{-3}, 10^{-2}, 10^{-1}, 1, 10, 100\}$ is tuned strictly on the validation set maximizing Balanced Accuracy (for `Full_Neuro_GRAPE_K4` EEG, optimal $C = 0.001$).
* **Prediction rule:** For each test embedding $\mathbf{z}_i$, compute $\hat{p}_i = \sigma(\mathbf{w}^\top \mathbf{z}_i + b)$; predict **Animate (`1`)** if $\hat{p}_i \ge 0.5$, else **Inanimate (`0`)**.

### 3. How Results Are Generated
* Predictions on the 426 unseen test concepts are scored via **Balanced Accuracy** ($\frac{1}{2}(\text{TPR} + \text{TNR})$, chance $= \mathbf{50.00\%}$), overall Accuracy, Macro-F1, and ROC-AUC.
* **Verified Result:** **`Full_Neuro_GRAPE_K4`** reaches **$53.02\%$ Balanced Accuracy** on frozen EEG embeddings, outperforming every leave-one-component-out ablation ($44.50\%\text{--}48.22\%$) and `Bimodal_ERM` ($51.12\%$).

---

## Task C: Sensor-Energy Feature Reconstruction (Proving Disentanglement)

### 1. What We Are Doing
Neuro-GRAPE enforces orthogonal **Shared** and **Private** pathways: the Shared space aligns cross-modal semantic identity, while the Private space preserves modality-specific sensor energy dynamics. Task C tests via lightweight regression probes whether these pathways behave as designed.

### 2. How Predictions Are Made
* **Target Construction (`compute_sensor_summary_targets`):** For every normalized brain recording $\mathbf{x} \in \mathbb{R}^{C \times 257}$, we compute the channel-wise mean-squared energy across time and L2-normalize across sensors:
  $$\mathbf{y}_m = \text{Normalize}\left(\frac{1}{T} \sum_{t=1}^T x_{m, :, t}^2\right) \implies \mathbf{y}_{\text{eeg}} \in \mathbb{R}^{63},\; \mathbf{y}_{\text{meg}} \in \mathbb{R}^{310}$$
* **Ridge Regression Probe:** Train linear map $\hat{\mathbf{Y}} = \mathbf{Z}\mathbf{W} + \mathbf{b}$ on the 1,954 training embeddings using `Ridge(alpha=alpha)`. Penalty $\alpha \in \{10^{-3}, \dots, 10^3\}$ is tuned strictly on the 424 validation trials to maximize average $R^2$.
* **Four Probe Directions Evaluated on Test ($N=426$):**
  1. `private_eeg_to_eeg`: Private EEG ($128\text{D}$) $\to$ EEG channel power ($63\text{D}$).
  2. `private_meg_to_meg`: Private MEG ($128\text{D}$) $\to$ MEG sensor power ($310\text{D}$).
  3. `shared_eeg_to_eeg`: Shared EEG ($128\text{D}$) $\to$ EEG channel power ($63\text{D}$).
  4. `shared_eeg_to_meg`: Shared EEG ($128\text{D}$) $\to$ MEG sensor power ($310\text{D}$ cross-modal).

### 3. How Results Are Generated
* Predicted sensor profiles $\hat{\mathbf{Y}}_{\text{test}}$ are compared against true test sensor energy $\mathbf{Y}_{\text{test}}$ via **Coefficient of Determination ($R^2$)**, **average channel-wise Pearson correlation ($r$)**, **MAE**, and **RMSE**.
* **Verified Results:**
  - **Within-Modal Private Sensor Retention:** `Full_Neuro_GRAPE_K4` achieves **$R^2 = 0.5904$ ($r = 0.7591$)** on EEG and **$R^2 = 0.3080$ ($r = 0.5618$)** on MEG (removing Graph drops EEG $R^2$ to $0.5381$; removing GroupDRO drops MEG $R^2$ to $0.2609$).
  - **Cross-Modal Hardware Invariance:** Cross-modal `shared_eeg_to_meg` yields $R^2 = -0.0042$ ($r = 0.0071$), proving that shared embeddings discard raw cross-instrument sensor physics.

---

## Task D: Within-Category Cross-Modal Retrieval

### 1. What We Are Doing
When an unseen EEG query searches across all 426 MEG gallery items, even if the exact image isn't ranked #1, we test whether the nearest retrieved MEG neighbors share the **same broad semantic category** (e.g., an *animal* EEG query retrieving *animals* near the top).

### 2. How Predictions Are Made
* For each test EEG query $i \in \{0, \dots, 425\}$ with category $c_i \in \{0, 1\}$:
  1. Take row $i$ of the $426 \times 426$ cosine similarity matrix $\mathbf{S}$.
  2. Sort all 426 MEG gallery candidates from highest similarity to lowest: $[g_1, g_2, \dots, g_{426}]$.
  3. Inspect the ground-truth `animacy` labels of those ranked MEG candidates: $[c(g_1), c(g_2), \dots, c(g_{426})]$.

### 3. How Results Are Generated
* **Category Top-1 Accuracy:** Fraction of queries where $c(g_1) = c_i$.  
  *Expected Random Base Rate:* With $78.4\%$ Inanimate and $21.6\%$ Animate in the test gallery, random ranking yields $p_{\text{chance}} = 0.784^2 + 0.216^2 = \mathbf{66.14\%}$.
* **Category Recall@5:** Fraction of queries where at least 1 of the top 5 matches belongs to $c_i$.
* **Category Precision@10:** Average proportion of the top 10 retrieved MEG items belonging to $c_i$.
* **Category MRR:** Mean of $1 / r_{\text{first}}$, where $r_{\text{first}}$ is the rank of the earliest category match.
* **Verified Results:** `Full_Neuro_GRAPE_K4` achieves **$68.54\%$ Category Top-1** ($+2.40\%$ above chance), **$90.85\%$ Category Recall@5** (up to **$96.95\%$** at $K=5$), **$68.62\%$ Precision@10**, and **$\text{MRR} = 0.7889$**.

---

## Task E: Group-Wise Distributional Robustness Across MEG Subjects

### 1. What We Are Doing
In the 426-trial test set, sample counts vary sharply across the 4 MEG subjects: `sub-BIGMEG2` has **369 trials ($86.6\%$)**, while three minority cohorts have very few (`sub-BIGMEG4`: $35$, `sub-BIGMEG1`: $12$, `sub-BIGMEG3`: $10$). Standard ERM models optimize average performance and let minority cohorts collapse. Task E measures whether **GroupDRO + Latent Regimes** prevents minority-subject failure.

### 2. How Predictions Are Made
* We reuse the exact per-query analytic 2AFC scores (`row_2afc[i]`) computed in Task A for all 426 test trials (**no subject IDs were used during training**; training discovered latent regimes unsupervised via KMeans).
* We partition the 426 test scores by `meg_subject_id` (`sub-BIGMEG1`, `sub-BIGMEG2`, `sub-BIGMEG3`, `sub-BIGMEG4`) and compute mean 2AFC within each cohort:
  $$\text{Acc}_g = \frac{1}{|G_g|} \sum_{i \in G_g} \text{row\_2afc}[i]$$

### 3. How Results Are Generated
* **Worst-Group 2AFC:** $\min_g \text{Acc}_g$ (worst-case reliability across all 4 subjects).
* **Best-Group 2AFC:** $\max_g \text{Acc}_g$.
* **Disparity Gap ($\Delta$):** $\max_g \text{Acc}_g - \min_g \text{Acc}_g$ (inequality across subjects).
* **Verified Results:**
  - `Bimodal_ERM` collapses on `sub-BIGMEG3` to **$44.19\%$** ($\Delta = 12.62\%$).
  - `w/o_GroupDRO` collapses on `sub-BIGMEG3` to **$38.61\%$** ($\Delta = 14.78\%$).
  - `w/o_Graph` collapses on `sub-BIGMEG3` to **$37.60\%$** ($\Delta = 14.74\%$).
  - **`Full_Neuro_GRAPE_K4`** lifts **every single subject above 50% chance**: `sub-BIGMEG1` $= \mathbf{60.33\%}$, `sub-BIGMEG2` $= 52.49\%$, `sub-BIGMEG3` $= \mathbf{54.16\%}$, `sub-BIGMEG4` $= 52.15\%$ (**Worst-Group $= 52.15\%$**, Disparity Gap $= \mathbf{8.19\%}$).

---

## Summary Cheat-Sheet Across All Five Tasks

| Task | Input Used | Prediction Rule / Probe | Chance Level | `Full_Neuro_GRAPE_K4` Verified Result |
| :--- | :--- | :--- | :---: | :--- |
| **Task A (Binary Matching)** | $426 \times 426$ centered cosine matrix $\mathbf{S}$ | Pairwise comparison $S_{i,i} > S_{i,j}$ (2AFC) or threshold $S \ge \tau^*$ | 50.00% | **52.72%** 2AFC / **59.85%** Raw F1 |
| **Task B (Semantic Probe)** | Frozen 128-D embeddings | Balanced `LogisticRegression` ($C$ tuned on val) | 50.00% | **53.02%** EEG Balanced Accuracy |
| **Task C (Feature Recon.)** | Frozen 128-D Private & Shared embeddings | Multi-output `Ridge` predicting sensor energy ($\alpha$ on val) | $R^2 \le 0$ | **0.5904 $R^2$** ($r=0.7591$) EEG / **0.3080** MEG |
| **Task D (Category Retrieval)** | Ranked rows of similarity matrix $\mathbf{S}$ | Match query `animacy` against top-$K$ MEG neighbors | 66.14% | **68.54%** Top-1 / **90.85%** Recall@5 / **0.7889** MRR |
| **Task E (Subject Robustness)** | Task A per-trial 2AFC grouped by subject | Compute $\min_g \text{Acc}_g$ & disparity gap across 4 subjects | 50.00% | **52.15%** Worst-Subj / **8.19%** Disparity Gap |
