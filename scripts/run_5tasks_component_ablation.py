#!/usr/bin/env python3
"""
scripts/run_5tasks_component_ablation.py

Comprehensive Evaluation & Leave-One-Component-Out Ablation Suite strictly on
the 5 Downstream Evaluation Tasks (excluding the discarded 426-way retrieval task):
  - Task A: Binary Cross-Modal Matching & Exact 2AFC (Chance = 50.0%)
  - Task B: Coarse Semantic Category Classification (Animate vs. Inanimate, Chance = 50.0%)
  - Task C: Cross-Modal & Private Feature Reconstruction (Double Dissociation, R^2 & Pearson r)
  - Task D: Within-Category Cross-Modal Retrieval (Category Top-1, Recall@5, Precision@10, MRR)
  - Task E: Group-Wise Robustness Across 4 MEG Subjects (Worst-Group 2AFC & Disparity Gap)

Part 1: Evaluates existing pre-trained scaled checkpoints (zero retraining).
Part 2: Runs 6 controlled component-removal ablations against Full Neuro-GRAPE (K=4)
        strictly on train (1,954), tuning/checkpointing on val (424), testing on test (426).
        Read-only wrt dataset/splits/src/existing checkpoints.
"""

from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    auc,
)
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dro.clustering import EmbeddingClustering
from src.dro.group_dro import GroupDRO
from src.models.losses import (
    compute_sensor_summary_targets,
    multimodal_reconstruction_loss,
    multimodal_separation_loss,
    per_sample_trimodal_contrastive_loss,
)
from src.models.model import TrimodalNeuroGrapeModel
from src.models.normalization import TrimodalNormalizer
from src.models.training import set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FiveTasksAblation")


def encode_in_batches(
    model: nn.Module,
    data_dict: Mapping[str, torch.Tensor],
    batch_size: int = 128,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Encode shared and private embeddings independently without cross-modal graph leakage."""
    model.eval()
    all_shared: Dict[str, torch.Tensor] = {}
    all_private: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for mod, x in data_dict.items():
            sh_chunks, pr_chunks = [], []
            for i in range(0, len(x), batch_size):
                batch_x = x[i : i + batch_size]
                sh, pr = model({mod: batch_x}, return_private=True, apply_graph=False)
                sh_chunks.append(sh[mod].cpu())
                pr_chunks.append(pr[mod].cpu())
            all_shared[mod] = torch.cat(sh_chunks, dim=0)
            all_private[mod] = torch.cat(pr_chunks, dim=0)
    return all_shared, all_private


# ---------------------------------------------------------------------------
# Task Evaluators (Strict Zero-Leakage)
# ---------------------------------------------------------------------------

def compute_exact_2afc(sim_matrix: np.ndarray) -> Tuple[float, float, np.ndarray]:
    n = sim_matrix.shape[0]
    diag = np.diag(sim_matrix)
    greater = (diag[:, None] > sim_matrix).astype(float)
    equal = (diag[:, None] == sim_matrix).astype(float)
    np.fill_diagonal(greater, 0.0)
    np.fill_diagonal(equal, 0.0)
    row_2afc = (greater.sum(axis=1) + 0.5 * equal.sum(axis=1)) / (n - 1)
    return float(np.mean(row_2afc)), float(np.std(row_2afc)), row_2afc


def calibrate_threshold_on_val(val_sim_matrix: np.ndarray, seed: int = 42) -> float:
    rng = np.random.RandomState(seed)
    n = val_sim_matrix.shape[0]
    pos_sims = np.diag(val_sim_matrix)
    neg_sims = []
    for i in range(n):
        d_idx = rng.randint(0, n - 1)
        if d_idx >= i:
            d_idx += 1
        neg_sims.append(val_sim_matrix[i, d_idx])
    all_scores = np.concatenate([pos_sims, np.array(neg_sims)])
    all_labels = np.concatenate([np.ones(n), np.zeros(n)])
    best_tau, best_bacc = 0.0, 0.0
    for tau in np.linspace(all_scores.min(), all_scores.max(), 200):
        b_acc = balanced_accuracy_score(all_labels, (all_scores >= tau).astype(int))
        if b_acc > best_bacc:
            best_bacc = b_acc
            best_tau = tau
    return float(best_tau)


def evaluate_task_a(test_sim: np.ndarray, val_tau: float, seed: int = 42) -> Tuple[Dict[str, float], np.ndarray]:
    rng = np.random.RandomState(seed)
    n = test_sim.shape[0]
    afc_mean, afc_std, row_2afc = compute_exact_2afc(test_sim)

    pos_sims = np.diag(test_sim)
    neg_sims = []
    for i in range(n):
        d_idx = rng.randint(0, n - 1)
        if d_idx >= i:
            d_idx += 1
        neg_sims.append(test_sim[i, d_idx])
    y_true = np.concatenate([np.ones(n), np.zeros(n)])
    y_scores = np.concatenate([pos_sims, np.array(neg_sims)])
    y_pred = (y_scores >= val_tau).astype(int)

    p_curve, r_curve, _ = precision_recall_curve(y_true, y_scores)
    return {
        "exact_2afc": afc_mean,
        "exact_2afc_std": afc_std,
        "binary_acc": float(accuracy_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_scores)),
        "pr_auc": float(auc(r_curve, p_curve)),
        "val_tau": float(val_tau),
    }, row_2afc


def evaluate_task_e_subjects(row_2afc: np.ndarray, subject_labels: np.ndarray, subject_names: Dict[int, str]) -> Dict[str, Any]:
    groups = {}
    for g in np.unique(subject_labels):
        mask = (subject_labels == g)
        groups[subject_names[int(g)]] = {
            "count": int(mask.sum()),
            "afc_acc": float(np.mean(row_2afc[mask])),
        }
    vals = [v["afc_acc"] for v in groups.values()]
    return {
        "groups": groups,
        "worst_group_2afc": float(np.min(vals)),
        "best_group_2afc": float(np.max(vals)),
        "disparity_gap_2afc": float(np.max(vals) - np.min(vals)),
        "std_across_groups": float(np.std(vals)),
    }


def evaluate_task_b_probe(X_tr, y_tr, X_va, y_va, X_te, y_te) -> Dict[str, float]:
    best_c, best_vb = 1.0, 0.0
    for c in [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]:
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=42)
        clf.fit(X_tr, y_tr)
        vb = balanced_accuracy_score(y_va, clf.predict(X_va))
        if vb > best_vb:
            best_vb, best_c = vb, c
    clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000, random_state=42)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    y_prob = clf.predict_proba(X_te)[:, 1]
    return {
        "best_C": float(best_c),
        "balanced_acc": float(balanced_accuracy_score(y_te, y_pred)),
        "accuracy": float(accuracy_score(y_te, y_pred)),
        "macro_f1": float(f1_score(y_te, y_pred, average="macro")),
        "roc_auc": float(roc_auc_score(y_te, y_prob)),
    }


def evaluate_task_c_probe(X_tr, Y_tr, X_va, Y_va, X_te, Y_te) -> Dict[str, float]:
    best_a, best_vr = 1.0, -float("inf")
    for a in [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]:
        probe = Ridge(alpha=a)
        probe.fit(X_tr, Y_tr)
        vr = r2_score(Y_va, probe.predict(X_va), multioutput="uniform_average")
        if vr > best_vr:
            best_vr, best_a = vr, a
    probe = Ridge(alpha=best_a)
    probe.fit(X_tr, Y_tr)
    Y_pred = probe.predict(X_te)
    corrs = []
    for ch in range(Y_te.shape[1]):
        r, _ = pearsonr(Y_te[:, ch], Y_pred[:, ch])
        if np.isfinite(r):
            corrs.append(r)
    return {
        "best_alpha": float(best_a),
        "r2_score": float(r2_score(Y_te, Y_pred, multioutput="uniform_average")),
        "pearson_r": float(np.mean(corrs)) if corrs else 0.0,
        "mae": float(mean_absolute_error(Y_te, Y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(Y_te, Y_pred))),
    }


def evaluate_task_d_category(sim_matrix: np.ndarray, cats: np.ndarray) -> Dict[str, float]:
    n = sim_matrix.shape[0]
    top1, r5, p10, mrr = [], [], [], []
    for i in range(n):
        tc = cats[i]
        rc = cats[np.argsort(sim_matrix[i])[::-1]]
        top1.append(1.0 if rc[0] == tc else 0.0)
        r5.append(1.0 if tc in rc[:5] else 0.0)
        p10.append(float(np.mean(rc[:10] == tc)))
        mrr.append(1.0 / (np.where(rc == tc)[0][0] + 1))
    p = float(np.mean(cats == 1))
    return {
        "category_top1": float(np.mean(top1)),
        "category_recall5": float(np.mean(r5)),
        "category_precision10": float(np.mean(p10)),
        "category_mrr": float(np.mean(mrr)),
        "chance_expected": float(p**2 + (1.0 - p) ** 2),
    }


def evaluate_all_five_tasks(
    name: str,
    model: nn.Module,
    norm_dict: Dict[str, torch.Tensor],
    y_eeg_energy: np.ndarray,
    y_meg_energy: np.ndarray,
    animacy: np.ndarray,
    df_meta: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    only_modality: Optional[str] = None,
) -> Dict[str, Any]:
    """Run all 5 evaluation tasks cleanly on a trained model."""
    shared, private = encode_in_batches(model, norm_dict, batch_size=128)

    # Task B (always supported even for single-modality baselines)
    b_eeg = evaluate_task_b_probe(
        shared["eeg"][train_idx].numpy(), animacy[train_idx],
        shared["eeg"][val_idx].numpy(), animacy[val_idx],
        shared["eeg"][test_idx].numpy(), animacy[test_idx],
    )
    b_meg = evaluate_task_b_probe(
        shared["meg"][train_idx].numpy(), animacy[train_idx],
        shared["meg"][val_idx].numpy(), animacy[val_idx],
        shared["meg"][test_idx].numpy(), animacy[test_idx],
    )

    # Task C (Within-modal Private sensor energy + Cross-modal Shared)
    c_priv_eeg = evaluate_task_c_probe(
        private["eeg"][train_idx].numpy(), y_eeg_energy[train_idx],
        private["eeg"][val_idx].numpy(), y_eeg_energy[val_idx],
        private["eeg"][test_idx].numpy(), y_eeg_energy[test_idx],
    )
    c_priv_meg = evaluate_task_c_probe(
        private["meg"][train_idx].numpy(), y_meg_energy[train_idx],
        private["meg"][val_idx].numpy(), y_meg_energy[val_idx],
        private["meg"][test_idx].numpy(), y_meg_energy[test_idx],
    )
    c_sh_eeg = evaluate_task_c_probe(
        shared["eeg"][train_idx].numpy(), y_eeg_energy[train_idx],
        shared["eeg"][val_idx].numpy(), y_eeg_energy[val_idx],
        shared["eeg"][test_idx].numpy(), y_eeg_energy[test_idx],
    )
    c_cross_e2m = evaluate_task_c_probe(
        shared["eeg"][train_idx].numpy(), y_meg_energy[train_idx],
        shared["eeg"][val_idx].numpy(), y_meg_energy[val_idx],
        shared["eeg"][test_idx].numpy(), y_meg_energy[test_idx],
    )

    # Similarity Matrices (Raw vs Train-Inductive Mean-Centered)
    tr_q, tr_g = shared["eeg"][train_idx], shared["meg"][train_idx]
    va_q, va_g = shared["eeg"][val_idx], shared["meg"][val_idx]
    te_q, te_g = shared["eeg"][test_idx], shared["meg"][test_idx]

    val_sim_raw = torch.mm(F.normalize(va_q, p=2, dim=-1), F.normalize(va_g, p=2, dim=-1).t()).numpy()
    test_sim_raw = torch.mm(F.normalize(te_q, p=2, dim=-1), F.normalize(te_g, p=2, dim=-1).t()).numpy()

    mu_q = tr_q.mean(dim=0, keepdim=True)
    mu_g = tr_g.mean(dim=0, keepdim=True)
    val_sim_cent = torch.mm(F.normalize(va_q - mu_q, p=2, dim=-1), F.normalize(va_g - mu_g, p=2, dim=-1).t()).numpy()
    test_sim_cent = torch.mm(F.normalize(te_q - mu_q, p=2, dim=-1), F.normalize(te_g - mu_g, p=2, dim=-1).t()).numpy()

    tau_raw = calibrate_threshold_on_val(val_sim_raw)
    tau_cent = calibrate_threshold_on_val(val_sim_cent)

    task_a_raw, row_2afc_raw = evaluate_task_a(test_sim_raw, tau_raw)
    task_a_cent, row_2afc_cent = evaluate_task_a(test_sim_cent, tau_cent)

    # Task E: Subject Robustness
    test_meta = df_meta.iloc[test_idx].reset_index(drop=True)
    subj_cat = test_meta["meg_subject_id"].astype("category")
    subj_labels = subj_cat.cat.codes.values
    subj_names = {i: s for i, s in enumerate(subj_cat.cat.categories)}

    task_e_raw = evaluate_task_e_subjects(row_2afc_raw, subj_labels, subj_names)
    task_e_cent = evaluate_task_e_subjects(row_2afc_cent, subj_labels, subj_names)

    # Task D: Within-Category Retrieval
    task_d_raw = evaluate_task_d_category(test_sim_raw, animacy[test_idx])
    task_d_cent = evaluate_task_d_category(test_sim_cent, animacy[test_idx])

    return {
        "name": name,
        "task_a_raw": task_a_raw,
        "task_a_centered": task_a_cent,
        "task_b": {"eeg": b_eeg, "meg": b_meg},
        "task_c": {
            "private_eeg_to_eeg": c_priv_eeg,
            "private_meg_to_meg": c_priv_meg,
            "shared_eeg_to_eeg": c_sh_eeg,
            "shared_eeg_to_meg": c_cross_e2m,
        },
        "task_d_raw": task_d_raw,
        "task_d_centered": task_d_cent,
        "task_e_raw": task_e_raw,
        "task_e_centered": task_e_cent,
    }


def train_ablation_condition(
    cfg: Dict[str, Any],
    train_norm: Dict[str, torch.Tensor],
    val_norm: Dict[str, torch.Tensor],
    train_targets: Dict[str, torch.Tensor],
    df_meta: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    seed: int = 42,
    epochs: int = 15,
) -> nn.Module:
    """Train a leave-one-component-out ablation model cleanly with zero test access."""
    set_seed(seed)
    name = cfg["name"]
    use_dual_heads = cfg.get("use_dual_heads", True)
    use_graph = cfg.get("use_graph", True)
    use_dro = cfg.get("use_dro", True)
    group_type = cfg.get("group_type", "cluster")  # 'cluster' or 'random'
    k = cfg.get("k", 4)
    lambda_private = cfg.get("lambda_private", 0.5) if use_dual_heads else 0.0
    lambda_recon = cfg.get("lambda_recon", 0.2) if use_dual_heads else 0.0

    train_meta = df_meta.iloc[train_idx].reset_index(drop=True)
    val_meta = df_meta.iloc[val_idx].reset_index(drop=True)
    n_train = len(train_idx)

    n_eeg_ch, n_eeg_t = train_norm["eeg"].shape[1], train_norm["eeg"].shape[2]
    n_meg_ch, n_meg_t = train_norm["meg"].shape[1], train_norm["meg"].shape[2]

    model = TrimodalNeuroGrapeModel(
        embed_dim=128,
        dropout=0.2,
        eeg_channels=n_eeg_ch,
        eeg_times=n_eeg_t,
        meg_channels=n_meg_ch,
        meg_times=n_meg_t,
        use_graph=use_graph,
    )
    decoders = nn.ModuleDict({
        "eeg": nn.Linear(128, n_eeg_ch),
        "meg": nn.Linear(128, n_meg_ch),
    })

    params = list(model.parameters()) + (list(decoders.parameters()) if use_dual_heads else [])
    optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)

    # Grouping on training data strictly
    if group_type == "cluster":
        init_sh, _ = encode_in_batches(model, train_norm, batch_size=128)
        train_concat = torch.cat([init_sh["eeg"], init_sh["meg"]], dim=1).numpy()
        clustering = EmbeddingClustering(n_clusters=k, random_state=seed)
        c_meta = pd.DataFrame({"sample_id": train_meta["stimulus_id"], "split": ["train"] * n_train})
        clustering.fit({sid: train_concat[i] for i, sid in enumerate(train_meta["stimulus_id"])}, c_meta)
        assigned = clustering.assign_clusters(
            {sid: train_concat[i] for i, sid in enumerate(train_meta["stimulus_id"])}, c_meta
        )
        group_indices_train = torch.tensor(assigned["cluster_id"].values, dtype=torch.long)
    else:
        rng = np.random.RandomState(seed)
        group_indices_train = torch.tensor(rng.randint(0, k, size=n_train), dtype=torch.long)

    dro = GroupDRO(num_groups=k, learning_rate=0.01) if use_dro else None

    best_val_loss = float("inf")
    best_state = None
    batch_size = 64
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        decoders.train()
        perm = torch.randperm(n_train)
        for b_start in range(0, n_train, batch_size):
            b_idx = perm[b_start : b_start + batch_size]
            b_data = {"eeg": train_norm["eeg"][b_idx], "meg": train_norm["meg"][b_idx]}
            b_stims = train_meta["stimulus_id"].iloc[b_idx.numpy()].tolist()
            b_groups = group_indices_train[b_idx]

            shared, private = model(b_data, return_private=True, apply_graph=use_graph)
            per_sample_loss, _ = per_sample_trimodal_contrastive_loss(
                embeddings=shared,
                stimulus_ids={"eeg": b_stims, "meg": b_stims},
                temperature=0.07,
            )

            if dro is not None:
                align_loss = dro.compute_weighted_loss(per_sample_loss, group_indices=b_groups, update_weights=True)
            else:
                align_loss = per_sample_loss.mean()

            total_loss = align_loss
            if lambda_private > 0.0:
                total_loss = total_loss + lambda_private * multimodal_separation_loss(shared, private, reduction="mean")
            if lambda_recon > 0.0:
                b_targets = {"eeg": train_targets["eeg"][b_idx], "meg": train_targets["meg"][b_idx]}
                total_loss = total_loss + lambda_recon * multimodal_reconstruction_loss(private, b_targets, decoders)

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

        # Validation checkpointing
        model.eval()
        with torch.no_grad():
            val_sh, _ = encode_in_batches(model, val_norm, batch_size=128)
            val_stims = val_meta["stimulus_id"].tolist()
            v_vec, _ = per_sample_trimodal_contrastive_loss(
                embeddings=val_sh, stimulus_ids={"eeg": val_stims, "meg": val_stims}, temperature=0.07
            )
            v_loss = float(v_vec.mean().item())
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_state = {kp: vp.cpu().clone() for kp, vp in model.state_dict().items()}

    logger.info(f"[{name}] Trained {epochs} epochs in {time.time() - t0:.1f}s (best val_loss={best_val_loss:.4f})")
    model.load_state_dict(best_state)
    model.eval()
    return model


def generate_plots(ablation_results: List[Dict[str, Any]], out_dir: Path) -> None:
    """Create 4-panel ablation visualization strictly on the 5 downstream tasks."""
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    names = [r["name"].replace("_", "\n") for r in ablation_results]
    x = np.arange(len(names))

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle("Neuro-GRAPE Component-Removal Ablation Across Latest 5 Evaluation Tasks", fontsize=15, fontweight="bold")

    # Panel A: Task A (2AFC & Balanced Acc)
    ax = axes[0, 0]
    afc = [r["task_a_centered"]["exact_2afc"] * 100 for r in ablation_results]
    bacc = [r["task_a_centered"]["balanced_acc"] * 100 for r in ablation_results]
    ax.bar(x - 0.18, afc, width=0.35, label="Exact 2AFC (%)", color="#2b7bba")
    ax.bar(x + 0.18, bacc, width=0.35, label="Binary Balanced Acc (%)", color="#48bfe3")
    ax.axhline(50.0, color="red", linestyle="--", linewidth=1, label="Chance (50%)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(45, 58)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Task A: Cross-Modal Matching & 2AFC")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    # Panel B: Task E (Subject Robustness: Worst-Group 2AFC vs Disparity Gap)
    ax = axes[0, 1]
    worst = [r["task_e_centered"]["worst_group_2afc"] * 100 for r in ablation_results]
    gap = [r["task_e_centered"]["disparity_gap_2afc"] * 100 for r in ablation_results]
    ax.bar(x - 0.18, worst, width=0.35, label="Worst-Subject 2AFC (%)", color="#2a9d8f")
    ax.bar(x + 0.18, gap, width=0.35, label="Subject Disparity Gap (%)", color="#e76f51")
    ax.axhline(50.0, color="red", linestyle="--", linewidth=1, label="Chance (50%)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Task E: Subject Robustness (Higher Worst-Group / Lower Gap)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    # Panel C: Task C (Double Dissociation: Private EEG R^2 vs Shared EEG R^2)
    ax = axes[1, 0]
    priv_r2 = [r["task_c"]["private_eeg_to_eeg"]["r2_score"] for r in ablation_results]
    sh_r2 = [r["task_c"]["shared_eeg_to_eeg"]["r2_score"] for r in ablation_results]
    ax.bar(x - 0.18, priv_r2, width=0.35, label="Private Head -> Sensor Power R²", color="#7209b7")
    ax.bar(x + 0.18, sh_r2, width=0.35, label="Shared Head -> Sensor Power R²", color="#f72585")
    ax.axhline(0.0, color="black", linestyle="-", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("Coefficient of Determination (R²)")
    ax.set_title("Task C: Double Dissociation (Private Sensor Retention vs Shared)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    # Panel D: Task B (EEG Semantic Balanced Acc) & Task D (Category Top-1)
    ax = axes[1, 1]
    cat_top1 = [r["task_d_centered"]["category_top1"] * 100 for r in ablation_results]
    cat_r5 = [r["task_d_centered"]["category_recall5"] * 100 for r in ablation_results]
    sem_bacc = [r["task_b"]["eeg"]["balanced_acc"] * 100 for r in ablation_results]
    ax.plot(x, cat_r5, marker="s", linewidth=2, color="#264653", label="Task D: Category Recall@5 (%)")
    ax.plot(x, cat_top1, marker="o", linewidth=2, color="#f4a261", label="Task D: Category Top-1 (%)")
    ax.plot(x, sem_bacc, marker="^", linewidth=2, color="#e63946", label="Task B: Semantic Probe Balanced Acc (%)")
    ax.axhline(66.14, color="#f4a261", linestyle=":", linewidth=1, label="Category Base Rate (66.14%)")
    ax.axhline(50.0, color="#e63946", linestyle=":", linewidth=1, label="Binary Chance (50.0%)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Tasks B & D: Semantic Probe & Category Retrieval")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(plots_dir / "five_tasks_ablation_comparison.png", dpi=300)
    plt.close(fig)


def main():
    data_dir = REPO_ROOT / "final" / "final"
    splits_csv = REPO_ROOT / "data" / "splits" / "scaled_splits.csv"
    out_dir = REPO_ROOT / "reports" / "artifacts" / "tasks_5_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading arrays and strict read-only splits...")
    eeg_data = np.load(data_dir / "EEG_paired.npy")
    meg_data = np.load(data_dir / "MEG_paired.npy")
    df_meta = pd.read_csv(splits_csv)

    train_idx = np.where(df_meta["split"] == "train")[0]
    val_idx = np.where(df_meta["split"] == "val")[0]
    test_idx = np.where(df_meta["split"] == "test")[0]

    normalizer = TrimodalNormalizer()
    normalizer.fit({
        "eeg": torch.from_numpy(eeg_data[train_idx]).float(),
        "meg": torch.from_numpy(meg_data[train_idx]).float(),
    })
    norm_dict = normalizer.transform({
        "eeg": torch.from_numpy(eeg_data).float(),
        "meg": torch.from_numpy(meg_data).float(),
    })

    n_eeg_ch, n_eeg_t = eeg_data.shape[1], eeg_data.shape[2]
    n_meg_ch, n_meg_t = meg_data.shape[1], meg_data.shape[2]
    del eeg_data, meg_data
    gc.collect()

    train_norm = {m: norm_dict[m][train_idx] for m in ("eeg", "meg")}
    val_norm = {m: norm_dict[m][val_idx] for m in ("eeg", "meg")}
    train_targets = compute_sensor_summary_targets(train_norm)

    energy_all = compute_sensor_summary_targets(norm_dict)
    y_eeg_energy = energy_all["eeg"].numpy()
    y_meg_energy = energy_all["meg"].numpy()
    animacy = df_meta["animacy"].values

    # ------------------------------------------------------------
    # PART 1: Evaluate all existing scaled checkpoints on 5 tasks
    # ------------------------------------------------------------
    existing_ckpts = [
        ("Single_EEG", REPO_ROOT / "reports" / "artifacts" / "scaled" / "Single_EEG_best_model.pt"),
        ("Single_MEG", REPO_ROOT / "reports" / "artifacts" / "scaled" / "Single_MEG_best_model.pt"),
        ("Bimodal_ERM", REPO_ROOT / "reports" / "artifacts" / "scaled" / "Bimodal_ERM_best_model.pt"),
        ("GroupDRO_NoGraph_NoDual", REPO_ROOT / "reports" / "artifacts" / "scaled" / "GroupDRO_Cluster_best_model.pt"),
        ("Full_Neuro_GRAPE_K2_scaled", REPO_ROOT / "reports" / "artifacts" / "scaled" / "Full_Neuro_GRAPE_best_model.pt"),
        ("Full_Neuro_GRAPE_K2", REPO_ROOT / "reports" / "artifacts" / "k_regime_study" / "checkpoint_GroupDRO_K2.pt"),
        ("Full_Neuro_GRAPE_K3", REPO_ROOT / "reports" / "artifacts" / "k_regime_study" / "checkpoint_GroupDRO_K3.pt"),
        ("Full_Neuro_GRAPE_K4", REPO_ROOT / "reports" / "artifacts" / "k_regime_study" / "checkpoint_GroupDRO_K4.pt"),
        ("Full_Neuro_GRAPE_K5", REPO_ROOT / "reports" / "artifacts" / "k_regime_study" / "checkpoint_GroupDRO_K5.pt"),
        ("Augmented_GroupDRO_Cluster", REPO_ROOT / "reports" / "artifacts" / "augmented" / "Augmented_GroupDRO_Cluster_best_model.pt"),
        ("Augmented_Full_Neuro_GRAPE", REPO_ROOT / "reports" / "artifacts" / "augmented" / "Augmented_Full_Neuro_GRAPE_best_model.pt"),
    ]

    existing_results = []
    for name, path in existing_ckpts:
        if not path.exists():
            continue
        model = TrimodalNeuroGrapeModel(
            embed_dim=128, dropout=0.2,
            eeg_channels=n_eeg_ch, eeg_times=n_eeg_t,
            meg_channels=n_meg_ch, meg_times=n_meg_t, use_graph=True,
        )
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
        elif "encoders" in ckpt:
            model.encoders["eeg"].load_state_dict(ckpt["encoders"]["eeg"], strict=False)
            model.encoders["meg"].load_state_dict(ckpt["encoders"]["meg"], strict=False)
        else:
            model.load_state_dict(ckpt, strict=False)
        res = evaluate_all_five_tasks(
            name, model, norm_dict, y_eeg_energy, y_meg_energy, animacy, df_meta, train_idx, val_idx, test_idx
        )
        existing_results.append(res)
        logger.info(
            f"[Existing:{name}] A_2AFC={res['task_a_centered']['exact_2afc']*100:.2f}% | "
            f"A_BalAcc={res['task_a_centered']['balanced_acc']*100:.2f}% | "
            f"E_Worst={res['task_e_centered']['worst_group_2afc']*100:.2f}% (Gap={res['task_e_centered']['disparity_gap_2afc']*100:.2f}%) | "
            f"B_EEG={res['task_b']['eeg']['balanced_acc']*100:.2f}% | "
            f"C_PrivEEG_R2={res['task_c']['private_eeg_to_eeg']['r2_score']:.3f} | "
            f"D_Top1={res['task_d_centered']['category_top1']*100:.2f}% (R@5={res['task_d_centered']['category_recall5']*100:.2f}%)"
        )

    # ------------------------------------------------------------
    # PART 2: Controlled Component-Removal Ablation Suite (K=4)
    # ------------------------------------------------------------
    ablation_cfgs = [
        {"name": "Full_Neuro_GRAPE_K4", "use_dual_heads": True, "lambda_private": 0.5, "lambda_recon": 0.2, "use_graph": True, "use_dro": True, "group_type": "cluster", "k": 4},
        {"name": "w/o_Dual_Heads", "use_dual_heads": False, "lambda_private": 0.0, "lambda_recon": 0.0, "use_graph": True, "use_dro": True, "group_type": "cluster", "k": 4},
        {"name": "w/o_Separation_Loss", "use_dual_heads": True, "lambda_private": 0.0, "lambda_recon": 0.2, "use_graph": True, "use_dro": True, "group_type": "cluster", "k": 4},
        {"name": "w/o_Reconstruction", "use_dual_heads": True, "lambda_private": 0.5, "lambda_recon": 0.0, "use_graph": True, "use_dro": True, "group_type": "cluster", "k": 4},
        {"name": "w/o_Graph", "use_dual_heads": True, "lambda_private": 0.5, "lambda_recon": 0.2, "use_graph": False, "use_dro": True, "group_type": "cluster", "k": 4},
        {"name": "w/o_GroupDRO", "use_dual_heads": True, "lambda_private": 0.5, "lambda_recon": 0.2, "use_graph": True, "use_dro": False, "group_type": "cluster", "k": 4},
        {"name": "w/o_Latent_Regimes", "use_dual_heads": True, "lambda_private": 0.5, "lambda_recon": 0.2, "use_graph": True, "use_dro": True, "group_type": "random", "k": 4},
    ]

    ablation_results = []
    for cfg in ablation_cfgs:
        trained_model = train_ablation_condition(
            cfg, train_norm, val_norm, train_targets, df_meta, train_idx, val_idx, seed=42, epochs=15
        )
        res = evaluate_all_five_tasks(
            cfg["name"], trained_model, norm_dict, y_eeg_energy, y_meg_energy, animacy, df_meta, train_idx, val_idx, test_idx
        )
        ablation_results.append(res)
        logger.info(
            f"[Ablation:{cfg['name']}] A_2AFC={res['task_a_centered']['exact_2afc']*100:.2f}% | "
            f"A_BalAcc={res['task_a_centered']['balanced_acc']*100:.2f}% | "
            f"E_Worst={res['task_e_centered']['worst_group_2afc']*100:.2f}% (Gap={res['task_e_centered']['disparity_gap_2afc']*100:.2f}%) | "
            f"B_EEG={res['task_b']['eeg']['balanced_acc']*100:.2f}% | "
            f"C_PrivEEG_R2={res['task_c']['private_eeg_to_eeg']['r2_score']:.3f} | "
            f"D_Top1={res['task_d_centered']['category_top1']*100:.2f}%"
        )

    # Generate comparison plots
    generate_plots(ablation_results, out_dir)

    # Save structured summary
    payload = {
        "existing_models": existing_results,
        "component_ablations_k4": ablation_results,
    }
    (out_dir / "five_tasks_ablation_results.json").write_text(json.dumps(payload, indent=2))

    # Flat CSV summary
    rows = []
    for group_label, lst in [("existing_model", existing_results), ("component_ablation", ablation_results)]:
        for r in lst:
            rows.append({
                "suite": group_label,
                "model": r["name"],
                "task_a_raw_2afc": r["task_a_raw"]["exact_2afc"],
                "task_a_cent_2afc": r["task_a_centered"]["exact_2afc"],
                "task_a_cent_bal_acc": r["task_a_centered"]["balanced_acc"],
                "task_a_cent_roc_auc": r["task_a_centered"]["roc_auc"],
                "task_a_raw_f1": r["task_a_raw"]["f1_score"],
                "task_b_eeg_bal_acc": r["task_b"]["eeg"]["balanced_acc"],
                "task_b_meg_bal_acc": r["task_b"]["meg"]["balanced_acc"],
                "task_c_priv_eeg_r2": r["task_c"]["private_eeg_to_eeg"]["r2_score"],
                "task_c_priv_eeg_r": r["task_c"]["private_eeg_to_eeg"]["pearson_r"],
                "task_c_priv_meg_r2": r["task_c"]["private_meg_to_meg"]["r2_score"],
                "task_c_sh_eeg_r2": r["task_c"]["shared_eeg_to_eeg"]["r2_score"],
                "task_d_cent_top1": r["task_d_centered"]["category_top1"],
                "task_d_cent_recall5": r["task_d_centered"]["category_recall5"],
                "task_d_cent_mrr": r["task_d_centered"]["category_mrr"],
                "task_e_cent_worst_2afc": r["task_e_centered"]["worst_group_2afc"],
                "task_e_cent_best_2afc": r["task_e_centered"]["best_group_2afc"],
                "task_e_cent_gap": r["task_e_centered"]["disparity_gap_2afc"],
            })
    pd.DataFrame(rows).to_csv(out_dir / "five_tasks_ablation_summary.csv", index=False)
    logger.info(f"Completed all evaluations and saved to {out_dir}")


if __name__ == "__main__":
    main()
