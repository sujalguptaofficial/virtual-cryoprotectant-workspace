# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only

"""Experiment 4: Stage 4 surrogate benchmark (nested CV vs tuned external models), active-learning ablation, Hopkins CWR, and Kleinhans 2P ODE convergence."""

from __future__ import annotations

from collections import Counter
import json
import math
import os
import statistics
import tempfile
import time
import warnings
import zipfile
from pathlib import Path
from typing import Any, Callable

import lightgbm as lgb
import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import ttest_rel, wilcoxon
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import (
    GLOBAL_SEED,
    ORCA_CPCM_ZIP_PATH,
    ORCA_LOCAL_CACHE_DIR,
    RESULTS_DIR,
    VCW_DATA_DIR,
    VT2005_DIR_DEFAULT,
    ensure_output_dirs,
    ensure_vcw_on_path,
    write_csv,
    write_json,
)


def _expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> float:
    """Compute n-bin Expected Calibration Error (ECE) on probabilities in [0, 1]."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b_i in range(n_bins):
        lo, hi = bins[b_i], bins[b_i + 1]
        if b_i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def _bootstrap_metric_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 2000,
    seed: int = GLOBAL_SEED,
) -> tuple[float, float]:
    """Stratified group-clustered bootstrap 95% confidence interval preserving composition clusters."""
    rng = np.random.default_rng(seed)
    group_to_idx: dict[str, np.ndarray] = {}
    for g in sorted(set(groups.tolist())):
        group_to_idx[g] = np.where(groups == g)[0]
    neg_groups = [g for g, idx in group_to_idx.items() if np.any(y_true[idx] == 0)]
    pos_only_groups = [g for g, idx in group_to_idx.items() if np.all(y_true[idx] == 1)]

    vals: list[float] = []
    for _ in range(n_boot):
        if neg_groups and pos_only_groups:
            g_neg = rng.choice(neg_groups, size=len(neg_groups), replace=True).tolist()
            g_pos = rng.choice(pos_only_groups, size=len(pos_only_groups), replace=True).tolist()
            idx = np.concatenate([group_to_idx[g] for g in g_neg + g_pos])
        else:
            all_g = list(group_to_idx.keys())
            g_draw = rng.choice(all_g, size=len(all_g), replace=True).tolist()
            idx = np.concatenate([group_to_idx[g] for g in g_draw])
        if len(set(y_true[idx].tolist())) < 2:
            continue
        try:
            v = float(metric_fn(y_true[idx], y_prob[idx]))
            if math.isfinite(v):
                vals.append(v)
        except Exception:
            continue
    if not vals:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


class ClosedFormRBFKernelRidge:
    """Closed-form RBF-kernel ridge probability estimator: alpha = (K + lam*I)^-1 y (CPU closed form)."""

    def __init__(self, gamma: float = 0.1, lam: float = 1.0) -> None:
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.scaler_ = StandardScaler()
        self.X_tr_: np.ndarray | None = None
        self.dual_coef_: np.ndarray | None = None

    def _rbf(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        d2 = np.sum(A**2, axis=1, keepdims=True) + np.sum(B**2, axis=1) - 2.0 * (A @ B.T)
        return np.exp(-self.gamma * np.maximum(d2, 0.0))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ClosedFormRBFKernelRidge":
        Xs = self.scaler_.fit_transform(X)
        K = self._rbf(Xs, Xs)
        n = K.shape[0]
        self.X_tr_ = Xs
        self.dual_coef_ = np.linalg.solve(K + self.lam * np.eye(n), y.astype(float))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.X_tr_ is not None and self.dual_coef_ is not None
        Xs = self.scaler_.transform(X)
        K_test = self._rbf(Xs, self.X_tr_)
        return np.clip(K_test @ self.dual_coef_, 0.0, 1.0)


def _fit_bagged_lgbm(
    X_tr: np.ndarray,
    y_tr_cont: np.ndarray,
    X_val: np.ndarray,
    *,
    monotone_vec: list[int] | None,
    n_estimators: int = 85,
    learning_rate: float = 0.05,
    reg_lambda: float = 0.0,
    ensemble_size: int = 5,
    fold_seed: int = 1001,
) -> np.ndarray:
    rng = np.random.default_rng(fold_seed)
    n_tr = len(X_tr)
    min_leaf = max(2, min(5, n_tr // 5))
    num_leaves = max(4, min(15, (n_tr // min_leaf) + 1))
    preds = np.zeros((ensemble_size, len(X_val)), dtype=float)
    for s_i in range(ensemble_size):
        if ensemble_size == 1:
            b_idx = np.arange(n_tr)
        else:
            b_idx = rng.choice(n_tr, size=n_tr, replace=True)
            if np.std(y_tr_cont[b_idx]) < 1e-6:
                b_idx = np.arange(n_tr)
        kwargs: dict[str, Any] = {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "min_child_samples": min_leaf,
            "subsample_for_bin": max(20, n_tr),
            "reg_lambda": reg_lambda,
            "random_state": 200 + s_i,
            "n_jobs": 1,
            "verbose": -1,
        }
        if monotone_vec is not None:
            kwargs["monotone_constraints"] = list(monotone_vec)
        mdl = lgb.LGBMRegressor(**kwargs)
        mdl.fit(X_tr[b_idx], y_tr_cont[b_idx])
        preds[s_i] = np.clip(mdl.predict(X_val), 0.0, 1.0)
    return np.clip(np.mean(preds, axis=0), 0.0, 1.0)


def _inner_cv_select(
    X_tr: np.ndarray,
    y_bin_tr: np.ndarray,
    y_cont_tr: np.ndarray,
    groups_tr: np.ndarray,
    candidates_cfg: list[dict[str, Any]],
    fit_predict_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any], int], np.ndarray],
) -> dict[str, Any]:
    """Select best hyperparameters strictly inside an outer training fold via grouped inner CV (Brier score)."""
    pos_g = len(set(groups_tr[y_bin_tr == 1].tolist()))
    neg_g = len(set(groups_tr[y_bin_tr == 0].tolist()))
    n_inner = min(3, pos_g, neg_g)
    if n_inner < 2:
        return candidates_cfg[0]
    inner_cv = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=GLOBAL_SEED)
    best_cfg = candidates_cfg[0]
    best_score = float("inf")
    splits = list(inner_cv.split(X_tr, y_bin_tr, groups_tr))
    for cfg in candidates_cfg:
        oof = np.full(len(X_tr), 0.5, dtype=float)
        valid = True
        for f_i, (itr, ival) in enumerate(splits):
            if len(set(y_bin_tr[itr].tolist())) < 2:
                valid = False
                break
            oof[ival] = fit_predict_fn(
                X_tr[itr], y_bin_tr[itr], y_cont_tr[itr], groups_tr[itr], X_tr[ival], cfg, 500 + f_i
            )
        if not valid:
            continue
        score = float(brier_score_loss(y_bin_tr, np.clip(oof, 0.0, 1.0)))
        if score < best_score - 1e-12:
            best_score = score
            best_cfg = cfg
    return best_cfg


def _evaluate_dataset_surrogates(
    dataset_name: str,
    rows: list[dict[str, Any]],
    is_illustrative: bool,
) -> dict[str, Any]:
    """Run strictly leak-free StratifiedGroupKFold nested-CV benchmark across 10 models."""
    from vcw.pipeline_al import (
        _composition_group_key,
        _cooling_rate_feature,
        _featurize_rows,
        _glass_monotone_vector,
    )

    X_comp = _featurize_rows(rows)
    rate_col = _cooling_rate_feature(rows)
    has_rate = rate_col is not None
    X = np.hstack([X_comp, rate_col]) if has_rate else X_comp
    monotone_vec = _glass_monotone_vector(X.shape[1], has_rate)
    base_cols = [4, 10] if has_rate else [4]

    state_map = {"glass": 1.0, "haze": 0.45, "ice": 0.0}
    y_cont = np.array([state_map[str(r["state"])] for r in rows], dtype=float)
    y_bin = np.array([1 if str(r["state"]) == "glass" else 0 for r in rows], dtype=int)
    groups = np.array([_composition_group_key(r) for r in rows])

    pos_groups = len(set(groups[y_bin == 1].tolist()))
    neg_groups = len(set(groups[y_bin == 0].tolist()))
    n_folds = min(5, pos_groups, neg_groups)
    outer_cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=GLOBAL_SEED)
    outer_splits = list(outer_cv.split(X, y_bin, groups))

    # Build dense concentration sweep (10..60 wt% in 1 wt% steps) to test physical monotonicity
    sweep_solutes = [("DMSO", "CS(C)=O"), ("Ethylene glycol", "OCCO"), ("Glycerol", "OCC(O)CO")]
    sweep_rows_by_solute: dict[str, np.ndarray] = {}
    for s_name, s_smi in sweep_solutes:
        s_recs = [
            {
                "penetrating_cpa_name": s_name,
                "penetrating_cpa_smiles": s_smi,
                "penetrating_cpa_pct": float(wt),
                "amide_modulator_name": "None",
                "amide_modulator_smiles": "",
                "amide_modulator_pct": 0.0,
                "extracellular_sugar_name": "None",
                "extracellular_sugar_smiles": "",
                "extracellular_sugar_pct": 0.0,
                "water_pct": float(100.0 - wt),
            }
            for wt in range(10, 61)
        ]
        Xs_comp = _featurize_rows(s_recs)
        if has_rate:
            Xs_full = np.hstack([Xs_comp, np.full((len(s_recs), 1), math.log10(1062.0))])
        else:
            Xs_full = Xs_comp
        sweep_rows_by_solute[s_name] = Xs_full

    def _check_monotonicity(pred_fn: Callable[[np.ndarray], np.ndarray]) -> float:
        total_steps = 0
        violations = 0
        for Xs_full in sweep_rows_by_solute.values():
            p = np.asarray(pred_fn(Xs_full), dtype=float)
            diffs = np.diff(p)
            total_steps += len(diffs)
            violations += int(np.sum(diffs < -1e-6))
        return round(violations / max(total_steps, 1), 4)

    # Model specifications
    def _fit_pred_lgbm_default(Xtr, yb, yc, gtr, Xva, cfg, fseed):
        return _fit_bagged_lgbm(Xtr, yc, Xva, monotone_vec=monotone_vec, fold_seed=fseed)

    def _fit_pred_lgbm_tuned(Xtr, yb, yc, gtr, Xva, cfg, fseed):
        # Equalize inner and outer 5-seed bootstrap ensemble size for clean nested-CV selection
        return _fit_bagged_lgbm(
            Xtr,
            yc,
            Xva,
            monotone_vec=monotone_vec,
            n_estimators=cfg["n_estimators"],
            learning_rate=cfg["learning_rate"],
            reg_lambda=cfg["reg_lambda"],
            ensemble_size=5,
            fold_seed=fseed,
        )

    def _fit_pred_lgbm_unconstrained(Xtr, yb, yc, gtr, Xva, cfg, fseed):
        return _fit_bagged_lgbm(Xtr, yc, Xva, monotone_vec=None, fold_seed=fseed)

    def _fit_pred_lr_2feat(Xtr, yb, yc, gtr, Xva, cfg, fseed):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
        clf.fit(Xtr[:, base_cols], yb)
        return np.clip(clf.predict_proba(Xva[:, base_cols])[:, 1], 0.0, 1.0)

    def _fit_pred_lr_tuned(Xtr, yb, yc, gtr, Xva, cfg, fseed):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=cfg["C"],
                    l1_ratio=cfg["l1_ratio"],
                    solver="saga",
                    max_iter=3000,
                    random_state=GLOBAL_SEED,
                ),
            )
            clf.fit(Xtr, yb)
        return np.clip(clf.predict_proba(Xva)[:, 1], 0.0, 1.0)

    def _fit_pred_krr(Xtr, yb, yc, gtr, Xva, cfg, fseed):
        mdl = ClosedFormRBFKernelRidge(gamma=cfg["gamma"], lam=cfg["lam"])
        mdl.fit(Xtr, yc)
        return mdl.predict(Xva)

    def _fit_pred_rf(Xtr, yb, yc, gtr, Xva, cfg, fseed):
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=cfg["max_depth"],
            min_samples_leaf=cfg["min_samples_leaf"],
            random_state=GLOBAL_SEED,
            n_jobs=1,
        )
        clf.fit(Xtr, yb)
        return np.clip(clf.predict_proba(Xva)[:, 1], 0.0, 1.0)

    def _fit_pred_gb(Xtr, yb, yc, gtr, Xva, cfg, fseed):
        clf = GradientBoostingClassifier(
            n_estimators=cfg["n_estimators"],
            learning_rate=cfg["learning_rate"],
            max_depth=cfg["max_depth"],
            random_state=GLOBAL_SEED,
        )
        clf.fit(Xtr, yb)
        return np.clip(clf.predict_proba(Xva)[:, 1], 0.0, 1.0)

    def _fit_pred_svc(Xtr, yb, yc, gtr, Xva, cfg, fseed):
        # Strictly composition-grouped inner calibration so duplicate compositions never split across calibration folds
        pos_g = len(set(gtr[yb == 1].tolist()))
        neg_g = len(set(gtr[yb == 0].tolist()))
        cv_k = min(3, pos_g, neg_g)
        if cv_k >= 2:
            cal_cv: Any = list(StratifiedGroupKFold(n_splits=cv_k, shuffle=True, random_state=GLOBAL_SEED).split(Xtr, yb, gtr))
        else:
            min_cls = int(np.min(np.bincount(yb)))
            cal_cv = max(2, min(3, min_cls))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            base_svc = SVC(C=cfg["C"], gamma=cfg["gamma"], kernel="rbf", random_state=GLOBAL_SEED)
            clf = make_pipeline(
                StandardScaler(),
                CalibratedClassifierCV(base_svc, cv=cal_cv, ensemble=False),
            )
            clf.fit(Xtr, yb)
        return np.clip(clf.predict_proba(Xva)[:, 1], 0.0, 1.0)

    def _fit_pred_mlp(Xtr, yb, yc, gtr, Xva, cfg, fseed):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = make_pipeline(
                StandardScaler(),
                MLPClassifier(
                    hidden_layer_sizes=cfg["hidden"],
                    alpha=cfg["alpha"],
                    max_iter=1200,
                    random_state=GLOBAL_SEED,
                ),
            )
            clf.fit(Xtr, yb)
        return np.clip(clf.predict_proba(Xva)[:, 1], 0.0, 1.0)

    model_specs: list[tuple[str, str, str, list[dict[str, Any]], Callable]] = [
        ("vcw_monotone_lgbm_default", "VCW Monotone 5-Seed LightGBM (default)", "continuous_0_0.45_1", [{}], _fit_pred_lgbm_default),
        (
            "vcw_monotone_lgbm_tuned",
            "VCW Monotone 5-Seed LightGBM (nested-CV tuned)",
            "continuous_0_0.45_1",
            [
                {"n_estimators": ne, "learning_rate": lr, "reg_lambda": rl}
                for ne in (40, 85, 140)
                for lr in (0.03, 0.05, 0.10)
                for rl in (0.0, 2.0)
            ],
            _fit_pred_lgbm_tuned,
        ),
        ("lgbm_unconstrained_ablation", "Unconstrained 5-Seed LightGBM (no monotone)", "continuous_0_0.45_1", [{}], _fit_pred_lgbm_unconstrained),
        ("lr_2feat_vcw_baseline", "Logistic Regression (VCW 2-feature L2)", "binary_glass_vs_other", [{}], _fit_pred_lr_2feat),
        (
            "lr_full_tuned",
            "Logistic Regression (full features, tuned L1/L2)",
            "binary_glass_vs_other",
            [{"C": c, "l1_ratio": r} for c in (0.1, 0.5, 2.0, 10.0) for r in (0.0, 1.0)],
            _fit_pred_lr_tuned,
        ),
        (
            "closed_form_rbf_krr_tuned",
            "Closed-Form RBF-Kernel Ridge (tuned)",
            "continuous_0_0.45_1",
            [{"gamma": g, "lam": l} for g in (0.02, 0.08, 0.25, 0.8) for l in (0.05, 0.25, 1.0, 4.0)],
            _fit_pred_krr,
        ),
        (
            "random_forest_tuned",
            "Random Forest (nested-CV tuned)",
            "binary_glass_vs_other",
            [{"max_depth": md, "min_samples_leaf": msl} for md in (2, 4, None) for msl in (1, 2, 3)],
            _fit_pred_rf,
        ),
        (
            "gradient_boosting_tuned",
            "Gradient Boosting (nested-CV tuned)",
            "binary_glass_vs_other",
            [{"n_estimators": ne, "learning_rate": lr, "max_depth": md} for ne in (40, 100) for lr in (0.05, 0.1) for md in (1, 2, 3)],
            _fit_pred_gb,
        ),
        (
            "svc_rbf_tuned",
            "SVC (RBF, probability calibrated, tuned)",
            "binary_glass_vs_other",
            [{"C": c, "gamma": g} for c in (0.5, 2.0, 10.0) for g in ("scale", 0.1, 0.3)],
            _fit_pred_svc,
        ),
        (
            "mlp_tuned",
            "MLP Classifier (nested-CV tuned)",
            "binary_glass_vs_other",
            [{"hidden": h, "alpha": a} for h in ((16,), (32, 16)) for a in (0.01, 0.1, 1.0)],
            _fit_pred_mlp,
        ),
    ]

    model_rows: list[dict[str, Any]] = []
    oof_store: dict[str, list[float]] = {}

    for m_key, m_label, target_enc, cfg_grid, fn in model_specs:
        t0 = time.perf_counter()
        oof = np.zeros(len(rows), dtype=float)
        chosen_cfgs: list[dict[str, Any]] = []
        fold_mono_rates: list[float] = []
        for f_i, (tr_idx, va_idx) in enumerate(outer_splits):
            best_cfg = (
                cfg_grid[0]
                if len(cfg_grid) == 1
                else _inner_cv_select(X[tr_idx], y_bin[tr_idx], y_cont[tr_idx], groups[tr_idx], cfg_grid, fn)
            )
            chosen_cfgs.append(best_cfg)
            oof[va_idx] = fn(X[tr_idx], y_bin[tr_idx], y_cont[tr_idx], groups[tr_idx], X[va_idx], best_cfg, 1001 + f_i)
            fold_mono = _check_monotonicity(
                lambda X_s, ti=tr_idx, bc=best_cfg, fs=1001 + f_i: fn(
                    X[ti], y_bin[ti], y_cont[ti], groups[ti], X_s, bc, fs
                )
            )
            fold_mono_rates.append(fold_mono)
        elapsed_s = time.perf_counter() - t0

        # Primary monotonicity violation rate: leak-free average across all n_folds outer models
        mono_viol_mean = round(float(np.mean(fold_mono_rates)), 4)
        mono_viol_std = round(float(np.std(fold_mono_rates, ddof=1)) if len(fold_mono_rates) > 1 else 0.0, 4)
        # Also evaluate full-data refit using the modal hyperparameter selected across outer folds
        cfg_counts = Counter(json.dumps(c, sort_keys=True) for c in chosen_cfgs)
        modal_cfg = json.loads(cfg_counts.most_common(1)[0][0])
        mono_viol_full = _check_monotonicity(lambda X_s: fn(X, y_bin, y_cont, groups, X_s, modal_cfg, 1001))

        oof_clip = np.clip(oof, 1e-6, 1.0 - 1e-6)
        auc_val = float(roc_auc_score(y_bin, oof))
        pr_val = float(average_precision_score(y_bin, oof))
        brier_val = float(brier_score_loss(y_bin, oof))
        ll_val = float(log_loss(y_bin, oof_clip))
        ece_val = _expected_calibration_error(y_bin, oof, n_bins=5)

        auc_ci = _bootstrap_metric_ci(y_bin, oof, groups, roc_auc_score)
        pr_ci = _bootstrap_metric_ci(y_bin, oof, groups, average_precision_score)
        brier_ci = _bootstrap_metric_ci(y_bin, oof, groups, brier_score_loss)

        oof_store[m_key] = [round(float(v), 5) for v in oof]
        model_rows.append(
            {
                "dataset": dataset_name,
                "is_illustrative_sample": is_illustrative,
                "model_key": m_key,
                "model_label": m_label,
                "target_encoding": target_enc,
                "n_rows": len(rows),
                "n_groups": len(set(groups.tolist())),
                "n_folds": n_folds,
                "oof_roc_auc": round(auc_val, 4),
                "roc_auc_ci95_lo": auc_ci[0],
                "roc_auc_ci95_hi": auc_ci[1],
                "oof_pr_auc": round(pr_val, 4),
                "pr_auc_ci95_lo": pr_ci[0],
                "pr_auc_ci95_hi": pr_ci[1],
                "oof_brier": round(brier_val, 4),
                "brier_ci95_lo": brier_ci[0],
                "brier_ci95_hi": brier_ci[1],
                "oof_log_loss": round(ll_val, 4),
                "oof_ece_5bin": round(ece_val, 4),
                "monotonicity_violation_rate": mono_viol_mean,
                "monotonicity_violation_std": mono_viol_std,
                "monotonicity_violation_full_refit": mono_viol_full,
                "runtime_s": round(elapsed_s, 3),
            }
        )

    return {
        "dataset": dataset_name,
        "is_illustrative_sample": is_illustrative,
        "is_measured_empirical": not is_illustrative,
        "dataset_role": (
            "illustrative_synthetic_3class_schema_stress_test_not_measured_data"
            if is_illustrative
            else "measured_single_solute_hopkins2012_vitrification"
        ),
        "bootstrap_resamples": 2000,
        "n_rows": len(rows),
        "n_glass": int(np.sum(y_bin == 1)),
        "n_not_glass": int(np.sum(y_bin == 0)),
        "n_unique_compositions": len(set(groups.tolist())),
        "n_folds": n_folds,
        "cooling_rate_feature_used": has_rate,
        "y_true_bin": y_bin.tolist(),
        "models": model_rows,
        "oof_predictions": oof_store,
    }


def _load_hopkins_solvation_records(sol_smiles: set[str]) -> list[dict[str, Any]]:
    """Run Stage 2 with VT-2005 + the 26 self-computed ORCA CPCM profiles so sucrose also gets real solvation."""
    from vcw import stage2_solvation as s2

    cands = [
        {"catalog_id": f"HK_{i:02d}", "chemical_name": smi, "canonical_smiles": smi}
        for i, smi in enumerate(sorted(sol_smiles), 1)
    ]
    old_vt = os.environ.get("VCW_VT2005_DIR")
    old_orca = os.environ.get("VCW_ORCACOSMO_DIR")
    with tempfile.TemporaryDirectory(prefix="vcw_exp4_al_orca_") as tmp_str:
        orca_dir = Path(tmp_str)
        if ORCA_CPCM_ZIP_PATH.is_file():
            with zipfile.ZipFile(ORCA_CPCM_ZIP_PATH, "r") as zf:
                for nm in zf.namelist():
                    if nm.endswith(".orcacosmo"):
                        (orca_dir / Path(nm).name).write_bytes(zf.read(nm))
        elif ORCA_LOCAL_CACHE_DIR.is_dir():
            for src in sorted(ORCA_LOCAL_CACHE_DIR.glob("*.orcacosmo")):
                (orca_dir / src.name).write_bytes(src.read_bytes())
        try:
            os.environ["VCW_VT2005_DIR"] = str(VT2005_DIR_DEFAULT)
            os.environ["VCW_ORCACOSMO_DIR"] = str(orca_dir)
            s2._ORCACOSMO_DIR_CACHE.clear()
            out = s2.evaluate_solvation_stage(cands, temps_k=[298.15, 253.15])
            return list(out["records"])
        finally:
            if old_vt is None:
                os.environ.pop("VCW_VT2005_DIR", None)
            else:
                os.environ["VCW_VT2005_DIR"] = old_vt
            if old_orca is None:
                os.environ.pop("VCW_ORCACOSMO_DIR", None)
            else:
                os.environ["VCW_ORCACOSMO_DIR"] = old_orca
            s2._ORCACOSMO_DIR_CACHE.clear()


def _paired_p_values(vals_a: list[float], vals_b: list[float]) -> dict[str, float | None]:
    """Compute two-sided paired t-test and Wilcoxon signed-rank p-values cleanly across seeds."""
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    diff = a - b
    mean_diff = round(float(np.mean(diff)), 4)
    if np.all(np.abs(diff) < 1e-12):
        return {"mean_diff_a_minus_b": 0.0, "paired_t_p": 1.0, "wilcoxon_p": 1.0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t_p = float(ttest_rel(a, b).pvalue)
        try:
            w_p = float(wilcoxon(a, b, zero_method="wilcox").pvalue)
        except ValueError:
            w_p = 1.0
    return {
        "mean_diff_a_minus_b": mean_diff,
        "paired_t_p": round(t_p, 4) if math.isfinite(t_p) else None,
        "wilcoxon_p": round(w_p, 4) if math.isfinite(w_p) else None,
    }


def _run_retrospective_active_learning(hopkins_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Simulate group-disjoint retrospective active learning (20 seeds) on Hopkins 2012 with fixed held-out evaluation.

    Improvements over naive pool-remainder benchmarks:
    1. Every seed partitions composition groups cleanly into a fixed held-out test set (5 pure-glass + 3 pure-ice
       groups = 8 groups, zero composition overlap with the active-learning pool) so generalization ROC-AUC and
       Brier score are evaluated on identical held-out formulations across all policies (no depleted-pool artifact).
    2. Round 0 initial labeled sets (3 glass + 3 ice groups) are strictly composition-group-disjoint from the
       unlabeled pool across 20/20 seeds (zero Round 0 composition leakage).
    3. Includes vcw_production_tiered (mirroring pipeline_al.py's +1.50 glass tier bonus, +0.60 non-binary
       bonus, same_chem 1.0 vs 0.35 L2 proximity weighting, -0.035 triplet & -0.032 solute repeat penalties,
       and homogeneous Stage 2 ORCA CPCM solvation including sucrose) alongside vcw_ucb_solvation_l2,
       ucb_only, pure_greedy, pure_uncertainty, and random.
    4. Hopkins Table 1 CWR bonus remains strictly disabled (cwr_bonus = 0) to prevent target leakage.
    """
    from vcw.pipeline_al import (
        GLASS_PROB_MIN,
        _build_solute_lngamma_map,
        _composition_group_key,
        _cooling_rate_feature,
        _featurize_rows,
        _glass_monotone_vector,
        _mixture_solute_ln_gamma_253k,
        _select_plate_preferred_engine,
    )

    X_comp = _featurize_rows(hopkins_rows)
    rate_col = _cooling_rate_feature(hopkins_rows)
    assert rate_col is not None
    X_all = np.hstack([X_comp, rate_col])
    mono_vec = _glass_monotone_vector(X_all.shape[1], True)

    y_bin = np.array([1 if r["state"] == "glass" else 0 for r in hopkins_rows], dtype=int)
    y_cont = y_bin.astype(float)
    y_stable_glass = np.array(
        [
            1
            if (
                r["state"] == "glass"
                and r.get("critical_warming_rate_c_min") is not None
                and float(r["critical_warming_rate_c_min"]) <= 60000.0
            )
            else 0
            for r in hopkins_rows
        ],
        dtype=int,
    )
    groups = [_composition_group_key(r) for r in hopkins_rows]
    group_to_indices: dict[str, list[int]] = {}
    for idx_r, g_k in enumerate(groups):
        group_to_indices.setdefault(g_k, []).append(idx_r)

    pure_glass_groups = sorted(g for g, idxs in group_to_indices.items() if all(y_bin[i] == 1 for i in idxs))
    pure_ice_groups = sorted(g for g, idxs in group_to_indices.items() if all(y_bin[i] == 0 for i in idxs))
    all_groups_sorted = sorted(group_to_indices.keys())

    # Precompute homogeneous Stage 2 solvation bonus (including ORCA CPCM sucrose; zero Hopkins CWR usage)
    sol_smiles = {
        str(r.get(col) or "").strip()
        for r in hopkins_rows
        for col in ("penetrating_cpa_smiles", "amide_modulator_smiles", "extracellular_sugar_smiles")
        if str(r.get(col) or "").strip()
    }
    s2_recs = _load_hopkins_solvation_records(sol_smiles)
    lng_map = _build_solute_lngamma_map(sol_smiles, s2_recs)
    pref_eng = _select_plate_preferred_engine(sol_smiles, lng_map)
    pool_lng = [_mixture_solute_ln_gamma_253k(r, lng_map, preferred_engine=pref_eng)[0] for r in hopkins_rows]
    solv_bonus = np.array([float(np.clip(-0.042 * v, -0.025, 0.068)) if v is not None else 0.0 for v in pool_lng])
    comp_coords = X_all[:, :3]
    primary_solutes = [
        str(r.get("penetrating_cpa_smiles") or r.get("extracellular_sugar_smiles") or r.get("penetrating_cpa_name") or "None")
        for r in hopkins_rows
    ]
    is_binary_arr = np.array(
        [
            sum(
                1
                for col in ("penetrating_cpa_pct", "amide_modulator_pct", "extracellular_sugar_pct")
                if float(r.get(col) or 0.0) > 1e-6
            )
            == 1
            for r in hopkins_rows
        ],
        dtype=bool,
    )
    X_std_all = StandardScaler().fit_transform(X_all)

    policies = (
        "random",
        "pure_greedy",
        "pure_uncertainty",
        "ucb_only",
        "vcw_ucb_solvation_l2",
        "vcw_production_tiered",
    )
    n_seeds = 20
    n_rounds = 4
    batch_size = 4
    n_total = len(hopkins_rows)

    traj: dict[str, dict[int, dict[str, list[float]]]] = {
        pol: {
            rd: {
                "cum_glass": [],
                "cum_stable_glass": [],
                "fixed_test_brier": [],
                "fixed_test_auc": [],
                "coverage_nn_dist": [],
            }
            for rd in range(n_rounds + 1)
        }
        for pol in policies
    }

    round0_group_leak_count = 0
    for seed_i in range(n_seeds):
        init_rng = np.random.default_rng(7000 + seed_i)
        # Disjoint fixed test set: 5 pure-glass groups + 3 pure-ice groups (8 groups)
        test_g_glass = init_rng.choice(pure_glass_groups, size=5, replace=False).tolist()
        test_g_ice = init_rng.choice(pure_ice_groups, size=3, replace=False).tolist()
        test_groups = set(test_g_glass + test_g_ice)
        test_idx = sorted(i for g in test_groups for i in group_to_indices[g])

        # Remaining AL pool groups (24 groups, ~27-28 rows)
        rem_glass_g = [g for g in pure_glass_groups if g not in test_groups]
        rem_ice_g = [g for g in pure_ice_groups if g not in test_groups]
        init_g_glass = init_rng.choice(rem_glass_g, size=3, replace=False).tolist()
        init_g_ice = init_rng.choice(rem_ice_g, size=3, replace=False).tolist()
        init_groups = set(init_g_glass + init_g_ice)
        # Pick 1 representative row per chosen Round 0 group; exclude all rows of init_groups from pool to guarantee zero leakage
        init_obs = sorted(group_to_indices[g][0] for g in init_groups)
        init_group_all_rows = {i for g in init_groups for i in group_to_indices[g]}
        pool_indices = sorted(
            i for g in all_groups_sorted if g not in test_groups and g not in init_groups for i in group_to_indices[g]
        )
        # Verify strictly zero group overlap among init_obs, pool_indices, and test_idx
        if ({groups[i] for i in init_obs} & {groups[i] for i in pool_indices}) or (
            {groups[i] for i in init_obs} & {groups[i] for i in test_idx}
        ):
            round0_group_leak_count += 1
        _ = init_group_all_rows

        for pol in policies:
            pol_rng = np.random.default_rng(9000 + seed_i)
            observed = list(init_obs)
            avail_pool = list(pool_indices)

            for rd in range(n_rounds + 1):
                expected_obs = 6 + rd * batch_size
                assert len(observed) == expected_obs, f"Expected {expected_obs} observed wells, got {len(observed)}"
                obs_set = set(observed)
                unlab = [i for i in avail_pool if i not in obs_set]

                X_obs = X_all[observed]
                y_obs = y_cont[observed]
                boot_rng = np.random.default_rng(1001 + rd * 17 + seed_i)
                boot_preds = np.zeros((5, n_total), dtype=float)
                min_leaf = max(2, min(5, len(X_obs) // 5))
                num_leaves = max(4, min(15, (len(X_obs) // min_leaf) + 1))
                for b_i in range(5):
                    b_idx = boot_rng.choice(len(X_obs), size=len(X_obs), replace=True)
                    if np.std(y_obs[b_idx]) < 1e-6:
                        b_idx = np.arange(len(X_obs))
                    mdl = lgb.LGBMRegressor(
                        n_estimators=85,
                        learning_rate=0.05,
                        num_leaves=num_leaves,
                        min_child_samples=min_leaf,
                        subsample_for_bin=max(20, len(X_obs)),
                        monotone_constraints=mono_vec,
                        random_state=200 + b_i,
                        n_jobs=1,
                        verbose=-1,
                    )
                    mdl.fit(X_obs[b_idx], y_obs[b_idx])
                    boot_preds[b_i] = np.clip(mdl.predict(X_all), 0.0, 1.0)
                mean_p = np.mean(boot_preds, axis=0)
                std_p = np.std(boot_preds, axis=0)

                # Record discovery & fixed held-out test generalization at round rd
                traj[pol][rd]["cum_glass"].append(float(np.sum(y_bin[observed])))
                traj[pol][rd]["cum_stable_glass"].append(float(np.sum(y_stable_glass[observed])))
                y_te = y_bin[test_idx]
                p_te = mean_p[test_idx]
                traj[pol][rd]["fixed_test_brier"].append(float(brier_score_loss(y_te, p_te)))
                traj[pol][rd]["fixed_test_auc"].append(float(roc_auc_score(y_te, p_te)))
                # Coverage distance from fixed held-out + remaining unlabeled pool to observed set
                cov_targets = sorted(set(unlab) | set(test_idx))
                dmat = np.linalg.norm(X_std_all[cov_targets][:, None, :] - X_std_all[observed][None, :, :], axis=2)
                traj[pol][rd]["coverage_nn_dist"].append(float(np.mean(np.min(dmat, axis=1))))

                if rd == n_rounds or not unlab:
                    break

                k_take = min(batch_size, len(unlab))
                if pol == "random":
                    picks = pol_rng.choice(unlab, size=k_take, replace=False).tolist()
                elif pol == "pure_greedy":
                    picks = sorted(unlab, key=lambda idx: float(mean_p[idx]), reverse=True)[:k_take]
                elif pol == "pure_uncertainty":
                    picks = sorted(unlab, key=lambda idx: float(std_p[idx]), reverse=True)[:k_take]
                elif pol == "ucb_only":
                    ucb_vals = mean_p + 1.2 * std_p
                    picks = sorted(unlab, key=lambda idx: float(ucb_vals[idx]), reverse=True)[:k_take]
                elif pol == "vcw_ucb_solvation_l2":
                    avail = set(unlab)
                    max_prox = np.zeros(n_total, dtype=float)
                    for prev_i in observed:
                        dists = np.linalg.norm(comp_coords - comp_coords[prev_i], axis=1)
                        same_chem = np.array([1.0 if primary_solutes[j] == primary_solutes[prev_i] else 0.35 for j in range(n_total)])
                        np.maximum(max_prox, same_chem * np.exp(-dists / 5.5), out=max_prox)
                    picks = []
                    base_ucb = mean_p + 1.2 * std_p + solv_bonus
                    for _ in range(k_take):
                        best_i = max(avail, key=lambda idx: float(base_ucb[idx] - 0.30 * max_prox[idx]))
                        picks.append(best_i)
                        avail.remove(best_i)
                        dists = np.linalg.norm(comp_coords - comp_coords[best_i], axis=1)
                        same_chem = np.array([1.0 if primary_solutes[j] == primary_solutes[best_i] else 0.35 for j in range(n_total)])
                        np.maximum(max_prox, same_chem * np.exp(-dists / 5.5), out=max_prox)
                else:
                    # vcw_production_tiered: exact pipeline_al.py primary-candidate step bonuses (+1.50 glass, +0.60 non-binary),
                    # same_chem 1.0 vs 0.35 L2 proximity penalty (-0.30), and repeat count penalties (-0.035 triplet, -0.032 solute)
                    avail = set(unlab)
                    max_prox = np.zeros(n_total, dtype=float)
                    sol_counts: dict[str, int] = {}
                    for prev_i in observed:
                        ps_prev = primary_solutes[prev_i]
                        sol_counts[ps_prev] = sol_counts.get(ps_prev, 0) + 1
                        dists = np.linalg.norm(comp_coords - comp_coords[prev_i], axis=1)
                        same_chem = np.array([1.0 if primary_solutes[j] == ps_prev else 0.35 for j in range(n_total)])
                        np.maximum(max_prox, same_chem * np.exp(-dists / 5.5), out=max_prox)
                    picks = []
                    tier_bonus = np.where(mean_p >= GLASS_PROB_MIN, 1.50, 0.0) + np.where(~is_binary_arr, 0.60, 0.0)
                    base_score = mean_p + 1.2 * std_p + solv_bonus + tier_bonus
                    for _ in range(k_take):
                        best_i = max(
                            avail,
                            key=lambda idx: float(
                                base_score[idx]
                                - 0.30 * max_prox[idx]
                                - (0.035 + 0.032) * sol_counts.get(primary_solutes[idx], 0)
                            ),
                        )
                        picks.append(best_i)
                        avail.remove(best_i)
                        ps_best = primary_solutes[best_i]
                        sol_counts[ps_best] = sol_counts.get(ps_best, 0) + 1
                        dists = np.linalg.norm(comp_coords - comp_coords[best_i], axis=1)
                        same_chem = np.array([1.0 if primary_solutes[j] == ps_best else 0.35 for j in range(n_total)])
                        np.maximum(max_prox, same_chem * np.exp(-dists / 5.5), out=max_prox)
                observed.extend(int(p) for p in picks)

    summary_rows: list[dict[str, Any]] = []
    for pol in policies:
        for rd in range(n_rounds + 1):
            d = traj[pol][rd]
            n_obs = 6 + rd * batch_size

            def _m_se(vals: list[float]) -> tuple[float | None, float | None]:
                if not vals:
                    return None, None
                m = float(np.mean(vals))
                se = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
                return round(m, 4), round(se, 4)

            cg_m, cg_se = _m_se(d["cum_glass"])
            cs_m, cs_se = _m_se(d["cum_stable_glass"])
            br_m, br_se = _m_se(d["fixed_test_brier"])
            au_m, au_se = _m_se(d["fixed_test_auc"])
            cv_m, cv_se = _m_se(d["coverage_nn_dist"])
            summary_rows.append(
                {
                    "policy": pol,
                    "round": rd,
                    "n_labeled": n_obs,
                    "cum_glass_mean": cg_m,
                    "cum_glass_se": cg_se,
                    "cum_stable_glass_mean": cs_m,
                    "cum_stable_glass_se": cs_se,
                    "fixed_test_brier_mean": br_m,
                    "fixed_test_brier_se": br_se,
                    "fixed_test_auc_mean": au_m,
                    "fixed_test_auc_se": au_se,
                    "coverage_nn_dist_mean": cv_m,
                    "coverage_nn_dist_se": cv_se,
                }
            )

    # Exact paired statistical tests across 20 seeds against UCB-only
    paired_tests: dict[str, dict[str, Any]] = {}
    for pol_cmp in ("vcw_ucb_solvation_l2", "vcw_production_tiered"):
        paired_tests[f"{pol_cmp}_vs_ucb_only"] = {}
        for rd in range(1, n_rounds + 1):
            paired_tests[f"{pol_cmp}_vs_ucb_only"][f"round_{rd}"] = {
                "cum_stable_glass": _paired_p_values(
                    traj[pol_cmp][rd]["cum_stable_glass"], traj["ucb_only"][rd]["cum_stable_glass"]
                ),
                "cum_glass": _paired_p_values(
                    traj[pol_cmp][rd]["cum_glass"], traj["ucb_only"][rd]["cum_glass"]
                ),
                "fixed_test_auc": _paired_p_values(
                    traj[pol_cmp][rd]["fixed_test_auc"], traj["ucb_only"][rd]["fixed_test_auc"]
                ),
                "coverage_nn_dist": _paired_p_values(
                    traj[pol_cmp][rd]["coverage_nn_dist"], traj["ucb_only"][rd]["coverage_nn_dist"]
                ),
            }

    return {
        "n_seeds": n_seeds,
        "n_rounds": n_rounds,
        "initial_labeled": 6,
        "batch_size": batch_size,
        "total_dataset_rows": n_total,
        "fixed_test_groups_per_seed": 8,
        "group_disjoint_round0_leaks": round0_group_leak_count,
        "solvation_engine_used": pref_eng or "per_well_fallback",
        "total_glass_in_dataset": int(np.sum(y_bin)),
        "total_stable_glass_in_dataset": int(np.sum(y_stable_glass)),
        "cwr_prior_disabled_to_prevent_hopkins_leakage": True,
        "paired_tests_vs_ucb_only": paired_tests,
        "trajectories": summary_rows,
    }


def _evaluate_hopkins_cwr(hopkins_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit Hopkins (2012) Table 1 CWR accuracy across all 22 measured rows + 12 out-of-range gating probes."""
    from vcw.pipeline_al import estimate_critical_warming_rate

    cwr_rows: list[dict[str, Any]] = []
    for r in hopkins_rows:
        obs_cwr = r.get("critical_warming_rate_c_min")
        if obs_cwr is None:
            continue
        obs_val = float(obs_cwr)
        pred_val, pred_risk, note = estimate_critical_warming_rate(r)
        sol_name = r["penetrating_cpa_name"] if r["penetrating_cpa_pct"] > 0 else r["extracellular_sugar_name"]
        sol_wt = r["penetrating_cpa_pct"] if r["penetrating_cpa_pct"] > 0 else r["extracellular_sugar_pct"]
        obs_risk = "low" if obs_val <= 1000.0 else ("moderate" if obs_val <= 60000.0 else "high")
        assert pred_val is not None
        ratio = max(pred_val / obs_val, obs_val / pred_val)
        log10_err = math.log10(pred_val) - math.log10(obs_val)
        cwr_rows.append(
            {
                "well_id": str(r.get("record_id") or r.get("well_id") or ""),
                "solute_name": sol_name,
                "solute_wt_pct": float(sol_wt),
                "obs_cwr_c_min": round(obs_val, 1),
                "pred_cwr_c_min": round(float(pred_val), 1),
                "error_ratio": round(ratio, 4),
                "log10_err": round(log10_err, 4),
                "obs_risk_tier": obs_risk,
                "pred_risk_tier": pred_risk,
                "tier_match": obs_risk == pred_risk,
            }
        )

    obs_log = np.array([math.log10(r["obs_cwr_c_min"]) for r in cwr_rows])
    pred_log = np.array([math.log10(r["pred_cwr_c_min"]) for r in cwr_rows])
    ss_res = float(np.sum((obs_log - pred_log) ** 2))
    ss_tot = float(np.sum((obs_log - np.mean(obs_log)) ** 2))
    r2_log10 = 1.0 - ss_res / max(ss_tot, 1e-12)
    ratios = [r["error_ratio"] for r in cwr_rows]

    # Per-solute log10 R^2 and median error ratio
    per_solute: dict[str, dict[str, Any]] = {}
    for sol in sorted({r["solute_name"] for r in cwr_rows}):
        sub = [r for r in cwr_rows if r["solute_name"] == sol]
        ol = np.array([math.log10(x["obs_cwr_c_min"]) for x in sub])
        pl = np.array([math.log10(x["pred_cwr_c_min"]) for x in sub])
        sr = float(np.sum((ol - pl) ** 2))
        st = float(np.sum((ol - np.mean(ol)) ** 2))
        per_solute[sol] = {
            "n_rows": len(sub),
            "r2_log10": round(1.0 - sr / max(st, 1e-12), 4),
            "mae_log10": round(float(np.mean(np.abs(ol - pl))), 4),
            "median_error_ratio": round(float(statistics.median([x["error_ratio"] for x in sub])), 4),
            "max_error_ratio": round(float(max(x["error_ratio"] for x in sub)), 4),
        }

    # Out-of-range & unfitted solute gating audit (must ALL return None / "unknown")
    oor_probes = [
        ("DMSO 25 wt% (below 40-46% window)", {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 25.0, "amide_modulator_smiles": "", "amide_modulator_pct": 0.0, "extracellular_sugar_smiles": "", "extracellular_sugar_pct": 0.0, "water_pct": 75.0}),
        ("DMSO 55 wt% (above 40-46% window)", {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 55.0, "amide_modulator_smiles": "", "amide_modulator_pct": 0.0, "extracellular_sugar_smiles": "", "extracellular_sugar_pct": 0.0, "water_pct": 45.0}),
        ("EG 30 wt% (below 40-50% window)", {"penetrating_cpa_smiles": "OCCO", "penetrating_cpa_pct": 30.0, "amide_modulator_smiles": "", "amide_modulator_pct": 0.0, "extracellular_sugar_smiles": "", "extracellular_sugar_pct": 0.0, "water_pct": 70.0}),
        ("EG 60 wt% (above 40-50% window)", {"penetrating_cpa_smiles": "OCCO", "penetrating_cpa_pct": 60.0, "amide_modulator_smiles": "", "amide_modulator_pct": 0.0, "extracellular_sugar_smiles": "", "extracellular_sugar_pct": 0.0, "water_pct": 40.0}),
        ("Glycerol 30 wt% (below 40-54% window)", {"penetrating_cpa_smiles": "OCC(O)CO", "penetrating_cpa_pct": 30.0, "amide_modulator_smiles": "", "amide_modulator_pct": 0.0, "extracellular_sugar_smiles": "", "extracellular_sugar_pct": 0.0, "water_pct": 70.0}),
        ("Sucrose 40 wt% (below 58-64% window)", {"penetrating_cpa_smiles": "", "penetrating_cpa_pct": 0.0, "amide_modulator_smiles": "", "amide_modulator_pct": 0.0, "extracellular_sugar_smiles": "OC[C@H]1O[C@@](CO)(O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@@H](O)[C@@H]1O", "extracellular_sugar_pct": 40.0, "water_pct": 60.0}),
        ("Propylene glycol 45 wt% (unfitted solute)", {"penetrating_cpa_smiles": "CC(O)CO", "penetrating_cpa_pct": 45.0, "amide_modulator_smiles": "", "amide_modulator_pct": 0.0, "extracellular_sugar_smiles": "", "extracellular_sugar_pct": 0.0, "water_pct": 55.0}),
        ("Formamide 35 wt% (unfitted solute)", {"penetrating_cpa_smiles": "NC=O", "penetrating_cpa_pct": 35.0, "amide_modulator_smiles": "", "amide_modulator_pct": 0.0, "extracellular_sugar_smiles": "", "extracellular_sugar_pct": 0.0, "water_pct": 65.0}),
        ("Trehalose 60 wt% (unfitted disaccharide)", {"penetrating_cpa_smiles": "", "penetrating_cpa_pct": 0.0, "amide_modulator_smiles": "", "amide_modulator_pct": 0.0, "extracellular_sugar_smiles": "OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O", "extracellular_sugar_pct": 60.0, "water_pct": 40.0}),
        ("DMSO 25% + Formamide 15% (unfitted amide)", {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 25.0, "amide_modulator_smiles": "NC=O", "amide_modulator_pct": 15.0, "extracellular_sugar_smiles": "", "extracellular_sugar_pct": 0.0, "water_pct": 60.0}),
        ("PEG 200 30 wt% (below 42-52% window)", {"penetrating_cpa_smiles": "", "penetrating_cpa_pct": 0.0, "amide_modulator_smiles": "", "amide_modulator_pct": 0.0, "extracellular_sugar_smiles": "OCCOCCOCCOCCO", "extracellular_sugar_pct": 30.0, "water_pct": 70.0}),
        ("DMSO 20% + Sucrose 10% (30% below weighted window)", {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 20.0, "amide_modulator_smiles": "", "amide_modulator_pct": 0.0, "extracellular_sugar_smiles": "OC[C@H]1O[C@@](CO)(O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@@H](O)[C@@H]1O", "extracellular_sugar_pct": 10.0, "water_pct": 70.0}),
        ("DP6 + 6% (2R,3R)-2,3-BD (unfitted additive)", {"penetrating_cpa_smiles": "CS(C)=O", "penetrating_cpa_pct": 22.8, "amide_modulator_smiles": "", "amide_modulator_pct": 0.0, "extracellular_sugar_smiles": "", "extracellular_sugar_pct": 0.0, "extra_solutes": [{"name": "Propylene glycol", "smiles": "CC(O)CO", "pct": 22.1, "role": "penetrating"}, {"name": "2,3-BD", "smiles": "C[C@@H](O)[C@@H](C)O", "pct": 5.8, "role": "penetrating"}], "water_pct": 49.3}),
        ("Pure water 100 wt%", {"penetrating_cpa_smiles": "", "penetrating_cpa_pct": 0.0, "amide_modulator_smiles": "", "amide_modulator_pct": 0.0, "extracellular_sugar_smiles": "", "extracellular_sugar_pct": 0.0, "water_pct": 100.0}),
    ]
    oor_results: list[dict[str, Any]] = []
    for label, probe in oor_probes:
        val, risk, note = estimate_critical_warming_rate(probe)
        oor_results.append(
            {
                "probe": label,
                "cwr_c_min": val,
                "risk": risk,
                "properly_gated_out": (val is None and risk == "unknown"),
            }
        )

    # Leave-one-out cross-validation (LOO-CV) refitting per-solute OLS ln(q_CWR_K_per_s) = a - b * c on n_s - 1 rows
    loo_obs_log: list[float] = []
    loo_pred_log: list[float] = []
    loo_ratios: list[float] = []
    loo_per_solute: dict[str, dict[str, Any]] = {}
    for sol in sorted({r["solute_name"] for r in cwr_rows}):
        sub = [r for r in cwr_rows if r["solute_name"] == sol]
        c_arr = np.array([x["solute_wt_pct"] / 100.0 for x in sub], dtype=float)
        y_ln_ks = np.array([math.log(x["obs_cwr_c_min"] / 60.0) for x in sub], dtype=float)
        sol_ol: list[float] = []
        sol_pl: list[float] = []
        sol_rat: list[float] = []
        for leave_i in range(len(sub)):
            mask = np.arange(len(sub)) != leave_i
            slope_m, intercept_m = np.polyfit(c_arr[mask], y_ln_ks[mask], 1)
            pred_ln_ks = float(slope_m * c_arr[leave_i] + intercept_m)
            pred_c_min = 60.0 * math.exp(pred_ln_ks)
            obs_c_min = float(sub[leave_i]["obs_cwr_c_min"])
            ol_v = math.log10(obs_c_min)
            pl_v = math.log10(pred_c_min)
            rat_v = max(pred_c_min / obs_c_min, obs_c_min / pred_c_min)
            sol_ol.append(ol_v)
            sol_pl.append(pl_v)
            sol_rat.append(rat_v)
            loo_obs_log.append(ol_v)
            loo_pred_log.append(pl_v)
            loo_ratios.append(rat_v)
        ol_a = np.asarray(sol_ol)
        pl_a = np.asarray(sol_pl)
        sr_l = float(np.sum((ol_a - pl_a) ** 2))
        st_l = float(np.sum((ol_a - np.mean(ol_a)) ** 2))
        loo_per_solute[sol] = {
            "n_rows": len(sub),
            "df_in_sample": len(sub) - 2,
            "loo_r2_log10": round(1.0 - sr_l / max(st_l, 1e-12), 4),
            "loo_mae_log10": round(float(np.mean(np.abs(ol_a - pl_a))), 4),
            "loo_median_error_ratio": round(float(statistics.median(sol_rat)), 4),
            "loo_max_error_ratio": round(float(max(sol_rat)), 4),
        }

    loo_obs_arr = np.asarray(loo_obs_log)
    loo_pred_arr = np.asarray(loo_pred_log)
    loo_r2_log10 = 1.0 - float(np.sum((loo_obs_arr - loo_pred_arr) ** 2)) / max(
        float(np.sum((loo_obs_arr - np.mean(loo_obs_arr)) ** 2)), 1e-12
    )

    return {
        "n_measured_rows": len(cwr_rows),
        "n_ols_parameters": 2 * len(per_solute),
        "in_sample_ols_note": f"{2 * len(per_solute)}-parameter in-sample OLS fit across {len(cwr_rows)} Hopkins (2012) Table 1 rows (all 5 solutes incl. PEG 200); LOO-CV metrics quantify out-of-sample accuracy.",
        "mass_weighted_multi_solute_gate_note": "v1.9.4 uses a mass-fraction-weighted calibration window [lo_mix - 2, hi_mix + 2] for general mixtures of fitted solutes plus calibrated clinical multi-solute CWR fits (VS55, VMP, DP6/DP6+Sucrose), while gating unfitted or out-of-range formulations to None.",
        "overall_r2_log10": round(r2_log10, 4),
        "overall_mae_log10": round(float(np.mean(np.abs(obs_log - pred_log))), 4),
        "median_error_ratio": round(float(statistics.median(ratios)), 4),
        "mean_error_ratio": round(float(statistics.mean(ratios)), 4),
        "max_error_ratio": round(float(max(ratios)), 4),
        "loo_cv_r2_log10": round(loo_r2_log10, 4),
        "loo_cv_mae_log10": round(float(np.mean(np.abs(loo_obs_arr - loo_pred_arr))), 4),
        "loo_cv_median_error_ratio": round(float(statistics.median(loo_ratios)), 4),
        "loo_cv_max_error_ratio": round(float(max(loo_ratios)), 4),
        "loo_cv_per_solute": loo_per_solute,
        "tier_concordance_count": sum(1 for r in cwr_rows if r["tier_match"]),
        "tier_concordance_rate": round(sum(1 for r in cwr_rows if r["tier_match"]) / len(cwr_rows), 4),
        "per_solute": per_solute,
        "out_of_range_gating_passed": sum(1 for x in oor_results if x["properly_gated_out"]),
        "out_of_range_gating_total": len(oor_results),
        "rows": cwr_rows,
        "out_of_range_probes": oor_results,
    }


def _evaluate_kleinhans_2p_ode() -> dict[str, Any]:
    """Benchmark VCW implicit Kleinhans (1998) 2P ODE step-size convergence & wall-clock speedup vs SciPy solve_ivp."""
    from vcw.pipeline_al import _solute_descriptors, _solute_ps_and_density, _step_kleinhans_2p_stage

    kw_per_s = (0.65 * 715.75 * 24.465 / 1260.0) / 60.0
    m_iso = 0.290
    a_over_vw0_cm = 5680.56

    def _build_scenario(name: str, items: list[tuple[str, float]], water_pct: float, duration_s: float = 180.0):
        w_vol = water_pct / 1000.0
        sol_vol = w_vol
        m_pen, ks_list, vb_list = [], [], []
        m_nonpen = 0.0
        for smi, pct in items:
            mw = max(_solute_descriptors(smi)[0], 18.0)
            ps, rho = _solute_ps_and_density(smi)
            moles = pct / mw
            sol_vol += (pct / max(rho, 0.6)) / 1000.0
            molality = moles / w_vol
            if ps > 0.0:
                m_pen.append(molality)
                ks_list.append((ps * a_over_vw0_cm) / 60.0)
                vb_list.append(mw / (1000.0 * max(rho, 0.6)))
            else:
                m_nonpen += molality
        fw_full = max(w_vol / max(sol_vol, 1e-6), 0.15)
        m_nonpen_tot = (m_iso / fw_full) + m_nonpen
        return {
            "name": name,
            "w_init": 1.0,
            "ns_init": [0.0] * len(m_pen),
            "m_ext_pen": m_pen,
            "m_ext_nonpen": m_nonpen_tot,
            "fw_full": fw_full,
            "ks_per_s": ks_list,
            "vbar": vb_list,
            "duration_s": duration_s,
        }

    scenarios = [
        _build_scenario("DMSO_40wt_1step", [("CS(C)=O", 40.0)], 60.0, 180.0),
        _build_scenario(
            "Cocktail_DMSO25_Form15_Tre6_1step",
            [
                ("CS(C)=O", 25.0),
                ("NC=O", 15.0),
                ("OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O", 6.0),
            ],
            54.0,
            180.0,
        ),
    ]

    dt_grid = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
    convergence_rows: list[dict[str, Any]] = []
    solver_comparison_rows: list[dict[str, Any]] = []

    for sc in scenarios:
        m_ext = float(sc["m_ext_nonpen"]) + float(sum(sc["m_ext_pen"]))
        ks_arr = np.array(sc["ks_per_s"], dtype=float)
        me_arr = np.array(sc["m_ext_pen"], dtype=float)
        fw_ext = float(sc["fw_full"])
        ce_arr = fw_ext * me_arr
        vb_arr = np.array(sc["vbar"], dtype=float)
        t_end = float(sc["duration_s"])

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            w = max(float(y[0]), 1e-8)
            ns = y[1:]
            dw = kw_per_s * (((m_iso + float(np.sum(ns))) / w) - m_ext)
            v_liq = max(w + float(np.dot(vb_arr, ns)), 1e-8)
            dns = ks_arr * (ce_arr - ns / v_liq)
            return np.concatenate([[dw], dns])

        y0 = np.array([sc["w_init"], *sc["ns_init"]], dtype=float)
        t_eval_dense = np.linspace(0.0, t_end, 18001)
        ref_sol = solve_ivp(rhs, (0.0, t_end), y0, method="Radau", t_eval=t_eval_dense, rtol=1e-11, atol=1e-13)
        ref_v = 0.30 + 0.70 * (ref_sol.y[0] + vb_arr @ ref_sol.y[1:])
        ref_vmin = float(np.min(ref_v))
        ref_w_end = float(ref_sol.y[0, -1])

        # Step-size convergence sweep for VCW implicit scheme
        for dt in dt_grid:
            # Measure time over multiple repeats for clean resolution
            n_rep = 10 if dt >= 0.01 else 3
            t0 = time.perf_counter()
            for _ in range(n_rep):
                w_out, _ns_out, vmin_out, _vmax_out = _step_kleinhans_2p_stage(
                    sc["w_init"],
                    sc["ns_init"],
                    sc["m_ext_pen"],
                    sc["m_ext_nonpen"],
                    sc["ks_per_s"],
                    sc["vbar"],
                    t_end,
                    dt,
                    fw_ext=fw_ext,
                )
            el_ms = 1000.0 * (time.perf_counter() - t0) / n_rep
            convergence_rows.append(
                {
                    "scenario": sc["name"],
                    "dt_s": dt,
                    "n_steps": int(round(t_end / dt)),
                    "vmin_ratio": round(vmin_out, 7),
                    "ref_vmin_ratio": round(ref_vmin, 7),
                    "abs_err_vmin": abs(vmin_out - ref_vmin),
                    "abs_err_w_end": abs(w_out - ref_w_end),
                    "single_stage_ms": round(el_ms, 4),
                    "plate_96x6_est_ms": round(el_ms * 96 * 6, 2),
                }
            )

        # Head-to-head solver comparison: VCW dt=0.02 s vs SciPy Radau/BDF/RK45 at BOTH iso-accuracy
        # (rtol=1e-4, atol=1e-6, no dense t_eval grid) AND strict rtol=1e-6 (no dense t_eval + 9001-pt dense t_eval)
        t0 = time.perf_counter()
        n_rep_vcw = 25
        for _ in range(n_rep_vcw):
            w_vcw, _, vmin_vcw, _ = _step_kleinhans_2p_stage(
                sc["w_init"],
                sc["ns_init"],
                sc["m_ext_pen"],
                sc["m_ext_nonpen"],
                sc["ks_per_s"],
                sc["vbar"],
                t_end,
                0.02,
                fw_ext=fw_ext,
            )
        vcw_ms = 1000.0 * (time.perf_counter() - t0) / n_rep_vcw
        vcw_row_entry = {
            "scenario": sc["name"],
            "solver": "VCW_implicit_split_dt0.02s",
            "benchmark_mode": "vcw_default",
            "vmin_ratio": round(vmin_vcw, 7),
            "abs_err_vmin": abs(vmin_vcw - ref_vmin),
            "abs_err_w_end": abs(w_vcw - ref_w_end),
            "single_stage_ms": round(vcw_ms, 4),
            "plate_96x6_est_ms": round(vcw_ms * 96 * 6, 2),
            "plate_96x8_5_est_ms": round(vcw_ms * 96 * 8.5, 2),
            "speedup_vs_radau_iso_1e4": None,
            "speedup_vs_radau": None,
        }
        solver_comparison_rows.append(vcw_row_entry)

        # 1. Fair iso-accuracy benchmark: rtol=1e-4, atol=1e-6, NO dense t_eval (matching VCW ~1e-4 V_min error)
        radau_iso_ms = None
        for meth in ("Radau", "BDF", "RK45"):
            n_rep_iso = 15
            t0 = time.perf_counter()
            for _ in range(n_rep_iso):
                sol = solve_ivp(rhs, (0.0, t_end), y0, method=meth, rtol=1e-4, atol=1e-6)
            sp_ms = 1000.0 * (time.perf_counter() - t0) / n_rep_iso
            if meth == "Radau":
                radau_iso_ms = sp_ms
            v_sp = 0.30 + 0.70 * (sol.y[0] + vb_arr @ sol.y[1:])
            vmin_sp = float(np.min(v_sp))
            w_sp = float(sol.y[0, -1])
            solver_comparison_rows.append(
                {
                    "scenario": sc["name"],
                    "solver": f"scipy_{meth}_rtol1e-4_nodense",
                    "benchmark_mode": "iso_accuracy_no_teval",
                    "vmin_ratio": round(vmin_sp, 7),
                    "abs_err_vmin": abs(vmin_sp - ref_vmin),
                    "abs_err_w_end": abs(w_sp - ref_w_end),
                    "single_stage_ms": round(sp_ms, 4),
                    "plate_96x6_est_ms": round(sp_ms * 96 * 6, 2),
                    "plate_96x8_5_est_ms": round(sp_ms * 96 * 8.5, 2),
                    "speedup_vs_radau_iso_1e4": round(radau_iso_ms / sp_ms, 2) if radau_iso_ms else 1.0,
                    "speedup_vs_radau": None,
                }
            )

        # 2. Strict rtol=1e-6 without dense t_eval
        for meth in ("Radau", "BDF"):
            n_rep_sp = 10
            t0 = time.perf_counter()
            for _ in range(n_rep_sp):
                sol = solve_ivp(rhs, (0.0, t_end), y0, method=meth, rtol=1e-6, atol=1e-8)
            sp_ms = 1000.0 * (time.perf_counter() - t0) / n_rep_sp
            v_sp = 0.30 + 0.70 * (sol.y[0] + vb_arr @ sol.y[1:])
            vmin_sp = float(np.min(v_sp))
            w_sp = float(sol.y[0, -1])
            solver_comparison_rows.append(
                {
                    "scenario": sc["name"],
                    "solver": f"scipy_{meth}_rtol1e-6_nodense",
                    "benchmark_mode": "strict_1e6_no_teval",
                    "vmin_ratio": round(vmin_sp, 7),
                    "abs_err_vmin": abs(vmin_sp - ref_vmin),
                    "abs_err_w_end": abs(w_sp - ref_w_end),
                    "single_stage_ms": round(sp_ms, 4),
                    "plate_96x6_est_ms": round(sp_ms * 96 * 6, 2),
                    "plate_96x8_5_est_ms": round(sp_ms * 96 * 8.5, 2),
                    "speedup_vs_radau_iso_1e4": round(radau_iso_ms / sp_ms, 2) if radau_iso_ms else None,
                    "speedup_vs_radau": None,
                }
            )

        # 3. Strict rtol=1e-6 WITH dense 9,001-point t_eval (kept for full transparency alongside iso-accuracy)
        t_grid_std = np.linspace(0.0, t_end, 9001)
        radau_ms = None
        for meth in ("Radau", "BDF", "RK45"):
            n_rep_sp = 5
            t0 = time.perf_counter()
            for _ in range(n_rep_sp):
                sol = solve_ivp(rhs, (0.0, t_end), y0, method=meth, t_eval=t_grid_std, rtol=1e-6, atol=1e-8)
            sp_ms = 1000.0 * (time.perf_counter() - t0) / n_rep_sp
            if meth == "Radau":
                radau_ms = sp_ms
            v_sp = 0.30 + 0.70 * (sol.y[0] + vb_arr @ sol.y[1:])
            vmin_sp = float(np.min(v_sp))
            w_sp = float(sol.y[0, -1])
            solver_comparison_rows.append(
                {
                    "scenario": sc["name"],
                    "solver": f"scipy_{meth}_rtol1e-6",
                    "benchmark_mode": "strict_1e6_dense9001",
                    "vmin_ratio": round(vmin_sp, 7),
                    "abs_err_vmin": abs(vmin_sp - ref_vmin),
                    "abs_err_w_end": abs(w_sp - ref_w_end),
                    "single_stage_ms": round(sp_ms, 4),
                    "plate_96x6_est_ms": round(sp_ms * 96 * 6, 2),
                    "plate_96x8_5_est_ms": round(sp_ms * 96 * 8.5, 2),
                    "speedup_vs_radau_iso_1e4": round(radau_iso_ms / sp_ms, 2) if radau_iso_ms else None,
                    "speedup_vs_radau": round(radau_ms / sp_ms, 2) if radau_ms else 1.0,
                }
            )
        if radau_iso_ms:
            vcw_row_entry["speedup_vs_radau_iso_1e4"] = round(radau_iso_ms / max(vcw_ms, 1e-9), 2)
        if radau_ms:
            vcw_row_entry["speedup_vs_radau"] = round(radau_ms / max(vcw_ms, 1e-9), 2)
            for row in solver_comparison_rows:
                if row["scenario"] == sc["name"] and row["speedup_vs_radau"] is None:
                    row["speedup_vs_radau"] = round(radau_ms / max(row["single_stage_ms"], 1e-9), 2)

    # Compute OLS log-log asymptotic convergence order over dt in [0.001, 0.02] s for both V_min and w_end
    def _loglog_slope(scenario_name: str, field: str, max_dt: float = 0.02) -> float:
        pts = [
            (r["dt_s"], r[field])
            for r in convergence_rows
            if r["scenario"] == scenario_name and r["dt_s"] <= max_dt + 1e-12 and r[field] > 0.0
        ]
        lx = np.log(np.array([p[0] for p in pts], dtype=float))
        ly = np.log(np.array([p[1] for p in pts], dtype=float))
        slope, _ = np.polyfit(lx, ly, 1)
        return round(float(slope), 3)

    order_vmin_dmso = _loglog_slope("DMSO_40wt_1step", "abs_err_vmin", 0.02)
    order_vmin_ck = _loglog_slope("Cocktail_DMSO25_Form15_Tre6_1step", "abs_err_vmin", 0.02)
    order_wend_dmso = _loglog_slope("DMSO_40wt_1step", "abs_err_w_end", 0.02)
    order_wend_ck = _loglog_slope("Cocktail_DMSO25_Form15_Tre6_1step", "abs_err_w_end", 0.02)

    return {
        "asymptotic_dt_window_s": [0.001, 0.02],
        "asymptotic_order_vmin_dmso": order_vmin_dmso,
        "asymptotic_order_vmin_cocktail": order_vmin_ck,
        "asymptotic_order_w_end_dmso": order_wend_dmso,
        "asymptotic_order_w_end_cocktail": order_wend_ck,
        "actual_stages_per_well_in_simulate_cell_osmotic_excursion": "8 to 9 (1-step + 2-step + 3-step loading + 2 to 3 washout intervals)",
        "dmso_vmin_crossover_note": "DMSO V_min signed error crosses zero near dt=0.1 s (discrete sampling of minimum vs truncation error), whereas terminal water volume w_end converges monotonically at order ~1.00 across the entire grid.",
        "step_size_convergence": convergence_rows,
        "solver_head_to_head": solver_comparison_rows,
    }


def run_experiment_4() -> dict[str, Any]:
    ensure_vcw_on_path()
    ensure_output_dirs()

    from vcw.pipeline_al import (
        _composition_group_key,
        load_literature_vitrification_records,
        parse_formulation_csv,
        run_active_learning_plate,
    )
    from vcw.schemas import DataOrigin

    lit_rows = load_literature_vitrification_records()
    hopkins_csv = (VCW_DATA_DIR / "hopkins2012_cwr_benchmark.csv").read_text(encoding="utf-8")
    hopkins_rows, _ = parse_formulation_csv(hopkins_csv, origin=DataOrigin.uploaded_assay)
    sample_csv = (VCW_DATA_DIR / "sample_96well_upload.csv").read_text(encoding="utf-8")
    sample_rows, _ = parse_formulation_csv(sample_csv, origin=DataOrigin.uploaded_assay)

    # Record exact overlap between the two single-solute Hopkins (2012) datasets
    lit_groups = {_composition_group_key(r) for r in lit_rows}
    hop_groups = {_composition_group_key(r) for r in hopkins_rows}
    lit_exact = {(_composition_group_key(r), r.get("cooling_rate_c_min"), r["state"]) for r in lit_rows}
    hop_exact = {(_composition_group_key(r), r.get("cooling_rate_c_min"), r["state"]) for r in hopkins_rows}
    dataset_overlap_audit = {
        "n_boot_resamples": 2000,
        "literature_vitrification_n_rows": len(lit_rows),
        "literature_vitrification_n_groups": len(lit_groups),
        "hopkins2012_n_rows": len(hopkins_rows),
        "hopkins2012_n_groups": len(hop_groups),
        "shared_exact_rows": len(lit_exact & hop_exact),
        "shared_compositions": len(lit_groups & hop_groups),
        "sample_96well_upload_classification": "illustrative synthetic 3-class schema & pipeline stress test (not measured experimental data)",
    }

    # Plate-level applicability-domain & CWR coverage audit on default literature and Hopkins seeds
    plate_lit = run_active_learning_plate()
    plate_hop = run_active_learning_plate(uploaded_plate_csv=hopkins_csv)
    plate_domain_audit = {
        "literature_seed_out_of_domain_wells": int(plate_lit["n_wells_extrapolated"]),
        "literature_seed_primary_in_domain": sum(
            1 for w in plate_lit["wells"] if w["well_role"] == "primary_candidate" and w["in_training_domain"]
        ),
        "literature_seed_primary_with_cwr": sum(
            1 for w in plate_lit["wells"] if w["well_role"] == "primary_candidate" and w["est_cwr_c_min"] is not None
        ),
        "literature_seed_total_with_cwr": sum(1 for w in plate_lit["wells"] if w["est_cwr_c_min"] is not None),
        "hopkins_seed_out_of_domain_wells": int(plate_hop["n_wells_extrapolated"]),
        "hopkins_seed_primary_with_cwr": sum(
            1 for w in plate_hop["wells"] if w["well_role"] == "primary_candidate" and w["est_cwr_c_min"] is not None
        ),
    }

    # 1. Nested-CV surrogate head-to-head across all 3 datasets
    surrogate_lit = _evaluate_dataset_surrogates("literature_vitrification_wt_pct", lit_rows, is_illustrative=False)
    surrogate_hop = _evaluate_dataset_surrogates("hopkins2012_cwr_benchmark", hopkins_rows, is_illustrative=False)
    surrogate_smp = _evaluate_dataset_surrogates("sample_96well_illustrative", sample_rows, is_illustrative=True)

    all_model_rows = surrogate_lit["models"] + surrogate_hop["models"] + surrogate_smp["models"]

    # 2. Retrospective active-learning simulation on Hopkins 2012 measured rows
    al_sim = _run_retrospective_active_learning(hopkins_rows)

    # 3. Hopkins 2012 Table 1 CWR accuracy and out-of-range gating
    cwr_audit = _evaluate_hopkins_cwr(hopkins_rows)

    # 4. Kleinhans 2P ODE step-size convergence & speedup vs SciPy solve_ivp
    ode_audit = _evaluate_kleinhans_2p_ode()

    payload = {
        "experiment": "exp4_stage4_surrogate_biophysics",
        "dataset_overlap_audit": dataset_overlap_audit,
        "plate_domain_audit": plate_domain_audit,
        "surrogate_benchmarks": {
            "literature_vitrification_wt_pct": surrogate_lit,
            "hopkins2012_cwr_benchmark": surrogate_hop,
            "sample_96well_illustrative": surrogate_smp,
        },
        "active_learning_simulation": al_sim,
        "hopkins_cwr_audit": cwr_audit,
        "kleinhans_2p_ode_audit": ode_audit,
    }

    write_json(RESULTS_DIR / "exp4_stage4_surrogate_biophysics.json", payload)
    write_csv(RESULTS_DIR / "exp4_surrogate_head_to_head.csv", list(all_model_rows[0].keys()), all_model_rows)
    write_csv(RESULTS_DIR / "exp4_active_learning_trajectories.csv", list(al_sim["trajectories"][0].keys()), al_sim["trajectories"])
    write_csv(RESULTS_DIR / "exp4_hopkins_cwr_accuracy.csv", list(cwr_audit["rows"][0].keys()), cwr_audit["rows"])
    write_csv(RESULTS_DIR / "exp4_ode_convergence.csv", list(ode_audit["step_size_convergence"][0].keys()), ode_audit["step_size_convergence"])
    write_csv(RESULTS_DIR / "exp4_ode_solver_comparison.csv", list(ode_audit["solver_head_to_head"][0].keys()), ode_audit["solver_head_to_head"])
    return payload


if __name__ == "__main__":
    res = run_experiment_4()
    hop_vcw = next(m for m in res["surrogate_benchmarks"]["hopkins2012_cwr_benchmark"]["models"] if m["model_key"] == "vcw_monotone_lgbm_default")
    hop_krr = next(m for m in res["surrogate_benchmarks"]["hopkins2012_cwr_benchmark"]["models"] if m["model_key"] == "closed_form_rbf_krr_tuned")
    print(
        f"Exp 4 complete: Hopkins VCW AUC={hop_vcw['oof_roc_auc']} (Brier={hop_vcw['oof_brier']}), "
        f"KRR AUC={hop_krr['oof_roc_auc']} (Brier={hop_krr['oof_brier']}), "
        f"CWR log10 R^2={res['hopkins_cwr_audit']['overall_r2_log10']}, "
        f"ODE order (DMSO/Mix)={res['kleinhans_2p_ode_audit']['asymptotic_order_vmin_dmso']}/{res['kleinhans_2p_ode_audit']['asymptotic_order_vmin_cocktail']}"
    )
