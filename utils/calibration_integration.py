"""
Integration module: Calibration-aware AD analysis for Step22

This module provides functions to automatically detect and integrate Step20's
calibrated predictions into Step22's applicability domain analysis.

Usage in step22_applicability_domain.py:
    from utils.calibration_integration import (
        try_load_calibrated_predictions,
        flexible_column_resolution,
        compute_calibration_comparison_curve,
    )
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_repo = _Path(__file__).resolve().parents[0]
_sys.path.insert(0, str(_repo))
_sys.path.insert(0, str(_repo / "scripts" / "revision"))

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd


# PART A: Calibration Detection & Loading

def try_load_calibrated_predictions(
    run_dir: Path,
    split_seed: int,
    model_key: str,
    calibration_method: Optional[str] = None,
) -> Optional[Tuple[Any, Dict[str, Any]]]:
    """
     Attempt to load a calibrated model from Step20 calibration results.
    
     Search for calibrated models in the following locations:
        {run_dir}/split_seed_{split_seed}/calibration/{model_key}/method_{method}/
        
     Search order:
        1. If calibration_method is specified, try that method first.
        2. Otherwise try sigmoid, followed by isotonic.
        
    Args:
        run_dir: Run directory (e.g., results/qsar/qsar_ml_20260412_162829).
        split_seed: Data split seed.
        model_key: Model name (e.g., SVC, RFC, MLP).
        calibration_method: Preferred calibration method (sigmoid or isotonic).
        
    Returns:
         On success: (calibrated_model, metadata_dict).
             metadata_dict contains:
                - calibration_source: str (step20/sigmoid or step20/isotonic).
                - calibration_method_used: str
                - brier_raw: float
                - brier_calibrated: float
                - brier_improvement: float
                
         On failure: None (no method exists or can be loaded).
    """
    split_dir = run_dir / f"split_seed_{split_seed}"
    cal_dir = split_dir / "calibration" / model_key
    
    if not cal_dir.exists():
        logging.debug(f"No calibration directory found: {cal_dir}")
        return None
    
    #  build the list of methods to try 
    methods_to_try: List[str] = []
    if calibration_method:
        if calibration_method not in ["sigmoid", "isotonic"]:
            raise ValueError(f"Unknown calibration_method: {calibration_method}")
        methods_to_try.append(calibration_method)
    
    methods_to_try.extend(["sigmoid", "isotonic"])
    
    #  try each method 
    for method in methods_to_try:
        method_dir = cal_dir / f"method_{method}"
        
        if not method_dir.exists():
            logging.debug(f"Method directory not found: {method_dir}")
            continue
        
        model_path = method_dir / "calibrated_model.joblib"
        metrics_path = method_dir / "calibration_metrics.json"
        
        if not model_path.exists():
            logging.debug(f"Model file not found: {model_path}")
            continue
        
        try:
            #  load the calibrated model 
            calibrated_model = joblib.load(model_path)
            
            #  load metadata （Brier scores  etc. ）
            metadata: Dict[str, Any] = {
                "calibration_source": f"step20/{method}",
                "calibration_method_used": method,
            }
            
            if metrics_path.exists():
                try:
                    metrics = json.loads(metrics_path.read_text())
                    metadata.update(metrics)
                except Exception as e:
                    logging.warning(f"Failed to load metrics from {metrics_path}: {e}")
            
            logging.info(
                f"✓ Loaded calibrated model from step20/{method} "
                f"(split_seed={split_seed}, model={model_key})"
            )
            
            return (calibrated_model, metadata)
        
        except Exception as e:
            logging.warning(
                f"Failed to load calibrated model from {method_dir}: {e}. "
                f"Trying next method..."
            )
            continue
    
    logging.debug(
        f"✗ No calibrated model found for split_seed={split_seed}, model={model_key}"
    )
    return None


def apply_calibrated_model_to_external(
    calibrated_model: Any,
    X_external: np.ndarray,
    external_ids: np.ndarray,
    external_smiles: np.ndarray,
    original_predictions_csv: Path,
    model_key: str,
    id_column: str = "id",
    smiles_column: str = "smiles",
    model_column: str = "model",
) -> Tuple[np.ndarray, pd.DataFrame]:
    """
     Generate calibrated probabilities for the external test set.
    
    Step 1: Generate probabilities using calibrated_model.predict_proba().
    Step 2: Validate ID and SMILES against the original prediction CSV.
    Step 3: Return calibrated probabilities and the aligned prediction table.
    
    Args:
        calibrated_model: Model returned by try_load_calibrated_predictions().
        X_external: External test-set feature matrix (shape: N x D).
        external_ids: External sample IDs (shape: N,).
        external_smiles: External sample SMILES (shape: N,).
        original_predictions_csv: Path to the original prediction CSV.
        model_key: Model to select from the CSV model column.
        id_column: ID column name.
        smiles_column: SMILES column name.
        model_column: Model column name.
        
    Returns:
        (calibrated_probs, merged_df)
            - calibrated_probs: Calibrated probability array (shape: N,).
            - merged_df: Aligned DataFrame containing raw and calibrated probabilities.
            
    Raises:
        ValueError: If ID/SMILES alignment fails.
    """
    # generate calibrated probabilities 
    try:
        calibrated_probs = calibrated_model.predict_proba(X_external)[:, 1]
        calibrated_probs = calibrated_probs.astype(np.float64)
    except Exception as e:
        raise ValueError(
            f"Failed to generate predictions from calibrated model: {e}. "
            f"Check that X_external has correct shape and features."
        ) from e
    
    # read original predictions 
    if not original_predictions_csv.exists():
        raise FileNotFoundError(f"Predictions CSV not found: {original_predictions_csv}")
    
    preds_df = pd.read_csv(original_predictions_csv)
    
    #  filter rows for the specified model 
    model_mask = preds_df[model_column].astype(str).str.upper() == str(model_key).upper()
    preds_df = preds_df[model_mask].copy()
    
    if preds_df.empty:
        raise ValueError(
            f"No predictions found for model '{model_key}' in {original_predictions_csv}"
        )
    
    # create a temporary table of calibrated probabilities 
    temp_df = pd.DataFrame({
        id_column: external_ids.astype(str),
        smiles_column: external_smiles.astype(str),
        "y_prob_calibrated": calibrated_probs,
    })
    
    # by  ID + SMILES  merge on both keys 
    try:
        merged = temp_df.merge(
            preds_df[[id_column, smiles_column, "y_prob"]],
            on=[id_column, smiles_column],
            how="left",
            validate="one_to_one"
        )
    except pd.errors.MergeError as e:
        # Fallback: try ID-only merge if smiles diverge
        logging.warning(f"ID+SMILES merge failed: {e}. Trying ID-only merge...")
        merged = temp_df[[id_column]].merge(
            preds_df[[id_column, "y_prob"]],
            on=[id_column],
            how="left"
        )
        if smiles_column in preds_df.columns:
            merged = merged.merge(
                temp_df[[id_column, smiles_column, "y_prob_calibrated"]],
                on=[id_column],
                how="left"
            )
    
    #  validate alignment completeness 
    if merged.isna().any().any():
        missing_count = merged.isna().sum().sum()
        raise ValueError(
            f"Failed to align calibrated predictions with original predictions. "
            f"{missing_count} NaN values after merge (out of {len(merged)} rows). "
            f"Check whether external IDs/SMILES match predictions file ordering."
        )
    
    logging.info(
        f"✓ Successfully generated {len(calibrated_probs)} calibrated predictions "
        f"and aligned with original predictions"
    )
    
    return calibrated_probs, merged


# PART B: Flexible Column Resolution

def flexible_column_resolution(
    df: pd.DataFrame,
    priority_names: List[str],
    required: bool = True,
    allow_freeform: bool = False,
    friendly_name: str = "column",
) -> Tuple[str, np.ndarray]:
    """
     Locate and return column data by checking candidate names in priority order.
    
     Issues addressed:
        - If Step20 renames a column (e.g., y_prob to y_prob_calibrated),
           ensure that Step22 can find the new name automatically.
        - Prefer calibrated columns, then fall back to raw columns.
        
    Args:
        df: Input DataFrame.
        priority_names: Candidate column names sorted by priority.
             For example: ["y_prob_calibrated", "y_prob_cal", "y_prob"].
        required: If True, raise an exception when missing; otherwise return (None, None).
        allow_freeform: Allow the user to enter a column name if no match is found.
        friendly_name: Readable name used in error messages and logs.
        
    Returns:
        (actual_column_name, column_data_array)
        - Column data is converted to np.ndarray with dtype=float64.
        
    Raises:
        ValueError: If required=True and no column is found.  
    """
    for col in priority_names:
        if col in df.columns:
            try:
                col_data = df[col].astype(np.float64).to_numpy()
                logging.info(
                    f"✓ Using column '{col}' for {friendly_name} "
                    f"(matched priority #{priority_names.index(col) + 1})"
                )
                return col, col_data
            except Exception as e:
                logging.warning(
                    f"Found column '{col}' for {friendly_name}, "
                    f"but conversion failed: {e}. Trying next..."
                )
                continue
    
    #  all priority candidates failed 
    if required:
        msg = (
            f"Could not find {friendly_name} column in DataFrame.\n"
            f"Searched for (in priority order): {priority_names}\n"
            f"Available columns: {list(df.columns)}"
        )
        raise ValueError(msg)
    else:
        logging.warning(f"Could not find {friendly_name} column, returning None")
        return None, None


# PART C: Calibration Diagnostics & Curve Computation

def compute_calibration_comparison_curve(
    ad_score: np.ndarray,
    error_raw: np.ndarray,
    error_calibrated: Optional[np.ndarray] = None,
    n_bins: int = 10,
) -> pd.DataFrame:
    """
     Compare how AD_Score predicts raw and calibrated prediction errors.
    
    This function addresses Task 4 enhancement: quantifying how AD improves
    when using calibrated vs uncalibrated probabilities.
    
    Args:
        ad_score: Applicability-domain scores (shape: N,).
        error_raw: Error metric for raw predictions, e.g., log-loss (shape: N,).
        error_calibrated: Optional error metric for calibrated predictions (shape: N,).
        n_bins: Number of bins dividing AD_Score in [0, 1].
        
    Returns:
        DataFrame with columns:
            - ad_min, ad_max, ad_mean: AD score range and mean within each bin.
            - error_raw_mean, error_raw_std: Raw error statistics.
            - error_calibrated_mean, error_calibrated_std: Calibrated error statistics, if provided.
            - error_improvement: Error improvement (raw - calibrated).
            - count: Number of samples in the bin.
    """
    ad_score = np.asarray(ad_score, dtype=np.float64)
    error_raw = np.asarray(error_raw, dtype=np.float64)
    
    if error_calibrated is not None:
        error_calibrated = np.asarray(error_calibrated, dtype=np.float64)
    
    results: List[Dict[str, Any]] = []
    
    for i in range(n_bins):
        ad_min = i / n_bins
        ad_max = (i + 1) / n_bins
        
        mask = (ad_score >= ad_min) & (ad_score < ad_max)
        
        if not np.any(mask):
            continue  # Skip empty bins
        
        row: Dict[str, Any] = {
            "ad_min": float(ad_min),
            "ad_max": float(ad_max),
            "ad_mean": float(np.mean(ad_score[mask])),
            "error_raw_mean": float(np.mean(error_raw[mask])),
            "error_raw_std": float(np.std(error_raw[mask])),
            "count": int(np.sum(mask)),
        }
        
        #  if calibrated error information is provided 
        if error_calibrated is not None:
            row["error_calibrated_mean"] = float(np.mean(error_calibrated[mask]))
            row["error_calibrated_std"] = float(np.std(error_calibrated[mask]))
            row["error_improvement"] = float(
                row["error_raw_mean"] - row["error_calibrated_mean"]
            )
        
        results.append(row)
    
    return pd.DataFrame(results)


def compute_calibration_diagnostics(
    y_prob_raw: np.ndarray,
    y_prob_calibrated: np.ndarray,
    y_true: np.ndarray,
    eps: float = 1e-9,
) -> Dict[str, Any]:
    """
     Calculate diagnostic statistics before and after calibration. 。
    
    Args:
        y_prob_raw: Raw model probabilities (shape: N,).
        y_prob_calibrated: Calibrated probabilities (shape: N,).
        y_true: True labels (shape: N,).
        eps: Numerical stability parameter.
        
    Returns:
         Diagnostic dictionary:
            - log_loss_raw: Raw log loss.
            - log_loss_calibrated: Calibrated log loss.
            - brier_raw: Raw Brier score.
            - brier_calibrated: Calibrated Brier score.
            - ece_raw: Expected calibration error (raw).
            - ece_calibrated: Expected calibration error (calibrated).
    """
    from sklearn.metrics import log_loss, brier_score_loss
    
    diagnostics = {
        "log_loss_raw": float(log_loss(y_true, y_prob_raw)),
        "log_loss_calibrated": float(log_loss(y_true, y_prob_calibrated)),
        "brier_raw": float(brier_score_loss(y_true, y_prob_raw)),
        "brier_calibrated": float(brier_score_loss(y_true, y_prob_calibrated)),
    }
    
    # Expected Calibration Error
    from sklearn.calibration import calibration_curve
    
    frac_raw, mean_raw = calibration_curve(y_true, y_prob_raw, n_bins=10)
    frac_cal, mean_cal = calibration_curve(y_true, y_prob_calibrated, n_bins=10)
    
    ece_raw = float(np.mean(np.abs(mean_raw - frac_raw)))
    ece_cal = float(np.mean(np.abs(mean_cal - frac_cal)))
    
    diagnostics["ece_raw"] = ece_raw
    diagnostics["ece_calibrated"] = ece_cal
    
    return diagnostics


# PART D: Shrinkage Strategy Selection

def apply_ad_shrinkage(
    y_prob: np.ndarray,
    ad_score: np.ndarray,
    method: str = "probability_space",
) -> np.ndarray:
    """
     Apply AD shrinkage in the selected probability space.
    
     Address the issue raised in Task 3:
         trade-offs between applying shrinkage in probability and logit space.
        
    Args:
        y_prob: Model output probabilities (shape: N,).
        ad_score: Applicability-domain scores in [0, 1] (shape: N,).
        method: Shrinkage method.
            - "probability_space": Direct product p * AD_Score.
               Preserves calibration properties but may over-shrink.
            - "logit_space": Apply shrinkage in logit space.
               Be aware that this may disrupt calibration properties.
            - "conservative": Minimize calibration disruption.
               Hybrid method: apply only when AD_Score < 0.5.
            - "none": Do not apply shrinkage.
              
    Returns:
         Scores after shrinkage (shape: N,).
        
    Notes:
        - If Step20 calibration has been applied, probability_space is recommended.
        - For raw probabilities, consider logit_space for better calibration.
    """
    y_prob = np.asarray(y_prob, dtype=np.float64)
    ad_score = np.asarray(ad_score, dtype=np.float64)
    
    y_prob = np.clip(y_prob, 0.0, 1.0)
    ad_score = np.clip(ad_score, 0.0, 1.0)
    
    if method == "probability_space":
        #  direct product ， preserve calibration properties 
        return y_prob * ad_score
    
    elif method == "logit_space":
        # Logit  space （ may disrupt calibration ）
        eps = 1e-9
        logit = np.log(np.clip(y_prob, eps, 1.0 - eps) / 
                       np.clip(1.0 - y_prob, eps, 1.0 - eps))
        logit_scaled = logit * ad_score
        logit_scaled = np.clip(logit_scaled, -500, 500)  # Numerical stability
        result = 1.0 / (1.0 + np.exp(-logit_scaled))
        return result
    
    elif method == "conservative":
        #  hybrid ： only when  AD_Score < 0.5  apply strong shrinkage only in this case 
        result = np.where(
            ad_score < 0.5,
            y_prob * ad_score,      # Strong shrinkage in low-confidence domain
            y_prob * (0.5 + 0.5 * ad_score)  # Gentle shrinkage in high-confidence
        )
        return result
    
    elif method == "none":
        #  use directly  AD_Score  as the final score 
        return ad_score
    
    else:
        raise ValueError(
            f"Unknown shrinkage method: {method}. "
            f"Choose from: ['probability_space', 'logit_space', 'conservative', 'none']"
        )


# Main Integration: wrap everything for step22

def integrate_calibration_to_ad_config(
    config_dict: Dict[str, Any],
    run_dir: Path,
    split_seed: int,
) -> Dict[str, Any]:
    """
     Automatically populate Step22 configuration from Step20 outputs.
    
     Use cases:
        1. Automatically detect whether a calibrated version exists.
        2. Recommend a suitable logit_shrinkage_method.
        3. Advise whether calibrated probabilities should be used.
        
    Args:
        config_dict: Step22 configuration dictionary from USER_CONFIG.
        run_dir: Run directory.
        split_seed: Split seed.
        
    Returns:
         Enhanced configuration dictionary with the following new fields:
            - calibration_available: bool
            - calibration_metadata: dict or None.
            - recommended_shrinkage_method: str
    """
    result = config_dict.copy()
    
    model_key = result.get("model_key", "SVC")
    
    #  detect calibration 
    calib_result = try_load_calibrated_predictions(
        run_dir=run_dir,
        split_seed=split_seed,
        model_key=model_key,
        calibration_method=result.get("calibration_method")
    )
    
    if calib_result is not None:
        _, metadata = calib_result
        result["calibration_available"] = True
        result["calibration_metadata"] = metadata
        result["recommended_shrinkage_method"] = "probability_space"  #  safe option 
        
        logging.info(
            f"✓ Calibration detected from step20 for {model_key}. "
            f"Recommended shrinkage method: probability_space (to preserve calibration)"
        )
    else:
        result["calibration_available"] = False
        result["calibration_metadata"] = None
        result["recommended_shrinkage_method"] = "conservative"  #  neutral option 
        
        logging.info(
            f"No calibration found for {model_key}. "
            f"Using uncalibrated probabilities (default behavior)."
        )
    
    return result


if __name__ == "__main__":
    #  simple test 
    logging.basicConfig(level=logging.INFO)
    
    #  example test code 
    print("[OK] Integration module loaded successfully")
