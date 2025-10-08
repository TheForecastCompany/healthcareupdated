def build_best_models(
    trained_models: dict[str, dict],
    oof_predictions: dict[str, dict[str, tuple]]
) -> dict[str, dict]:
    """
    Build a standardized best_models dict compatible with forecast_next_n_weeks,
    now including base_preds for Meta-Ensemble models.

    Parameters
    ----------
    trained_models : dict
        Dictionary of trained models per target, e.g.,
        {'arrivals': {'Meta-Ensemble': model_obj, 'XGB': model_obj2}, ...}

    oof_predictions : dict
        Dictionary of OOF predictions per model per target, e.g.,
        {'arrivals': {'Meta-Ensemble': (y_true, y_pred, base_preds), 'XGB': (y_true, y_pred)}, ...}

    Returns
    -------
    best_models : dict
        Dictionary: {target: {
            'name': str,
            'model': object,
            'features': list[str],
            'base_preds': dict[str, np.ndarray] or None
        }}
    """
    import logging
    import numpy as np
    import pandas as pd
    # Lightweight import to infer feature names from diverse model types
    try:
        from ..models.wrappers import infer_model_features
    except Exception:
        infer_model_features = None

    best_models: dict[str, dict] = {}

    for target, models_dict in trained_models.items():
        logging.debug(f"\n=== Processing target: {target} ===")
        if target not in oof_predictions:
            logging.warning(f"No OOF predictions for target {target}. Skipping.")
            continue

        best_model_info = None
        best_metric = -np.inf

        # Prioritize Meta-Ensemble first
        model_names = list(models_dict.keys())
        if "Meta-Ensemble" in model_names:
            model_names.remove("Meta-Ensemble")
            model_names = ["Meta-Ensemble"] + model_names

        for model_name in model_names:
            logging.debug(f"Evaluating model: {model_name}")
            model_obj = models_dict[model_name]

            # Skip models that don't have a trained object
            if model_obj is None:
                logging.warning(f"Skipping {target} / {model_name}: model_obj is None")
                continue

            try:
                oof_entry = oof_predictions[target][model_name]

                # Handle tuples of different lengths
                if isinstance(oof_entry, tuple):
                    if len(oof_entry) == 2:
                        y_true, y_pred = oof_entry
                        base_preds = None
                    elif len(oof_entry) >= 3:
                        y_true, y_pred, base_preds = oof_entry[0], oof_entry[1], oof_entry[2]
                    else:
                        raise ValueError(f"Unexpected tuple length: {len(oof_entry)}")
                else:
                    raise ValueError(f"Unexpected OOF entry type: {type(oof_entry)}")

                logging.debug(
                    f"  y_true length={len(y_true)}, y_pred length={len(y_pred)} | "
                    f"NaNs: y_true={y_true.isna().sum()}, y_pred={y_pred.isna().sum()}"
                )

                # Only consider finite values
                mask = np.isfinite(y_true) & np.isfinite(y_pred)
                if mask.sum() == 0:
                    raise ValueError("No valid values to compute metric")

                corr = np.corrcoef(y_true[mask], y_pred[mask])[0, 1]
                metric_val = corr if np.isfinite(corr) else -np.inf
                logging.debug(f"  Computed correlation: {metric_val:.4f}")

            except Exception as e:
                logging.warning(f"Could not compute metric for {target} / {model_name}: {e}")
                metric_val = -np.inf
                base_preds = None

            if metric_val > best_metric:
                best_metric = metric_val
                features = getattr(model_obj, "feature_names_in_", None)
                features = list(features) if features is not None else []
                best_model_info = {
                    'name': model_name,
                    'model': model_obj,
                    'features': features,
                    'base_preds': base_preds
                }
                logging.debug(f"  New best model: {model_name} (corr={best_metric:.4f})")

        # Prefer meta-ensemble if available and valid - return FULL META STRUCTURE
        if 'Meta-Ensemble' in models_dict and models_dict.get('Meta-Ensemble') is not None:
            logging.info(f"Selecting Meta-Ensemble for {target} by preference when available")
            meta_obj = models_dict['Meta-Ensemble']

            # Assemble base models (exclude meta itself, skip None)
            base_models = {mn: mo for mn, mo in models_dict.items() if mn != 'Meta-Ensemble' and mo is not None}

            # Build base_features map best-effort
            base_features = {}
            for mn, mo in base_models.items():
                feats = []
                # ARIMA/SARIMAX
                if hasattr(mo, 'exog_names') and getattr(mo, 'exog_names'):
                    try:
                        feats = list(getattr(mo, 'exog_names'))
                    except Exception:
                        feats = []
                # sklearn/xgb/lgb models
                elif hasattr(mo, 'feature_names_in_') and getattr(mo, 'feature_names_in_') is not None:
                    try:
                        feats = list(getattr(mo, 'feature_names_in_'))
                    except Exception:
                        feats = []
                # last resort: use infer_model_features if available
                elif infer_model_features is not None:
                    try:
                        feats = list(infer_model_features(mo, []))
                    except Exception:
                        feats = []
                base_features[mn] = feats

            best_models[target] = {
                'name': 'Meta-Ensemble',
                'meta_model': meta_obj,
                'base_models': base_models,
                'base_features': base_features,
                # keep for compatibility
                'features': [],
                'model': None,
                'base_preds': oof_predictions[target]['Meta-Ensemble'][2] if ('Meta-Ensemble' in oof_predictions.get(target, {})) else None
            }
        elif best_model_info is not None:
            best_models[target] = best_model_info
            logging.info(f"Selected best model for {target}: {best_model_info['name']} (corr={best_metric:.4f})")
        else:
            logging.error(f"All models failed for {target}, using fallback.")
            best_models[target] = {
                'name': "Fallback",
                'model': None,
                'features': [],
                'base_preds': None
            }

        logging.debug(f"Best model info for {target}: {best_models[target]}")

    logging.debug(f"\n=== Completed building best_models ===\n{best_models}")
    return best_models




