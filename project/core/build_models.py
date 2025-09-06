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

        if best_model_info is not None:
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




