"""
Advanced ensemble techniques for improved forecasting accuracy.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
import logging
from sklearn.ensemble import VotingRegressor, StackingRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

logging.basicConfig(level=logging.INFO)

class AdvancedEnsemble:
    """
    Advanced ensemble techniques for better forecasting accuracy.
    """
    
    def __init__(self, target: str, model_dir: str = "models/"):
        self.target = target
        self.model_dir = model_dir
        self.ensemble_weights = {}
        self.model_performance = {}
        
    def calculate_dynamic_weights(self, base_predictions: Dict[str, np.ndarray], 
                                 y_true: np.ndarray, lookback_days: int = 30) -> Dict[str, float]:
        """
        Calculate dynamic weights based on recent model performance.
        """
        weights = {}
        
        # Calculate performance metrics for each model
        for model_name, predictions in base_predictions.items():
            if len(predictions) != len(y_true):
                continue
                
            # Calculate MAE for recent performance
            recent_mae = mean_absolute_error(y_true[-lookback_days:], predictions[-lookback_days:])
            
            # Calculate stability (inverse of prediction variance)
            prediction_std = np.std(predictions[-lookback_days:])
            stability = 1.0 / (1.0 + prediction_std) if prediction_std > 0 else 1.0
            
            # Calculate trend accuracy (how well model captures trends)
            true_trend = np.diff(y_true[-lookback_days:])
            pred_trend = np.diff(predictions[-lookback_days:])
            trend_correlation = np.corrcoef(true_trend, pred_trend)[0, 1] if len(true_trend) > 1 else 0
            trend_accuracy = max(0, trend_correlation)  # Only positive correlations
            
            # Combined score (lower MAE, higher stability, higher trend accuracy = better)
            combined_score = (1.0 / (1.0 + recent_mae)) * stability * (1.0 + trend_accuracy)
            
            weights[model_name] = combined_score
            
        # Normalize weights to sum to 1
        total_weight = sum(weights.values())
        if total_weight > 0:
            weights = {k: v / total_weight for k, v in weights.items()}
        else:
            # Equal weights if all scores are zero
            weights = {k: 1.0 / len(weights) for k in weights.keys()}
            
        logging.info(f"[{self.target}] Dynamic weights: {weights}")
        return weights
    
    def create_stacking_ensemble(self, base_models: Dict[str, Any], 
                                X_train: pd.DataFrame, y_train: pd.Series,
                                X_test: pd.DataFrame) -> Tuple[Any, np.ndarray]:
        """
        Create a stacking ensemble with meta-learner.
        """
        try:
            # Create base estimators list
            base_estimators = [(name, model) for name, model in base_models.items() if model is not None]
            
            if len(base_estimators) < 2:
                logging.warning(f"[{self.target}] Not enough base models for stacking ensemble")
                return None, np.zeros(len(X_test))
            
            # Create stacking regressor with Ridge as meta-learner
            stacking_regressor = StackingRegressor(
                estimators=base_estimators,
                final_estimator=Ridge(alpha=1.0),
                cv=5,
                n_jobs=-1
            )
            
            # Fit the stacking ensemble
            stacking_regressor.fit(X_train, y_train)
            
            # Make predictions
            predictions = stacking_regressor.predict(X_test)
            
            logging.info(f"[{self.target}] Stacking ensemble created with {len(base_estimators)} base models")
            
            return stacking_regressor, predictions
            
        except Exception as e:
            logging.error(f"[{self.target}] Stacking ensemble failed: {e}")
            return None, np.zeros(len(X_test))
    
    def create_voting_ensemble(self, base_models: Dict[str, Any], 
                             X_train: pd.DataFrame, y_train: pd.Series,
                             X_test: pd.DataFrame, weights: Dict[str, float] = None) -> Tuple[Any, np.ndarray]:
        """
        Create a voting ensemble with optional weights.
        """
        try:
            # Create base estimators list
            base_estimators = [(name, model) for name, model in base_models.items() if model is not None]
            
            if len(base_estimators) < 2:
                logging.warning(f"[{self.target}] Not enough base models for voting ensemble")
                return None, np.zeros(len(X_test))
            
            # Create voting regressor
            voting_regressor = VotingRegressor(
                estimators=base_estimators,
                weights=list(weights.values()) if weights else None,
                n_jobs=-1
            )
            
            # Fit the voting ensemble
            voting_regressor.fit(X_train, y_train)
            
            # Make predictions
            predictions = voting_regressor.predict(X_test)
            
            logging.info(f"[{self.target}] Voting ensemble created with {len(base_estimators)} base models")
            
            return voting_regressor, predictions
            
        except Exception as e:
            logging.error(f"[{self.target}] Voting ensemble failed: {e}")
            return None, np.zeros(len(X_test))
    
    def create_weighted_average_ensemble(self, base_predictions: Dict[str, np.ndarray], 
                                       weights: Dict[str, float]) -> np.ndarray:
        """
        Create a weighted average ensemble from base predictions.
        """
        if not base_predictions:
            return np.array([])
        
        # Ensure all predictions have the same length
        prediction_lengths = [len(pred) for pred in base_predictions.values()]
        if len(set(prediction_lengths)) > 1:
            min_length = min(prediction_lengths)
            base_predictions = {k: v[:min_length] for k, v in base_predictions.items()}
        
        # Calculate weighted average
        weighted_predictions = np.zeros(len(list(base_predictions.values())[0]))
        
        for model_name, predictions in base_predictions.items():
            if model_name in weights:
                weighted_predictions += weights[model_name] * predictions
        
        return weighted_predictions
    
    def create_adaptive_ensemble(self, base_predictions: Dict[str, np.ndarray], 
                               y_true: np.ndarray, lookback_days: int = 30) -> np.ndarray:
        """
        Create an adaptive ensemble that adjusts weights based on recent performance.
        """
        if not base_predictions:
            return np.array([])
        
        # Calculate dynamic weights based on recent performance
        weights = self.calculate_dynamic_weights(base_predictions, y_true, lookback_days)
        
        # Create weighted average
        adaptive_predictions = self.create_weighted_average_ensemble(base_predictions, weights)
        
        logging.info(f"[{self.target}] Adaptive ensemble created with dynamic weights")
        
        return adaptive_predictions
    
    def create_uncertainty_weighted_ensemble(self, base_predictions: Dict[str, np.ndarray], 
                                           prediction_uncertainties: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Create an ensemble weighted by prediction uncertainty (lower uncertainty = higher weight).
        """
        if not base_predictions:
            return np.array([])
        
        # Calculate weights based on inverse uncertainty
        weights = {}
        for model_name, predictions in base_predictions.items():
            if model_name in prediction_uncertainties:
                uncertainty = prediction_uncertainties[model_name]
                # Weight inversely proportional to uncertainty
                weights[model_name] = 1.0 / (1.0 + uncertainty.mean())
            else:
                weights[model_name] = 1.0
        
        # Normalize weights
        total_weight = sum(weights.values())
        if total_weight > 0:
            weights = {k: v / total_weight for k, v in weights.items()}
        
        # Create weighted average
        uncertainty_weighted_predictions = self.create_weighted_average_ensemble(base_predictions, weights)
        
        logging.info(f"[{self.target}] Uncertainty-weighted ensemble created")
        
        return uncertainty_weighted_predictions
    
    def evaluate_ensemble_performance(self, predictions: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
        """
        Evaluate ensemble performance using multiple metrics.
        """
        if len(predictions) != len(y_true):
            return {}
        
        metrics = {
            'mae': mean_absolute_error(y_true, predictions),
            'rmse': np.sqrt(mean_squared_error(y_true, predictions)),
            'r2': r2_score(y_true, predictions),
            'mape': np.mean(np.abs((y_true - predictions) / np.where(y_true != 0, y_true, 1))) * 100
        }
        
        return metrics
    
    def save_ensemble_model(self, ensemble_model: Any, ensemble_name: str):
        """
        Save ensemble model to disk.
        """
        try:
            os.makedirs(self.model_dir, exist_ok=True)
            model_path = os.path.join(self.model_dir, f"{self.target}_{ensemble_name}_ensemble.pkl")
            joblib.dump(ensemble_model, model_path)
            logging.info(f"[{self.target}] Saved {ensemble_name} ensemble to {model_path}")
        except Exception as e:
            logging.error(f"[{self.target}] Failed to save ensemble model: {e}")
    
    def load_ensemble_model(self, ensemble_name: str) -> Any:
        """
        Load ensemble model from disk.
        """
        try:
            model_path = os.path.join(self.model_dir, f"{self.target}_{ensemble_name}_ensemble.pkl")
            if os.path.exists(model_path):
                ensemble_model = joblib.load(model_path)
                logging.info(f"[{self.target}] Loaded {ensemble_name} ensemble from {model_path}")
                return ensemble_model
            else:
                logging.warning(f"[{self.target}] Ensemble model not found: {model_path}")
                return None
        except Exception as e:
            logging.error(f"[{self.target}] Failed to load ensemble model: {e}")
            return None

def create_advanced_ensemble(base_models: Dict[str, Any], 
                           base_predictions: Dict[str, np.ndarray],
                           X_train: pd.DataFrame, y_train: pd.Series,
                           X_test: pd.DataFrame, target: str) -> Tuple[Any, np.ndarray]:
    """
    Create the best ensemble for the given models and data.
    """
    ensemble_manager = AdvancedEnsemble(target)
    
    # Try stacking ensemble first
    stacking_model, stacking_preds = ensemble_manager.create_stacking_ensemble(
        base_models, X_train, y_train, X_test
    )
    
    if stacking_model is not None:
        # Evaluate stacking performance
        stacking_metrics = ensemble_manager.evaluate_ensemble_performance(stacking_preds, y_train.iloc[-len(stacking_preds):])
        logging.info(f"[{target}] Stacking ensemble metrics: {stacking_metrics}")
        
        return stacking_model, stacking_preds
    
    # Fallback to adaptive ensemble
    logging.info(f"[{target}] Falling back to adaptive ensemble")
    adaptive_preds = ensemble_manager.create_adaptive_ensemble(base_predictions, y_train.values)
    
    return None, adaptive_preds


