"""
Dynamic model selection based on recent performance for improved accuracy.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
import logging
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from collections import defaultdict, deque
import joblib
import os

logging.basicConfig(level=logging.INFO)

class DynamicModelSelector:
    """
    Dynamic model selection based on recent performance and stability.
    """
    
    def __init__(self, target: str, lookback_days: int = 30, min_performance_threshold: float = 0.1):
        self.target = target
        self.lookback_days = lookback_days
        self.min_performance_threshold = min_performance_threshold
        self.model_performance_history = defaultdict(lambda: deque(maxlen=lookback_days))
        self.model_stability_scores = {}
        self.model_trend_scores = {}
        self.selected_models = []
        
    def update_performance_history(self, model_name: str, predictions: np.ndarray, y_true: np.ndarray):
        """
        Update performance history for a model.
        """
        if len(predictions) != len(y_true):
            return
            
        # Calculate performance metrics
        mae = mean_absolute_error(y_true, predictions)
        rmse = np.sqrt(mean_squared_error(y_true, predictions))
        r2 = r2_score(y_true, predictions)
        
        # Calculate MAPE (avoid division by zero)
        mape = np.mean(np.abs((y_true - predictions) / np.where(y_true != 0, y_true, 1))) * 100
        
        performance_score = {
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'mape': mape,
            'composite_score': self._calculate_composite_score(mae, rmse, r2, mape)
        }
        
        self.model_performance_history[model_name].append(performance_score)
        
        logging.debug(f"[{self.target}] Updated performance for {model_name}: MAE={mae:.4f}, R²={r2:.4f}")
    
    def _calculate_composite_score(self, mae: float, rmse: float, r2: float, mape: float) -> float:
        """
        Calculate a composite performance score (higher is better).
        """
        # Normalize metrics (lower MAE, RMSE, MAPE = better; higher R² = better)
        mae_score = 1.0 / (1.0 + mae)
        rmse_score = 1.0 / (1.0 + rmse)
        mape_score = 1.0 / (1.0 + mape / 100)  # Convert MAPE to decimal
        r2_score = max(0, r2)  # Only positive R²
        
        # Weighted composite score
        composite_score = 0.3 * mae_score + 0.2 * rmse_score + 0.2 * mape_score + 0.3 * r2_score
        
        return composite_score
    
    def calculate_model_stability(self, model_name: str) -> float:
        """
        Calculate model stability based on performance variance.
        """
        if model_name not in self.model_performance_history:
            return 0.0
            
        history = list(self.model_performance_history[model_name])
        if len(history) < 3:
            return 0.5  # Neutral stability for insufficient data
        
        # Calculate variance of composite scores
        composite_scores = [score['composite_score'] for score in history]
        stability = 1.0 / (1.0 + np.var(composite_scores))
        
        self.model_stability_scores[model_name] = stability
        return stability
    
    def calculate_trend_performance(self, model_name: str) -> float:
        """
        Calculate how well the model captures trends.
        """
        if model_name not in self.model_performance_history:
            return 0.0
            
        history = list(self.model_performance_history[model_name])
        if len(history) < 5:
            return 0.5  # Neutral trend score for insufficient data
        
        # Calculate trend in performance over time
        composite_scores = [score['composite_score'] for score in history]
        
        # Simple linear trend
        x = np.arange(len(composite_scores))
        if len(x) > 1 and np.std(x) > 0:
            trend_slope = np.polyfit(x, composite_scores, 1)[0]
            trend_score = max(0, trend_slope)  # Only positive trends
        else:
            trend_score = 0.0
        
        self.model_trend_scores[model_name] = trend_score
        return trend_score
    
    def select_best_models(self, model_predictions: Dict[str, np.ndarray], 
                          y_true: np.ndarray, max_models: int = 5) -> List[str]:
        """
        Select the best performing models based on recent performance, stability, and trend.
        """
        if not model_predictions:
            return []
        
        # Update performance history for all models
        for model_name, predictions in model_predictions.items():
            self.update_performance_history(model_name, predictions, y_true)
        
        model_scores = {}
        
        for model_name in model_predictions.keys():
            if model_name not in self.model_performance_history:
                continue
                
            history = list(self.model_performance_history[model_name])
            if len(history) < 3:
                continue  # Skip models with insufficient history
            
            # Calculate different performance aspects
            recent_performance = np.mean([score['composite_score'] for score in history[-5:]])  # Last 5 predictions
            stability = self.calculate_model_stability(model_name)
            trend = self.calculate_trend_performance(model_name)
            
            # Combined score
            combined_score = 0.5 * recent_performance + 0.3 * stability + 0.2 * trend
            
            # Apply minimum performance threshold
            if recent_performance >= self.min_performance_threshold:
                model_scores[model_name] = combined_score
        
        # Sort models by combined score and select top performers
        sorted_models = sorted(model_scores.items(), key=lambda x: x[1], reverse=True)
        selected_models = [model_name for model_name, score in sorted_models[:max_models]]
        
        self.selected_models = selected_models
        
        logging.info(f"[{self.target}] Selected models: {selected_models}")
        logging.info(f"[{self.target}] Model scores: {dict(sorted_models[:max_models])}")
        
        return selected_models
    
    def get_model_weights(self, selected_models: List[str]) -> Dict[str, float]:
        """
        Get weights for selected models based on their performance.
        """
        if not selected_models:
            return {}
        
        weights = {}
        
        for model_name in selected_models:
            if model_name not in self.model_performance_history:
                continue
                
            history = list(self.model_performance_history[model_name])
            if len(history) < 3:
                continue
            
            # Use recent performance as weight
            recent_performance = np.mean([score['composite_score'] for score in history[-5:]])
            weights[model_name] = recent_performance
        
        # Normalize weights to sum to 1
        total_weight = sum(weights.values())
        if total_weight > 0:
            weights = {k: v / total_weight for k, v in weights.items()}
        else:
            # Equal weights if all scores are zero
            weights = {k: 1.0 / len(weights) for k in weights.keys()}
        
        logging.info(f"[{self.target}] Model weights: {weights}")
        return weights
    
    def should_retrain_model(self, model_name: str) -> bool:
        """
        Determine if a model should be retrained based on performance degradation.
        """
        if model_name not in self.model_performance_history:
            return False
            
        history = list(self.model_performance_history[model_name])
        if len(history) < 10:
            return False  # Not enough history to make decision
        
        # Check for performance degradation
        recent_performance = np.mean([score['composite_score'] for score in history[-5:]])
        historical_performance = np.mean([score['composite_score'] for score in history[:-5]])
        
        # Retrain if recent performance is significantly worse
        performance_degradation = historical_performance - recent_performance
        retrain_threshold = 0.1  # 10% degradation threshold
        
        should_retrain = performance_degradation > retrain_threshold
        
        if should_retrain:
            logging.info(f"[{self.target}] Model {model_name} should be retrained (degradation: {performance_degradation:.4f})")
        
        return should_retrain
    
    def get_model_recommendations(self) -> Dict[str, Any]:
        """
        Get recommendations for model improvement.
        """
        recommendations = {
            'best_models': self.selected_models,
            'stability_scores': dict(self.model_stability_scores),
            'trend_scores': dict(self.model_trend_scores),
            'retrain_candidates': []
        }
        
        # Identify models that should be retrained
        for model_name in self.model_performance_history.keys():
            if self.should_retrain_model(model_name):
                recommendations['retrain_candidates'].append(model_name)
        
        return recommendations
    
    def save_performance_history(self, filepath: str = None):
        """
        Save performance history to disk.
        """
        if filepath is None:
            filepath = f"models/{self.target}_performance_history.pkl"
        
        try:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            # Convert deque objects to lists for serialization
            serializable_history = {
                model_name: list(history) 
                for model_name, history in self.model_performance_history.items()
            }
            
            data_to_save = {
                'performance_history': serializable_history,
                'stability_scores': self.model_stability_scores,
                'trend_scores': self.model_trend_scores,
                'selected_models': self.selected_models
            }
            
            joblib.dump(data_to_save, filepath)
            logging.info(f"[{self.target}] Saved performance history to {filepath}")
            
        except Exception as e:
            logging.error(f"[{self.target}] Failed to save performance history: {e}")
    
    def load_performance_history(self, filepath: str = None):
        """
        Load performance history from disk.
        """
        if filepath is None:
            filepath = f"models/{self.target}_performance_history.pkl"
        
        try:
            if os.path.exists(filepath):
                data = joblib.load(filepath)
                
                # Restore performance history
                for model_name, history_list in data.get('performance_history', {}).items():
                    self.model_performance_history[model_name] = deque(history_list, maxlen=self.lookback_days)
                
                # Restore other data
                self.model_stability_scores = data.get('stability_scores', {})
                self.model_trend_scores = data.get('trend_scores', {})
                self.selected_models = data.get('selected_models', [])
                
                logging.info(f"[{self.target}] Loaded performance history from {filepath}")
            else:
                logging.info(f"[{self.target}] No performance history file found at {filepath}")
                
        except Exception as e:
            logging.error(f"[{self.target}] Failed to load performance history: {e}")

def create_dynamic_model_selector(target: str) -> DynamicModelSelector:
    """
    Create a dynamic model selector for the given target.
    """
    return DynamicModelSelector(target, lookback_days=30, min_performance_threshold=0.1)


