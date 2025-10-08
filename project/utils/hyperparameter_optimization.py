"""
Advanced hyperparameter optimization for improved model accuracy.
"""
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple
import logging
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import make_scorer
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

# Model imports
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor

logging.basicConfig(level=logging.INFO)

class AdvancedHyperparameterOptimizer:
    """
    Advanced hyperparameter optimization using Optuna for better accuracy.
    """
    
    def __init__(self, n_trials: int = 50, cv_splits: int = 5):
        self.n_trials = n_trials
        self.cv_splits = cv_splits
        self.study_cache = {}
        
    def optimize_xgboost(self, X_train: pd.DataFrame, y_train: pd.Series, 
                        target: str) -> Dict[str, Any]:
        """Optimize XGBoost hyperparameters using Optuna."""
        
        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 200),  # Reduced from 100-500
                'max_depth': trial.suggest_int('max_depth', 2, 4),  # Reduced from 3-8
                'learning_rate': trial.suggest_float('learning_rate', 0.05, 0.2),  # Narrowed range
                'subsample': trial.suggest_float('subsample', 0.7, 0.9),  # Narrowed range
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 0.9),  # Narrowed range
                'reg_alpha': trial.suggest_float('reg_alpha', 0.1, 2.0),  # Increased minimum
                'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 2.0),  # Increased minimum
                'min_child_weight': trial.suggest_int('min_child_weight', 3, 8),  # Increased minimum
                'gamma': trial.suggest_float('gamma', 0.0, 1.0),  # Reduced maximum
                'random_state': 42,
                'n_jobs': -1,
                'verbosity': 0
            }
            
            model = XGBRegressor(**params)
            
            # Time series cross-validation
            tscv = TimeSeriesSplit(n_splits=self.cv_splits)
            scores = []
            
            for train_idx, val_idx in tscv.split(X_train):
                X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
                
                model.fit(X_tr, y_tr)
                pred = model.predict(X_val)
                
                # Use MAE as the metric (lower is better)
                mae = np.mean(np.abs(y_val - pred))
                scores.append(mae)
            
            return np.mean(scores)
        
        study = optuna.create_study(
            direction='minimize',
            sampler=TPESampler(seed=42),
            pruner=MedianPruner()
        )
        
        study.optimize(objective, n_trials=self.n_trials)
        
        logging.info(f"[{target}] XGBoost optimization completed. Best MAE: {study.best_value:.4f}")
        
        return study.best_params
    
    def optimize_lightgbm(self, X_train: pd.DataFrame, y_train: pd.Series, 
                         target: str) -> Dict[str, Any]:
        """Optimize LightGBM hyperparameters using Optuna."""
        
        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 200),  # Reduced from 100-500
                'num_leaves': trial.suggest_int('num_leaves', 10, 31),  # Reduced from 10-100
                'max_depth': trial.suggest_int('max_depth', 2, 4),  # Reduced from 3-10
                'learning_rate': trial.suggest_float('learning_rate', 0.05, 0.2),  # Narrowed range
                'subsample': trial.suggest_float('subsample', 0.7, 0.9),  # Narrowed range
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 0.9),  # Narrowed range
                'reg_alpha': trial.suggest_float('reg_alpha', 0.1, 2.0),  # Increased minimum
                'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 2.0),  # Increased minimum
                'min_child_samples': trial.suggest_int('min_child_samples', 10, 30),  # Increased minimum
                'min_child_weight': trial.suggest_float('min_child_weight', 0.1, 2.0),  # Increased minimum
                'random_state': 42,
                'n_jobs': -1,
                'verbosity': -1
            }
            
            model = LGBMRegressor(**params)
            
            # Time series cross-validation
            tscv = TimeSeriesSplit(n_splits=self.cv_splits)
            scores = []
            
            for train_idx, val_idx in tscv.split(X_train):
                X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
                
                model.fit(X_tr, y_tr)
                pred = model.predict(X_val)
                
                mae = np.mean(np.abs(y_val - pred))
                scores.append(mae)
            
            return np.mean(scores)
        
        study = optuna.create_study(
            direction='minimize',
            sampler=TPESampler(seed=42),
            pruner=MedianPruner()
        )
        
        study.optimize(objective, n_trials=self.n_trials)
        
        logging.info(f"[{target}] LightGBM optimization completed. Best MAE: {study.best_value:.4f}")
        
        return study.best_params
    
    def optimize_histgradient(self, X_train: pd.DataFrame, y_train: pd.Series, 
                             target: str) -> Dict[str, Any]:
        """Optimize HistGradientBoostingRegressor hyperparameters using Optuna."""
        
        def objective(trial):
            params = {
                'max_iter': trial.suggest_int('max_iter', 50, 200),  # Reduced from 100-500
                'learning_rate': trial.suggest_float('learning_rate', 0.05, 0.2),  # Narrowed range
                'max_depth': trial.suggest_int('max_depth', 2, 4),  # Reduced from 3-10
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 5, 15),  # Increased minimum
                'l2_regularization': trial.suggest_float('l2_regularization', 0.1, 2.0),  # Increased minimum
                'max_bins': trial.suggest_categorical('max_bins', [128, 255]),  # Reduced options
                'early_stopping': True,
                'random_state': 42
            }
            
            model = HistGradientBoostingRegressor(**params)
            
            # Time series cross-validation
            tscv = TimeSeriesSplit(n_splits=self.cv_splits)
            scores = []
            
            for train_idx, val_idx in tscv.split(X_train):
                X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
                
                model.fit(X_tr, y_tr)
                pred = model.predict(X_val)
                
                mae = np.mean(np.abs(y_val - pred))
                scores.append(mae)
            
            return np.mean(scores)
        
        study = optuna.create_study(
            direction='minimize',
            sampler=TPESampler(seed=42),
            pruner=MedianPruner()
        )
        
        study.optimize(objective, n_trials=self.n_trials)
        
        logging.info(f"[{target}] HistGradient optimization completed. Best MAE: {study.best_value:.4f}")
        
        return study.best_params
    
    def optimize_linear_models(self, X_train: pd.DataFrame, y_train: pd.Series, 
                              target: str) -> Dict[str, Dict[str, Any]]:
        """Optimize linear model hyperparameters."""
        
        def objective_ridge(trial):
            alpha = trial.suggest_float('alpha', 0.01, 100.0)
            model = Ridge(alpha=alpha, random_state=42)
            
            tscv = TimeSeriesSplit(n_splits=self.cv_splits)
            scores = []
            
            for train_idx, val_idx in tscv.split(X_train):
                X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
                
                model.fit(X_tr, y_tr)
                pred = model.predict(X_val)
                
                mae = np.mean(np.abs(y_val - pred))
                scores.append(mae)
            
            return np.mean(scores)
        
        def objective_lasso(trial):
            alpha = trial.suggest_float('alpha', 0.001, 10.0)
            model = Lasso(alpha=alpha, random_state=42, max_iter=2000)
            
            tscv = TimeSeriesSplit(n_splits=self.cv_splits)
            scores = []
            
            for train_idx, val_idx in tscv.split(X_train):
                X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
                
                model.fit(X_tr, y_tr)
                pred = model.predict(X_val)
                
                mae = np.mean(np.abs(y_val - pred))
                scores.append(mae)
            
            return np.mean(scores)
        
        def objective_elasticnet(trial):
            alpha = trial.suggest_float('alpha', 0.001, 10.0)
            l1_ratio = trial.suggest_float('l1_ratio', 0.0, 1.0)
            model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42, max_iter=2000)
            
            tscv = TimeSeriesSplit(n_splits=self.cv_splits)
            scores = []
            
            for train_idx, val_idx in tscv.split(X_train):
                X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
                
                model.fit(X_tr, y_tr)
                pred = model.predict(X_val)
                
                mae = np.mean(np.abs(y_val - pred))
                scores.append(mae)
            
            return np.mean(scores)
        
        # Optimize Ridge
        ridge_study = optuna.create_study(direction='minimize')
        ridge_study.optimize(objective_ridge, n_trials=20)
        
        # Optimize Lasso
        lasso_study = optuna.create_study(direction='minimize')
        lasso_study.optimize(objective_lasso, n_trials=20)
        
        # Optimize ElasticNet
        elastic_study = optuna.create_study(direction='minimize')
        elastic_study.optimize(objective_elasticnet, n_trials=20)
        
        logging.info(f"[{target}] Linear models optimization completed")
        
        return {
            'ridge': ridge_study.best_params,
            'lasso': lasso_study.best_params,
            'elasticnet': elastic_study.best_params
        }
    
    def optimize_random_forest(self, X_train: pd.DataFrame, y_train: pd.Series, 
                              target: str) -> Dict[str, Any]:
        """Optimize Random Forest hyperparameters."""
        
        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'max_depth': trial.suggest_int('max_depth', 3, 15),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', 0.5, 0.8]),
                'bootstrap': trial.suggest_categorical('bootstrap', [True, False]),
                'random_state': 42,
                'n_jobs': -1
            }
            
            model = RandomForestRegressor(**params)
            
            tscv = TimeSeriesSplit(n_splits=self.cv_splits)
            scores = []
            
            for train_idx, val_idx in tscv.split(X_train):
                X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
                
                model.fit(X_tr, y_tr)
                pred = model.predict(X_val)
                
                mae = np.mean(np.abs(y_val - pred))
                scores.append(mae)
            
            return np.mean(scores)
        
        study = optuna.create_study(
            direction='minimize',
            sampler=TPESampler(seed=42)
        )
        
        study.optimize(objective, n_trials=30)
        
        logging.info(f"[{target}] Random Forest optimization completed. Best MAE: {study.best_value:.4f}")
        
        return study.best_params

def get_optimized_hyperparameters(X_train: pd.DataFrame, y_train: pd.Series, 
                                 target: str, model_type: str) -> Dict[str, Any]:
    """
    Get optimized hyperparameters for a specific model type.
    """
    # Use fewer trials for faster optimization
    optimizer = AdvancedHyperparameterOptimizer(n_trials=10, cv_splits=3)
    
    if model_type.lower() == 'xgboost':
        return optimizer.optimize_xgboost(X_train, y_train, target)
    elif model_type.lower() == 'lightgbm':
        return optimizer.optimize_lightgbm(X_train, y_train, target)
    elif model_type.lower() == 'histgradient':
        return optimizer.optimize_histgradient(X_train, y_train, target)
    elif model_type.lower() == 'randomforest':
        return optimizer.optimize_random_forest(X_train, y_train, target)
    elif model_type.lower() == 'linear':
        return optimizer.optimize_linear_models(X_train, y_train, target)
    elif model_type.lower() in ['arima', 'sarimax']:
        # ARIMA/SARIMAX models don't have hyperparameters to optimize
        logging.info(f"[{target}] {model_type} models don't require hyperparameter optimization")
        return {}
    elif model_type.lower() in ['lstm', 'n-beats', 'nbeats', 'tcn']:
        # Neural network models have different hyperparameter optimization approaches
        # For now, return empty dict to use default parameters
        logging.info(f"[{target}] {model_type} models use default parameters (neural network optimization not implemented)")
        return {}
    else:
        logging.warning(f"Unknown model type: {model_type}")
        return {}
