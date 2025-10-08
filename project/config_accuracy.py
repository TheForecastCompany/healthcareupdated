"""
Configuration for accuracy improvements in the forecasting pipeline.
"""
import os
from typing import Dict, List, Any

# =============================================================================
# ACCURACY IMPROVEMENT CONFIGURATION
# =============================================================================

# Feature Engineering Improvements
ADVANCED_FEATURES_CONFIG = {
    'enable_advanced_features': True,
    'max_lag_days': 21,  # Increased from 8 to capture more temporal patterns
    'rolling_windows': [3, 7, 14, 21, 30],  # Multiple time scales
    'volatility_windows': [7, 14, 21],  # Different volatility measures
    'trend_windows': [7, 14],  # Trend analysis windows
    'seasonal_periods': [7, 14, 28],  # Seasonal decomposition periods
    'autocorrelation_lags': [1, 7, 14],  # Autocorrelation analysis
    'statistical_windows': [7, 14, 21],  # Statistical feature windows
    'enable_cyclical_encoding': True,  # Cyclical encoding for time features
    'enable_interaction_features': True,  # Target-calendar interactions
    'enable_statistical_features': True,  # Skewness, kurtosis, entropy
    'enable_change_point_detection': True,  # Change point detection
}

# Hyperparameter Optimization
HYPERPARAMETER_OPTIMIZATION_CONFIG = {
    'enable_optimization': True,
    'optimization_method': 'optuna',  # 'optuna' or 'grid_search'
    'n_trials': 50,  # Number of optimization trials
    'cv_splits': 5,  # Cross-validation splits
    'optimization_metric': 'mae',  # Metric to optimize
    'enable_early_stopping': True,
    'optimization_timeout': 3600,  # 1 hour timeout
    'models_to_optimize': [
        'xgboost',
        'lightgbm', 
        'histgradient',
        'randomforest',
        'linear'
    ]
}

# Advanced Ensemble Configuration
ADVANCED_ENSEMBLE_CONFIG = {
    'enable_advanced_ensemble': True,
    'ensemble_methods': [
        'stacking',
        'voting',
        'adaptive_weighted',
        'uncertainty_weighted'
    ],
    'meta_learner': 'ridge',  # Meta-learner for stacking
    'cv_folds': 5,  # Cross-validation folds for meta-learner
    'enable_dynamic_weights': True,  # Dynamic weight calculation
    'weight_lookback_days': 30,  # Days to look back for weight calculation
    'uncertainty_method': 'prediction_variance',  # Uncertainty estimation method
}

# Dynamic Model Selection
DYNAMIC_MODEL_SELECTION_CONFIG = {
    'enable_dynamic_selection': True,
    'performance_lookback_days': 30,  # Days to look back for performance
    'min_performance_threshold': 0.1,  # Minimum performance threshold
    'max_selected_models': 5,  # Maximum number of models to select
    'stability_weight': 0.3,  # Weight for stability in model selection
    'trend_weight': 0.2,  # Weight for trend performance
    'recent_performance_weight': 0.5,  # Weight for recent performance
    'retrain_degradation_threshold': 0.1,  # Performance degradation threshold for retraining
    'enable_automatic_retraining': True,  # Automatic retraining of degraded models
}

# Model-Specific Improvements
MODEL_SPECIFIC_CONFIG = {
    'xgboost': {
        'enable_feature_importance': True,
        'enable_early_stopping': True,
        'enable_categorical_features': True,
        'tree_method': 'hist',  # More efficient tree method
        'enable_gpu': False,  # Set to True if GPU available
    },
    'lightgbm': {
        'enable_feature_importance': True,
        'enable_early_stopping': True,
        'enable_categorical_features': True,
        'boosting_type': 'gbdt',  # Gradient boosting decision tree
        'objective': 'regression',
    },
    'histgradient': {
        'enable_early_stopping': True,
        'max_bins': 255,  # Increased bins for better accuracy
        'l2_regularization': 0.0,  # Can be optimized
    },
    'lstm': {
        'enable_attention': False,  # Attention mechanism (experimental)
        'enable_bidirectional': False,  # Bidirectional LSTM
        'enable_dropout': True,
        'dropout_rate': 0.2,
        'recurrent_dropout': 0.1,
        'enable_batch_normalization': True,
    },
    'nbeats': {
        'enable_ensemble_blocks': True,  # Multiple N-BEATS blocks
        'enable_skip_connections': True,  # Skip connections
        'enable_attention': False,  # Attention mechanism
    },
    'tcn': {
        'enable_residual_connections': True,  # Residual connections
        'enable_dropout': True,
        'dropout_rate': 0.2,
        'enable_batch_normalization': True,
    }
}

# Data Preprocessing Improvements
DATA_PREPROCESSING_CONFIG = {
    'enable_outlier_detection': True,
    'outlier_method': 'isolation_forest',  # 'isolation_forest', 'zscore', 'iqr'
    'outlier_threshold': 0.1,  # Fraction of data to consider as outliers
    'enable_missing_value_imputation': True,
    'imputation_method': 'iterative',  # 'iterative', 'knn', 'mean'
    'enable_feature_scaling': True,
    'scaling_method': 'robust',  # 'robust', 'standard', 'minmax'
    'enable_feature_selection': True,
    'feature_selection_method': 'mutual_info',  # 'mutual_info', 'f_regression', 'rfe'
    'max_features': 100,  # Maximum number of features to select
}

# Cross-Validation Improvements
CROSS_VALIDATION_CONFIG = {
    'enable_time_series_cv': True,
    'n_splits': 8,  # Number of CV splits
    'test_size': 0.2,  # Test set size
    'enable_gap_between_splits': True,  # Gap between train and test
    'gap_size': 1,  # Days of gap
    'enable_expanding_window': True,  # Expanding vs rolling window
    'min_train_size': 30,  # Minimum training set size
}

# Performance Monitoring
PERFORMANCE_MONITORING_CONFIG = {
    'enable_performance_tracking': True,
    'tracking_metrics': ['mae', 'rmse', 'r2', 'mape', 'correlation'],
    'enable_performance_alerts': True,
    'performance_degradation_threshold': 0.15,  # 15% degradation threshold
    'enable_model_comparison': True,
    'comparison_method': 'statistical_significance',  # Statistical significance testing
    'enable_performance_visualization': True,
    'save_performance_plots': True,
}

# Experimental Features (Use with caution)
EXPERIMENTAL_CONFIG = {
    'enable_transformer_models': False,  # Transformer-based models
    'enable_autoencoder_features': False,  # Autoencoder feature extraction
    'enable_gan_augmentation': False,  # GAN-based data augmentation
    'enable_meta_learning': False,  # Meta-learning for few-shot adaptation
    'enable_neural_architecture_search': False,  # Neural architecture search
}

# =============================================================================
# COMBINED CONFIGURATION
# =============================================================================

ACCURACY_IMPROVEMENT_CONFIG = {
    'advanced_features': ADVANCED_FEATURES_CONFIG,
    'hyperparameter_optimization': HYPERPARAMETER_OPTIMIZATION_CONFIG,
    'advanced_ensemble': ADVANCED_ENSEMBLE_CONFIG,
    'dynamic_model_selection': DYNAMIC_MODEL_SELECTION_CONFIG,
    'model_specific': MODEL_SPECIFIC_CONFIG,
    'data_preprocessing': DATA_PREPROCESSING_CONFIG,
    'cross_validation': CROSS_VALIDATION_CONFIG,
    'performance_monitoring': PERFORMANCE_MONITORING_CONFIG,
    'experimental': EXPERIMENTAL_CONFIG,
}

# =============================================================================
# VALIDATION FUNCTIONS
# =============================================================================

def validate_accuracy_config(config: Dict[str, Any]) -> bool:
    """
    Validate the accuracy improvement configuration.
    """
    required_sections = [
        'advanced_features',
        'hyperparameter_optimization', 
        'advanced_ensemble',
        'dynamic_model_selection',
        'model_specific',
        'data_preprocessing',
        'cross_validation',
        'performance_monitoring'
    ]
    
    for section in required_sections:
        if section not in config:
            print(f"Missing required configuration section: {section}")
            return False
    
    # Validate specific configurations
    if config['hyperparameter_optimization']['n_trials'] < 10:
        print("Warning: n_trials should be at least 10 for meaningful optimization")
    
    if config['cross_validation']['n_splits'] < 3:
        print("Warning: n_splits should be at least 3 for reliable cross-validation")
    
    if config['dynamic_model_selection']['max_selected_models'] < 2:
        print("Warning: max_selected_models should be at least 2 for ensemble")
    
    return True

def get_accuracy_config() -> Dict[str, Any]:
    """
    Get the accuracy improvement configuration.
    """
    return ACCURACY_IMPROVEMENT_CONFIG.copy()

# =============================================================================
# ENVIRONMENT VARIABLES OVERRIDE
# =============================================================================

# Allow environment variables to override configuration
if os.getenv('ENABLE_ADVANCED_FEATURES', '').lower() == 'true':
    ACCURACY_IMPROVEMENT_CONFIG['advanced_features']['enable_advanced_features'] = True

if os.getenv('ENABLE_HYPERPARAMETER_OPTIMIZATION', '').lower() == 'true':
    ACCURACY_IMPROVEMENT_CONFIG['hyperparameter_optimization']['enable_optimization'] = True

if os.getenv('ENABLE_ADVANCED_ENSEMBLE', '').lower() == 'true':
    ACCURACY_IMPROVEMENT_CONFIG['advanced_ensemble']['enable_advanced_ensemble'] = True

if os.getenv('ENABLE_DYNAMIC_SELECTION', '').lower() == 'true':
    ACCURACY_IMPROVEMENT_CONFIG['dynamic_model_selection']['enable_dynamic_selection'] = True

# Override optimization trials if specified
if os.getenv('OPTIMIZATION_TRIALS'):
    try:
        trials = int(os.getenv('OPTIMIZATION_TRIALS'))
        ACCURACY_IMPROVEMENT_CONFIG['hyperparameter_optimization']['n_trials'] = trials
    except ValueError:
        pass

# Override CV splits if specified
if os.getenv('CV_SPLITS'):
    try:
        splits = int(os.getenv('CV_SPLITS'))
        ACCURACY_IMPROVEMENT_CONFIG['cross_validation']['n_splits'] = splits
    except ValueError:
        pass


