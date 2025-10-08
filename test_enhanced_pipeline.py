#!/usr/bin/env python3
"""
Quick Test Script for Enhanced Pipeline Fixes
============================================

This script tests the enhanced pipeline with a small subset of data
to verify the fixes work correctly.
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def test_enhanced_features():
    """Test the enhanced features generation."""
    print("🧪 Testing Enhanced Features Generation...")
    
    try:
        from project.utils.advanced_features import create_advanced_features_combined
        
        # Create sample data
        dates = pd.date_range('2023-01-01', periods=100, freq='D')
        sample_data = pd.DataFrame({
            'Total Encounters': np.random.poisson(50, 100),
            'Total Discharges': np.random.poisson(45, 100),
            'Total Admissions': np.random.poisson(40, 100)
        }, index=dates)
        
        # Test advanced features
        features = create_advanced_features_combined(
            train_df=sample_data,
            test_df=sample_data.iloc[[-1]],
            targets=['Total Encounters', 'Total Discharges', 'Total Admissions'],
            max_lag=21
        )
        
        print(f"✅ Advanced features generated: {features.shape}")
        print(f"   Features: {list(features.columns)[:10]}...")
        return True
        
    except Exception as e:
        print(f"❌ Advanced features test failed: {e}")
        return False

def test_hyperparameter_optimization():
    """Test the hyperparameter optimization."""
    print("\n🧪 Testing Hyperparameter Optimization...")
    
    try:
        from project.utils.hyperparameter_optimization import get_optimized_hyperparameters
        
        # Create sample data
        X_sample = pd.DataFrame(np.random.randn(100, 10), columns=[f'feature_{i}' for i in range(10)])
        y_sample = pd.Series(np.random.randn(100))
        
        # Test optimization for different model types
        for model_type in ['xgboost', 'lightgbm', 'arima', 'sarimax']:
            params = get_optimized_hyperparameters(X_sample, y_sample, 'test_target', model_type)
            print(f"   {model_type}: {len(params)} parameters")
        
        print("✅ Hyperparameter optimization test passed")
        return True
        
    except Exception as e:
        print(f"❌ Hyperparameter optimization test failed: {e}")
        return False

def test_configuration():
    """Test the configuration system."""
    print("\n🧪 Testing Configuration System...")
    
    try:
        from project.config_accuracy import get_accuracy_config, validate_accuracy_config
        
        config = get_accuracy_config()
        is_valid = validate_accuracy_config(config)
        
        print(f"✅ Configuration loaded: {len(config)} sections")
        print(f"   Validation: {'PASSED' if is_valid else 'FAILED'}")
        return is_valid
        
    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🚀 Running Enhanced Pipeline Tests")
    print("=" * 50)
    
    tests = [
        test_configuration,
        test_enhanced_features,
        test_hyperparameter_optimization,
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Enhanced pipeline is ready.")
        return 0
    else:
        print("⚠️ Some tests failed. Check the errors above.")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)


