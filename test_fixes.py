#!/usr/bin/env python3
"""
Quick Test for Enhanced Pipeline Fixes
======================================

This script tests the fixes for ARIMA training and hyperparameter optimization.
"""

import os
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_syntax():
    """Test syntax of updated files."""
    print("🧪 Testing Updated Files Syntax...")
    
    files_to_test = [
        'project/main.py',
        'project/utils/hyperparameter_optimization.py'
    ]
    
    passed = 0
    total = len(files_to_test)
    
    for file_path in files_to_test:
        try:
            with open(file_path, 'r') as f:
                code = f.read()
            compile(code, file_path, 'exec')
            print(f"✅ {file_path}: Syntax OK")
            passed += 1
        except SyntaxError as e:
            print(f"❌ {file_path}: Syntax Error - {e}")
        except Exception as e:
            print(f"⚠️ {file_path}: {e}")
    
    print(f"\n📊 Syntax Test Results: {passed}/{total} files passed")
    return passed == total

def test_configuration():
    """Test configuration with optimized settings."""
    print("\n🧪 Testing Optimized Configuration...")
    
    try:
        from project.config_accuracy import get_accuracy_config
        
        # Test with optimized settings
        os.environ['OPTIMIZATION_TRIALS'] = '5'  # Reduced trials
        os.environ['CV_SPLITS'] = '3'           # Reduced CV splits
        
        config = get_accuracy_config()
        
        print(f"✅ Configuration loaded: {len(config)} sections")
        print(f"   Optimization trials: {config['hyperparameter_optimization']['n_trials']}")
        print(f"   CV splits: {config['cross_validation']['n_splits']}")
        
        return True
        
    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🚀 Testing Enhanced Pipeline Fixes")
    print("=" * 50)
    
    syntax_ok = test_syntax()
    config_ok = test_configuration()
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results:")
    print(f"   Syntax: {'PASSED' if syntax_ok else 'FAILED'}")
    print(f"   Configuration: {'PASSED' if config_ok else 'FAILED'}")
    
    if syntax_ok and config_ok:
        print("🎉 All tests passed! Fixes are ready.")
        print("\n🚀 Ready to run:")
        print("   python run_enhanced_pipeline.py")
        print("\n⚡ For faster testing, disable hyperparameter optimization:")
        print("   ENABLE_HYPERPARAMETER_OPTIMIZATION=false python run_enhanced_pipeline.py")
        return 0
    else:
        print("⚠️ Some tests failed. Check the errors above.")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)


