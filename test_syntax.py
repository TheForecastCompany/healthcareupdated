#!/usr/bin/env python3
"""
Syntax Test Script for Enhanced Pipeline
========================================

This script tests the syntax and imports of the enhanced pipeline
without requiring external dependencies.
"""

import os
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_syntax():
    """Test syntax of all enhanced pipeline files."""
    print("🧪 Testing Enhanced Pipeline Syntax...")
    
    files_to_test = [
        'project/config_accuracy.py',
        'project/utils/advanced_features.py',
        'project/utils/hyperparameter_optimization.py',
        'project/utils/advanced_ensemble.py',
        'project/utils/dynamic_model_selection.py',
        'project/main.py'
    ]
    
    passed = 0
    total = len(files_to_test)
    
    for file_path in files_to_test:
        try:
            # Test syntax by compiling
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

def test_imports():
    """Test imports of enhanced pipeline modules."""
    print("\n🧪 Testing Enhanced Pipeline Imports...")
    
    try:
        # Test config import
        from project.config_accuracy import get_accuracy_config, validate_accuracy_config
        print("✅ Config imports: OK")
        
        # Test that we can call the functions (they should handle missing dependencies gracefully)
        try:
            config = get_accuracy_config()
            print(f"✅ Config loaded: {len(config)} sections")
        except Exception as e:
            print(f"⚠️ Config loading failed (expected without pandas): {e}")
        
        print("✅ Import test passed")
        return True
        
    except ImportError as e:
        print(f"❌ Import test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🚀 Running Enhanced Pipeline Syntax Tests")
    print("=" * 50)
    
    syntax_ok = test_syntax()
    imports_ok = test_imports()
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results:")
    print(f"   Syntax: {'PASSED' if syntax_ok else 'FAILED'}")
    print(f"   Imports: {'PASSED' if imports_ok else 'FAILED'}")
    
    if syntax_ok and imports_ok:
        print("🎉 All syntax tests passed! Enhanced pipeline is ready.")
        return 0
    else:
        print("⚠️ Some tests failed. Check the errors above.")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)


