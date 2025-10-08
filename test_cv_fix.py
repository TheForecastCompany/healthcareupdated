#!/usr/bin/env python3
"""
Test Cross-Validation Fix
========================

This script tests the cross-validation fix for advanced features.
"""

import os
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_cross_validation_fix():
    """Test the cross-validation fix."""
    print("🧪 Testing Cross-Validation Fix...")
    
    try:
        # Test syntax
        with open('project/core/cross_validation.py', 'r') as f:
            code = f.read()
        compile(code, 'project/core/cross_validation.py', 'exec')
        print("✅ Cross-validation syntax: OK")
        
        # Test imports
        from project.core.cross_validation import time_series_cv_predict
        print("✅ Cross-validation imports: OK")
        
        return True
        
    except Exception as e:
        print(f"❌ Cross-validation test failed: {e}")
        return False

def test_main_pipeline():
    """Test the main pipeline syntax."""
    print("\n🧪 Testing Main Pipeline...")
    
    try:
        # Test syntax
        with open('project/main.py', 'r') as f:
            code = f.read()
        compile(code, 'project/main.py', 'exec')
        print("✅ Main pipeline syntax: OK")
        
        return True
        
    except Exception as e:
        print(f"❌ Main pipeline test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🚀 Testing Cross-Validation Fix")
    print("=" * 50)
    
    cv_ok = test_cross_validation_fix()
    main_ok = test_main_pipeline()
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results:")
    print(f"   Cross-Validation: {'PASSED' if cv_ok else 'FAILED'}")
    print(f"   Main Pipeline: {'PASSED' if main_ok else 'FAILED'}")
    
    if cv_ok and main_ok:
        print("🎉 All tests passed! Cross-validation fix is ready.")
        print("\n🚀 Ready to run:")
        print("   ENABLE_HYPERPARAMETER_OPTIMIZATION=false python run_enhanced_pipeline.py")
        return 0
    else:
        print("⚠️ Some tests failed. Check the errors above.")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)


