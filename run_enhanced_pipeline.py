#!/usr/bin/env python3
"""
Enhanced Forecasting Pipeline Runner
====================================

This script runs the enhanced forecasting pipeline with all accuracy improvements:
- Advanced Feature Engineering
- Hyperparameter Optimization  
- Advanced Ensemble Techniques
- Dynamic Model Selection

Usage:
    python run_enhanced_pipeline.py

Environment Variables:
    ENABLE_ADVANCED_FEATURES=true          # Enable advanced features
    ENABLE_HYPERPARAMETER_OPTIMIZATION=true # Enable hyperparameter optimization
    ENABLE_ADVANCED_ENSEMBLE=true          # Enable advanced ensemble
    ENABLE_DYNAMIC_SELECTION=true          # Enable dynamic model selection
    OPTIMIZATION_TRIALS=50                 # Number of optimization trials
    CV_SPLITS=8                           # Cross-validation splits
"""

import os
import sys
import logging
import time
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('enhanced_pipeline.log')
    ]
)

def main():
    """Run the enhanced forecasting pipeline."""
    
    print("🚀 Starting Enhanced Forecasting Pipeline")
    print("=" * 60)
    
    # Display configuration
    print("📋 Configuration:")
    print(f"   Advanced Features: {os.getenv('ENABLE_ADVANCED_FEATURES', 'true')}")
    print(f"   Hyperparameter Optimization: {os.getenv('ENABLE_HYPERPARAMETER_OPTIMIZATION', 'true')}")
    print(f"   Advanced Ensemble: {os.getenv('ENABLE_ADVANCED_ENSEMBLE', 'true')}")
    print(f"   Dynamic Selection: {os.getenv('ENABLE_DYNAMIC_SELECTION', 'true')}")
    print(f"   Optimization Trials: {os.getenv('OPTIMIZATION_TRIALS', '50')}")
    print(f"   CV Splits: {os.getenv('CV_SPLITS', '8')}")
    print()
    
    start_time = time.time()
    
    try:
        # Import and run the enhanced main function
        from project.main import main as enhanced_main
        
        print("🎯 Running enhanced training and forecasting...")
        enhanced_main()
        
        end_time = time.time()
        duration = end_time - start_time
        
        print("\n" + "=" * 60)
        print("✅ Enhanced Pipeline Completed Successfully!")
        print(f"⏱️  Total Runtime: {duration:.2f} seconds ({duration/60:.2f} minutes)")
        print("📊 Results saved to:")
        print("   - enhanced_forecast_results.csv")
        print("   - enhanced_forecast_lower_bounds.csv") 
        print("   - enhanced_forecast_upper_bounds.csv")
        print("📝 Detailed logs saved to: enhanced_pipeline.log")
        
    except ImportError as e:
        print(f"❌ Import Error: {e}")
        print("Make sure you're running this from the project root directory")
        return 1
        
    except Exception as e:
        end_time = time.time()
        duration = end_time - start_time
        
        print(f"\n❌ Enhanced Pipeline Failed: {e}")
        print(f"⏱️  Runtime before failure: {duration:.2f} seconds")
        print("📝 Check enhanced_pipeline.log for detailed error information")
        
        logging.error(f"Pipeline failed: {e}", exc_info=True)
        return 1
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)


