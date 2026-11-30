"""
Quick Launcher for pushing models to Hugging Face Hub.
"""
import sys
from pathlib import Path

# Add bundle root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from stage2_layout.push_to_hf import main

if __name__ == "__main__":
    main()
