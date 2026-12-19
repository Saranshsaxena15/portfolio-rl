"""Compatibility wrapper for fair benchmark evaluation.

Classical benchmark logic now lives in benchmarks_modern.py and is evaluated
only through the shared net-of-cost walk-forward engine.
"""
from evaluate_oos import main


if __name__ == "__main__":
    main()

