"""Compatibility wrapper for publication-grade comparison.

All comparisons now run through evaluate_oos.py to avoid inconsistent paths,
demo simulations, and test-informed routing.
"""
from evaluate_oos import main


if __name__ == "__main__":
    main()

