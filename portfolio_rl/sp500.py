"""Deprecated legacy SP500 transfer script.

Cross-market transfer should be added as a separate configured experiment using
the same causal feature, walk-forward, and backtest modules.
"""
from evaluate_oos import main


if __name__ == "__main__":
    main()

