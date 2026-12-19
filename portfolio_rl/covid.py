"""Deprecated legacy COVID script.

COVID/crash analysis is now produced as a fold or regime slice from
evaluate_oos.py. This prevents special-case crash tuning.
"""
from evaluate_oos import main


if __name__ == "__main__":
    main()

