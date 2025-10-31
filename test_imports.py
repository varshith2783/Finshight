# test_imports.py
import sys, traceback
print("python:", sys.executable)
try:
    import numpy as np
    print("numpy ok:", np.__version__, getattr(np, "__file__", None))
except Exception:
    traceback.print_exc()
    print("numpy import failed")

try:
    import pandas as pd
    print("pandas ok:", pd.__version__, getattr(pd, "__file__", None))
except Exception:
    traceback.print_exc()
    print("pandas import failed")
