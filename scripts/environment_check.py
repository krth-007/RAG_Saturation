from __future__ import annotations

import importlib
import platform
import sys

PACKAGES = [
    "numpy",
    "pandas",
    "sklearn",
    "xgboost",
    "yaml",
    "matplotlib",
    "sentence_transformers",
    "faiss",
    "datasets",
    "transformers",
    "torch",
]

print("Python:", sys.version)
print("Platform:", platform.platform())
print("\nPackage status:")
for name in PACKAGES:
    try:
        mod = importlib.import_module(name)
        print(f"  OK   {name:24s} {getattr(mod, '__version__', 'version-unknown')}")
    except Exception as exc:
        print(f"  MISS {name:24s} {type(exc).__name__}: {str(exc)[:120]}")
