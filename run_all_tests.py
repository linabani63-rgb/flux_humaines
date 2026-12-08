#!/usr/bin/env python3
"""Lance TOUS les tests unitaires du projet : python run_all_tests.py"""
import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))

names = sorted(
    ".".join(p.relative_to(SRC).with_suffix("").parts)
    for p in SRC.rglob("test_*.py")
)
suite = unittest.defaultTestLoader.loadTestsFromNames(names)
print(f"{len(names)} fichiers de tests")
result = unittest.TextTestRunner(verbosity=1).run(suite)
raise SystemExit(0 if result.wasSuccessful() else 1)
