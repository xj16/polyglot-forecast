"""Ensure the repo root is importable so ``polyglot_forecast`` resolves without
an editable install when running ``pytest`` straight from a checkout."""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
