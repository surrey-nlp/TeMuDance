"""Compatibility for commands and imports using the original Python package name."""
import sys

import dance_pipeline

sys.modules[__name__] = dance_pipeline
