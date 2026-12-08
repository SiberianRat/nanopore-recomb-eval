#!/usr/bin/env python3
"""Run the project-local assembly evaluator."""

import os
from os.path import join
import sys

sys.path.insert(0, join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from recomb_eval.cli import main


if __name__ == "__main__":
    main()
