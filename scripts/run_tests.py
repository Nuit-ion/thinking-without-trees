"""Tests on another machine, where there is room for the networks (kaggle/school/job.py, plan "tests").

    python scripts/run_tests.py tests/test_wide.py tests/test_schoollearn.py
"""
import sys

import pytest

if __name__ == "__main__":
    sys.exit(pytest.main(["-q", "--durations=12", "-p", "no:cacheprovider", *sys.argv[1:]]))
