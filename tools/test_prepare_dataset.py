import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

try:
    from prepare_dataset import convert_dataset, main
except ModuleNotFoundError as error:
    if error.name != "prepare_dataset":
        raise
    from tools.prepare_dataset import convert_dataset, main

if __name__ == "__main__":
    unittest.main()
