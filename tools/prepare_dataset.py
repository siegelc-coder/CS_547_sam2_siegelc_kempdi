"""Convert image/mask datasets into SAM 2's DAVIS-style PNG training layout."""


import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ManifestRow:
    line: int
    split: str
    sequence: str
    frame: int
    image: Path
    mask: Path
    object_id: Optional[str]
    mask_value: Optional[int]


def main():
    
    

if __name__ == "__main__":
    main()
