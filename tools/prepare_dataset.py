"""Convert image/mask datasets into SAM 2's DAVIS-style PNG training layout."""
import fiftyone
import fiftyone.zoo
import datasets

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
    coco_dataset = fiftyone.zoo.load_zoo_dataset("coco-2014", split="test", max_samples=50, shuffle=True)
    
    lvis_datset = datasets.load_dataset("winvoker/lvis", split="test", trust_remote_code=True)
    
    
    #output = fiftyone.launch_app(testing_dataset)

if __name__ == "__main__":
    main()
