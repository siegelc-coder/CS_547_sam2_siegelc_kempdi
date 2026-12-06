import csv
import os
from pathlib import Path

def _create_csv(sample_dir: Path, mask_dir: Path) -> None:
    output_path = 'slake_masks.csv'
    samples = [items for items in sample_dir.iterdir()] 
    masks = [masks for masks in sample_dir.iterdir()]
    index = [i for i in range(len(samples))]
    header=[["sample_id", "detection_index", "mask_path"]]
    
    samples_mask = [list(cluster) for cluster in zip(samples, index, masks)]
    with open(output_path, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, dialect='excel')
        writer.writerows(header)
        writer.writerows(samples_mask)

