"""Load in dataset, pass them through prepare_dataset.py, then feed them to SAMS. Compare Ground Truth to SAM outputs and evaluate IOU"""

import fiftyone
from fiftyone.utils.huggingface import load_from_hub
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.sam2_image_predictor import SAM2ImagePredictor
import torch
#from prepare_dataset import 

def device_helper():
    return (torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu")

def dataset_helper(dataset):
    #prepped_dataset = 
    #return preppdataset
    pass

def test_dataset(dataset, device):
    #Run SAM on image, then take the coordinates from the ground truth
    #and get the mask. Pixel-wise IOU calculation on the two masks to calculate
    #score. We can display the mask vs the ground truth for the presentation
    #and calculate average IOU score.
    sam2_checkpoint = "checkpoints/sam2.1_hiera_tiny.pt"
    model_cfg = "configs/sam2.1/sam2.1_hiera_t.yaml"
    sam2_model = build_sam2(model_cfg, sam2_checkpoint, device=device)
    
    

def main():
    '''
    try:
        slake = fiftyone.load_dataset("Voxel51/SLAKE")
    except fiftyone.DatasetNotFoundError:
        slake  = load_from_hub("Voxel51/SLAKE", persistent=True)
    ''' 
    #prepped_slake = prepare_dataset(slake)
    #device = device_helper()    
    #test_dataset(prepped_slake, device)

if __name__ == "__main__":
    main()