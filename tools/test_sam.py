"""Load in dataset, pass them through prepare_dataset.py, then feed them to SAMS. Compare Ground Truth to SAM outputs and evaluate IOU"""

import fiftyone
from fiftyone.utils.huggingface import load_from_hub

def dataset_helper(dataset):
    #prepped_dataset = 
    #return preppdataset

def test_dataset(dataset):
    #Run SAM on image, then take the coordinates from the ground truth
    #and get the mask. Pixel-wise IOU calculation on the two masks to calculate
    #score. We can display the mask vs the ground truth for the presentation
    #and calculate average IOU score.
    pass

def main():
    slake  = load_from_hub("Voxel51/SLAKE")
    sam_slake = dataset_helper(slake)
    

if __name__ == "__main__":
    main()