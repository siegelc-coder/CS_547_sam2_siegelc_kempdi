from sam2.build_sam import build_sam2
from training.trainer import Trainer
import torch

sam2_checkpoint = "checkpoints/sam2.1_hiera_large.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
sam2 = build_sam2(model_cfg, sam2_checkpoint, device=device, apply_postprocessing=False)


#Trainer only accepts hydra packaged config files. Hydra docs: https://hydra.cc/docs/intro/
#Allegedly Mose has a demo that shows how to use the trainer but I have been unsuccessful in finding it. Link: https://mose.video/#portfolio

experimental_trainer = Trainer(model=sam2, accelerator=device)