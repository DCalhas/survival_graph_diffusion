import h5py
from torchvision.transforms.v2.functional import grayscale_to_rgb
import sys

import numpy as np
from transformers import AutoProcessor, AutoModel
import torch

sys.path.append("/root/repos/diferre")
print(sys.path)
import autocurve.mri as mri 


device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {device}")

model_id = "google/medsiglip-448"

model = AutoModel.from_pretrained(model_id).to(device)
processor = AutoProcessor.from_pretrained(model_id)


dataset_dir = "/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/pre_mri"
glob_regx = "*/*/*/*.BET.FLIRT.nii.gz"
h5dataset_name = "adni_all"
dataset = mri.DatasetMRI(#patient_ids=patients,
                     dataset_dir=dataset_dir, h5dataset_path=dataset_dir, h5dataset_name=h5dataset_name, glob_regx=glob_regx,
                     transform_output=False, transform_output_size=(448,448))

def normalize_image(image):
    image = image
    image = image - image.min()
    image = image / image.max()
    image = grayscale_to_rgb(image.permute(2, 0, 1))
    return image.numpy()

output_path = dataset_dir + "/converted_images.h5"

with h5py.File(output_path, "w") as h5f:
    for i in range(len(dataset)):
        image = dataset[i]
        image_id = dataset.get_ID(i)
        feature_slices = []

        for j in range(image.shape[2]):
            slice = image[:, :, j:j+1]
            slice = torch.tensor([normalize_image(slice)]).to(device)
            processed_image = model.vision_model(slice).pooler_output
            feature_slices.append(processed_image.detach().cpu().numpy().squeeze(0))

        converted_image = np.stack(feature_slices, axis=0)
        h5f.create_dataset(image_id, data=converted_image, compression="gzip")
        h5f[image_id].attrs["image_id"] = image_id
        print(f"Saved image ID: {image_id} {i+1}/{len(dataset)}")