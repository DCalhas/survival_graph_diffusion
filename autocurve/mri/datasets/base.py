import time
import datetime
import h5py
import torch
import os
import nibabel
import numpy as np
import glob
import warnings

from torchvision.transforms import v2

class MRIScan:
	def __init__(self, path):
		self.scan_id=path.split("/")[-2]
		self.patient_id=path.split("/")[-4]
		self.date=np.datetime64(datetime.datetime.strptime(path.split("/")[-3], "%Y-%m-%d_%H_%M_%S.0"))
		self.clinical=None
		self.image=None
	
	def __str__(self):
		return f"MRIScan(scan_id={self.scan_id}, patient_id={self.patient_id})"

	def __repr__(self):
		return f"MRIScan(scan_id={self.scan_id}, patient_id={self.patient_id})"
		

class _Dataset(torch.utils.data.Dataset):

	def __init__(self, patient_ids=None, dataset_dir=None, glob_regx=None, transform_output=False, transform_output_size=(100, 100), output_images=True):
		super(_Dataset, self).__init__()  

		if transform_output:
			self.transforms=v2.Compose([
					v2.RandomRotation((-90,90)),
					v2.RandomResizedCrop(transform_output_size, ratio=(0.4, 1.0)),
					v2.RandomHorizontalFlip(),
					v2.RandomVerticalFlip(),
					v2.Normalize(mean=[0.4419], std=[0.2276])
			])
		else:
			self.transforms=v2.Compose([
					v2.Resize(transform_output_size),
					v2.Normalize(mean=[0.4419], std=[0.2276])
			])
		self.transform_output=transform_output

		print("I: Searching for MRI files in dataset directory...", end="\r")
		self.mri_paths=glob.glob(f'{dataset_dir}/{glob_regx}')
		print("I: MRI files fetched                                                        ", end="\n")
		self.N=len(self.mri_paths)
		self.resolution=nibabel.load(self.mri_paths[0]).get_fdata().shape if self.N > 0 else (0, 0, 0)
		
		self.mri_paths=np.sort(self.mri_paths)

		self.patients=np.arange(self.N)
		
		if patient_ids is not None:
			self.patients=[]
			for i, path in enumerate(self.mri_paths):
				path_parts=path.split("/")
				if path_parts[-4] in patient_ids:
					self.patients.append(i)
			self.patients=np.array(list(self.patients))
		
		self.N=self.patients.shape[0]

		warnings.warn("Fix multiple updates of self.N in "+type(self).__name__)

		self.output_images=output_images

	def get_patient_ids(self):
		raise NotImplementedError

	def _transfrom_image(self, image):
		raise NotImplementedError

	def get_ID(self, idx, __reindex=True):
		raise NotImplementedError

	def drop_scan(self, scann_id):
		for i, idx in enumerate(self.patients):
			if self.get_ID(idx, False) == scann_id:
				self.patients=np.delete(self.patients, i)
				self.N=len(self.patients)
				return True
		return False

	def __len__(self,):
		return self.N