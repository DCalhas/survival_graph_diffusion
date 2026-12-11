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

from autocurve.mri.datasets import _Dataset

class DatasetMRI(_Dataset):

    def __init__(self, patient_ids=None, 
                 dataset_dir=None, h5dataset_path=None, h5dataset_name=None, glob_regx="*/*/*/*.BET.FLIRT.nii.gz",
                transform_output=False, transform_output_size=(100, 100), force=False, clinical_dataset=None, output_clinical=False, use_vega_optimization=False, output_images=True):

        super(DatasetMRI, self).__init__(patient_ids=patient_ids, dataset_dir=dataset_dir, glob_regx=glob_regx, transform_output=transform_output, transform_output_size=transform_output_size, output_images=output_images)
        
        if h5dataset_path is not None:
            if h5dataset_name is None:
                raise ValueError("h5dataset_name must be provided if h5dataset_path is provided.")
        
        self.h5dataset_path=h5dataset_path
        self.h5dataset_name=h5dataset_name

        self.data_pointer=None
        if os.path.isfile(f"{self.h5dataset_path}/{self.h5dataset_name}.h5") and not force:
            print("I: h5 dataset file already exists. Loading h5 file toggle force to skip.", end="\n")
            data_pointer=h5py.File(f"{self.h5dataset_path}/{self.h5dataset_name}.h5", "r")
            self.N=data_pointer["adni"].shape[0]
            self.resolution=data_pointer["adni"].shape[1:]
            data_pointer.close()
        
        self.clinical_dataset=None
        
        if clinical_dataset is not None:
            self.set_clinical_dataset(clinical_dataset)
        
        self.output_clinical=output_clinical
        
    def get_patient_ids(self):
        return list({self.mri_paths[i].split("/")[-4] for i in self.patients})

    def __getitem__(self, idx):
        idx=self.patients[idx]
        MRI_image=MRIScan(self.mri_paths[idx])
        
        if self.output_images:
            if self.data_pointer is None:
                self.data_pointer=h5py.File(f"{self.h5dataset_path}/{self.h5dataset_name}.h5", "r")
            image=self.data_pointer["adni"][idx]
            image=self._transfrom_image(image)
            MRI_image.image=image
            
        if self.output_clinical:
            MRI_image.clinical=self.get_clinical_record(idx, False)
        return MRI_image
    
    def get_ID(self, idx, __reindex=True):
        if __reindex:
            idx=self.patients[idx]
        mri_path=self.mri_paths[idx] #load mri of the corresponding index
        return mri_path.split("/")[-2]
    
    def get_indices_by_patient_id(self, patient_id):
        indices=[]
        for i, idx in enumerate(self.patients):
            path=self.mri_paths[idx]
            patno=path.split("/")[-4]
            if patno == patient_id:
                indices.append(i)
        return indices
    
    def get_clinical_record(self, idx, __reindex=True):
        if __reindex:
            idx=self.patients[idx]
        clinical_id=self.scan_to_clinical[idx]
        clinical_record=self.clinical_dataset[clinical_id] if clinical_id is not None else None
        return clinical_record  
    
    def _transfrom_image(self, image):
        selected=np.linspace(50, 125, 20).astype(int) # TODO: add this as an argument to the dataset class
        image=image[:,:,selected]
        mri=torch.tensor(image.copy(), dtype=torch.float32).permute(2, 0, 1)
        mri=self.transforms(mri)
        image=mri.permute(1, 2, 0)
        return image
    
    def set_clinical_dataset(self, clinical_dataset):
        scan_to_clinical=[]
        for patient_id in self.patients:
            path=self.mri_paths[patient_id]
            patno=path.split("/")[-4]
            patient=np.where(clinical_dataset.individuals[clinical_dataset.indices] == patno)[0]
            if len(patient) == 0:
                scan_to_clinical.append(None)
            else:
                scan_to_clinical.append(patient[0])
                
        self.scan_to_clinical=np.array(scan_to_clinical)
        self.patients=np.where(np.array(scan_to_clinical) != None)[0]
        self.N=len(self.patients)
        self.clinical_dataset=clinical_dataset
        self.output_clinical=True
    
    def drop_scan(self, scann_id):
        warnings.warn("Maybe remove this if equal to PPMI in "+type(self).__name__)

        for i, idx in enumerate(self.patients):
            if self.get_ID(idx, False) == scann_id:
                self.patients=np.delete(self.patients, i)
                self.N=len(self.patients)
                return True
        return False

    def get_images_by_patient_id(self, patient_id, before_date=None):
        images=[]
        for idx in self.patients:
            path=self.mri_paths[idx]
            patno=path.split("/")[-4]
            if patno == patient_id:
                if before_date is not None:
                    date_str=path.split("/")[-3]
                    date=np.datetime64(datetime.datetime.strptime(date_str, "%Y-%m-%d_%H_%M_%S.0"))
                    if date >= before_date:
                        continue
                images.append(path.split("/")[-2])
        return images

    def set_data_pointer(self, force=False):
        if self.data_pointer is not None:
            print("I: Data pointers already set.", end="\n")
            return
        if(os.path.isfile(f"{self.h5dataset_path}/{self.h5dataset_name}.h5")):
            if not force:
                print("I: Data pointers h5 file already exists. Toggle force to create a new one.", end="\n")
                return
            print("I: Deleting existing h5 file.", end="\n")
            os.remove(f"{self.h5dataset_path}/{self.h5dataset_name}.h5")
                
        file_pointer=h5py.File(f"{self.h5dataset_path}/{self.h5dataset_name}.h5", "w")
        file_pointer.create_dataset("adni", (len(self.mri_paths), *self.resolution), chunks=(1, *self.resolution), dtype=np.float32, compression='gzip')
        for idx in range(len(self.mri_paths)):
            start_time=time.time()
            mri_path=self.mri_paths[idx] #load mri of the corresponding index
            instance=nibabel.load(mri_path).get_fdata() 
            instance=instance.astype(np.float32) # TODO: supres warnings about precision loss when converting to float32
            file_pointer["adni"][idx]=instance
            print("I: Setting data pointer "+str(idx+1)+"/"+str(len(self.mri_paths))+" took "+str(time.time()-start_time)+" seconds", end="\r")

        file_pointer.close()
        warnings.warn("Check if self.data_pointer is being used after set_data_pointer in "+type(self).__name__)
        #self.data_pointer=h5py.File(f"{self.h5dataset_path}/{self.h5dataset_name}.h5", "r")
        print("I: Successfuly set data pointers!", end="\n")