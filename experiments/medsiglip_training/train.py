from copy import copy
import sys
import h5py
import numpy as np
from transformers import AutoProcessor, AutoModel
from tensorflow.image import resize as tf_resize
import torch
import json
from transformers import TrainerCallback
sys.path.append("/root/repos/diferre")
import autocurve.mri as mri 
from transformers import TrainingArguments
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import StratifiedShuffleSplit
from autocurve.survival.cox.losses import CoxPHLoss
from autocurve.survival.aft.losses import ExponentialLoss
from autocurve.survival.cox import CoxSurvivalEvaluator
from autocurve.survival.aft import ExponentialSurvivalEvaluator 

loss_function = ExponentialLoss()

num_train_epochs = 50  # @param {type: "number"}
learning_rate = 1e-3  # @param {type: "number"}

training_args = TrainingArguments(
    output_dir="/root/repos/diferre/models",  # Writable directory for checkpoints/logs
    num_train_epochs=num_train_epochs,      # Number of training epochs
    per_device_train_batch_size=256,          # Batch size per device during training
    per_device_eval_batch_size=256,           # Batch size per device during evaluation
    gradient_accumulation_steps=5,          # Number of steps before performing a backward/update pass
    logging_steps=1,                       # Number of steps between logs
    save_strategy="epoch",                  # Save checkpoint every epoch
    eval_strategy="epoch",                  # Evaluate every `eval_steps`
    eval_steps=1,                          # Number of steps between evaluations
    learning_rate=learning_rate,            # Learning rate
    weight_decay=0.00,                      # Weight decay to apply
    warmup_steps=0,                         # Number of steps for linear warmup from 0 to learning rate
    lr_scheduler_type="cosine",             # Use cosine learning rate scheduler
    push_to_hub=False,                      # Push model to Hub
    report_to="tensorboard",                # Report metrics to tensorboard
)


# MedSigLIP-448 model and processor initialization
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model_id = "google/medsiglip-448"

# Dataset initialization
dataset_dir = "/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/pre_mri"
glob_regx = "*/*/*/*.BET.FLIRT.nii.gz"
h5dataset_name = "adni_all"
dataset = mri.DatasetMRI(#patient_ids=patients,
                     dataset_dir=dataset_dir, h5dataset_path=dataset_dir, h5dataset_name=h5dataset_name, glob_regx=glob_regx,
                     transform_output=False, transform_output_size=(448, 448))

import autocurve.clinical as clinical
dataset_clinical_dir = "/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni"
dataset_clinical_dir_vega = "/ceph/hpc/data/s25r10-02-users/calhasd/frida_backup/AUTH_PERSONEL_ONLY_diferre/adni"
# dataset_clinical_dir = dataset_clinical_dir_vega
dataset_clinical = clinical.models.base.DatasetClinical(None,
                                                        i_transition=1,
                                                        dataset_dir = dataset_clinical_dir)

indices = list(range(len(dataset_clinical.individuals)))
dataset_clinical = clinical.models.base.DatasetClinical(indices = indices,
                                                        i_transition=1,
                                                        transitions = dataset_clinical.filled_transitions,
                                                        dataset_dir = dataset_clinical_dir)

len(dataset_clinical)

dataset.output_clinical = True
dataset.output_images = False

def delete_missing(dataset):
    to_delete = set()
    data_pointer = h5py.File(f"/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/pre_mri/converted_images.h5", "r")
    for scan in dataset:
        if np.all(np.isnan(data_pointer[scan.scan_id][10])):
            to_delete.add(scan.scan_id)

    print(f"I: Found {len(to_delete)} samples with NaN values. Deleting them from the dataset.")
    for ID in to_delete:
        dataset.drop_scan(ID)
        
def delete_invalid(dataset):
    valid_scans = set()
    invalid_scans = set()
    procesed_patients = set()
    dictionary = {}
    for i, scan in enumerate(dataset):
        if scan.patient_id in dictionary.keys():
            continue
        valid_scans_ids = dataset.get_images_by_patient_id(scan.patient_id, scan.clinical.date)
        all_scans_ids = dataset.get_images_by_patient_id(scan.patient_id)
        invalid_scans_ids = set(all_scans_ids) - set(valid_scans_ids)
        invalid_scans.update(invalid_scans_ids)
        valid_scans.update(valid_scans_ids)
        procesed_patients.add(scan.patient_id)
        dictionary[scan.patient_id] = valid_scans_ids
        
    for invalid_scan in invalid_scans:
        dataset.drop_scan(invalid_scan)
    
def collate_fn(examples):
    # takes around 0.3 seconds to run    #TODO: otimize to only iterate thru examples onece
    pixel_values = []
    input_ids = []
    durations = []
    events = []
    for example in examples:
        # pixel_values.append(normalize_image(example[0][:,:,10:11]))
        input_ids.append(example.scan_id)
        durations.append(example.clinical.durations)
        events.append(example.clinical.censoring)
    pixel_values = torch.tensor(pixel_values)
    # input_ids = [example[2] for example in examples]
    durations = torch.tensor(durations)
    events = torch.tensor(events)
    # attention_mask = torch.tensor([example["attention_mask"] for example in examples])
    return {
        # "pixel_values": pixel_values,
        "input_ids": input_ids,
        "durations": durations,
        "events": events,
        # "attention_mask": attention_mask,
        "return_loss": True,
    }
    



from transformers import Trainer
import torch.nn as nn
import h5py
import random

dataset.set_clinical_dataset(dataset_clinical)
delete_missing(dataset)
delete_invalid(dataset)
print(f"Dataset size after cleaning: {len(dataset)} samples")

class CV_Splits:
    def __init__(self, dataset, n_splits = 5, test_size=0.2, random_state=42):
        self.dataset = dataset
        self.n_splits = n_splits
        self.test_size = test_size
        self.random_state = random_state
        self.splits = [None] * n_splits
        
        self.patient_transitions = {}
        for scan in dataset:
            self.patient_transitions[scan.patient_id] = scan.clinical.censoring

    def split(self):
        X = np.array(list(self.patient_transitions.keys()))
        y = np.array(list(self.patient_transitions.values()))
        skf = StratifiedKFold(n_splits=self.n_splits)
        sss = StratifiedShuffleSplit(n_splits=self.n_splits, test_size=self.test_size, random_state=self.random_state)
        
        for i, (train_patno_index, test_patno_index) in enumerate(skf.split(X, y)):
            train_index_val, val_index_val = list(sss.split(X[train_patno_index], y[train_patno_index]))[0]
            val_patno_index = train_patno_index[val_index_val]
            train_patno_index = train_patno_index[train_index_val]
            
            train_index = []
            val_index = []
            test_index = []
            for train_ids in X[train_patno_index]:
                train_index += dataset.get_indices_by_patient_id(train_ids)
                
            for val_ids in X[val_patno_index]:
                val_index += dataset.get_indices_by_patient_id(val_ids)
                
            for test_ids in X[test_patno_index]:
                test_index += dataset.get_indices_by_patient_id(test_ids)

            self.splits[i] = (np.sort(np.array(train_index)), np.sort(np.array(val_index)), np.sort(np.array(test_index)))

    def get_split(self, idx):
        if self.splits[idx] is None:
            self.split()
        train, val, test = self.splits[idx]
        return train, val, test

class Wrapper(nn.Module):
    def __init__(self, model, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.siglip = model
        self.heads = nn.Linear(1152, 1)
        nn.init.xavier_uniform_(self.heads.weight)
        self.data_pointer = h5py.File(f"/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/adni/pre_mri/converted_images.h5", "r")
        random.seed(42)
        
    def forward(self, **inputs):
        # print(inputs)
        output = []
        for IDs in inputs["input_ids"]:
            output.append(self.data_pointer[IDs][random.randint(0, 19)]) # TODO: chance slice 
            # slices = torch.as_tensor(self.data_pointer[IDs][:], device=device)
            # output.append(slices.mean(dim=0))
        output = torch.tensor(output).to(device)
        # output = torch.stack(output, dim=0)
        # print(output)
        # print(output.shape)
        # with torch.no_grad():
        # # print(inputs["pixel_values"])
        #     outputs = self.siglip.vision_model(inputs["pixel_values"])
        # print(outputs[1])
        # print(outputs[1].shape)
        # return None
        # return self.heads(outputs[1])
        return self.heads(output)

class CustomTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # labels = inputs.get("labels")
        # forward pass
        # print(inputs)
        outputs = model(**inputs)
        # logits = outputs.get("logits")
        # compute custom loss (suppose one has 3 labels with different weights)
        lossfn = loss_function
        loss = lossfn(outputs, inputs["durations"], inputs["events"])
        return (loss, {"logits": outputs}) if return_outputs else loss

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        metrics = super().evaluate(
            eval_dataset=eval_dataset,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )

        dataset_for_eval = eval_dataset if eval_dataset is not None else self.eval_dataset
        if dataset_for_eval is not None:
            # eval_loader = torch.utils.data.DataLoader(test, batch_size=len(test), collate_fn=collate_fn)
            eval_loader = self.get_eval_dataloader(dataset_for_eval)
            evaluator = CustomEvaluator(model=self.model, loader=eval_loader, scale=10)
            evaluator_metrics = evaluator(verbose=False)
            metrics[f"{metric_key_prefix}_cindex"] = float(evaluator_metrics[0, 0])
            metrics[f"{metric_key_prefix}_ibs"] = float(evaluator_metrics[0, 1])
            self.log(metrics)
            # print(f"Metrics after evaluation: {metrics}")
        return metrics


class JsonlLoggerCallback(TrainerCallback):
    def __init__(self, log_path, split_id):
        self.log_path = log_path
        self.split_id = split_id
        with open(self.log_path, "w", encoding="utf-8"):
            pass

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return control

        record = {"split": self.split_id, "step": state.global_step, "epoch": state.epoch}
        record.update(logs)
        with open(self.log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        return control
    
class CustomEvaluator(ExponentialSurvivalEvaluator):
    def compute_lambdas(self, device="cuda:0", norm=1):
        all_lam, all_k, all_times, all_events = [], [], [], []

        self.model.eval()
        with torch.no_grad():
            for batch in self.loader:
                durations = batch["durations"].to(device)
                event = batch["events"].to(device)  # <-- already 1=event, 0=censored

                theta = self.model(**batch)            # <-- now model outputs lambda
                lam = torch.exp(theta[:,0] * self.scale)     #  change this to optional
                k = torch.ones_like(lam)

                all_lam.append(lam.cpu())
                all_k.append(k.cpu())
                all_times.append(durations.cpu())
                all_events.append(event.cpu())

        self.lam = torch.cat(all_lam).numpy()
        self.k = torch.cat(all_k).numpy()
        self.time = torch.cat(all_times).numpy()
        self.event = torch.cat(all_events).numpy().astype(int)

# model = Wrapper(model).to(device)
cv_dataset = CV_Splits(dataset)

test_evaluator=CustomEvaluator(None, None, scale=10)

test_predictions, test_durations, test_events=[], [], []
test_mean, test_std=[],[]

for fold in range(cv_dataset.n_splits):
    train_indices, val_indices, test_indices = cv_dataset.get_split(fold)
    train = copy(dataset)
    val = copy(dataset)
    test = copy(dataset)
    
    for ds, indices in zip([train, val, test], [train_indices, val_indices, test_indices]):
        ds.patients = ds.patients[indices]
        ds.N = len(indices)
        ds.output_clinical = True
        ds.output_images = False
        
        
    model = AutoModel.from_pretrained(model_id).to(device)
    wraped_model = Wrapper(model).to(device)
    fold_log_path = f"/root/repos/diferre/models/medsiglip_fold_{fold}.jsonl"

    trainer = CustomTrainer(
        model=wraped_model,
        args=training_args,
        train_dataset=train,
        eval_dataset=val,  # Use subset of validation set for faster run
        data_collator=collate_fn,
        callbacks=[JsonlLoggerCallback(fold_log_path, fold)],
    )
    
    trainer.train()
    # trainer.save_model("/root/repos/diferre/models/medsiglip_rgb_test")
    test_metrics = trainer.evaluate(eval_dataset=test, metric_key_prefix="test")
    print(f"Test metrics for fold {fold}: {test_metrics}")
    # predict on test set
    # test_predictions = trainer.predict(test)
    # print(f"Test results for fold {fold}: {test_predictions}")
    
    results = trainer.predict(test)
    # print(f"Test results for fold {fold}: {results}")
    
    test_predictions.append(results.predictions)
    results = collate_fn(test)
    test_durations.append(results["durations"])
    test_events.append(results["events"])
    
    print(f"Fold {fold}:")
    print(f"  Train: {len(train.get_patient_ids()) : <5} patients, {len(train) : <5} samples")
    print(f"  Val:   {len(val.get_patient_ids()) : <5} patients, {len(val) : <5} samples")
    print(f"  Test:  {len(test.get_patient_ids()) : <5} patients, {len(test) : <5} samples")
    
    
with torch.no_grad():
    test_predictions=np.concatenate(test_predictions, axis=0)
        
    test_durations=torch.concatenate(test_durations, dim=0).cpu().numpy()
    test_events=torch.concatenate(test_events, dim=0).cpu().numpy().astype(int)
    
    print(f"Test predictions shape: {test_predictions.shape}")
    print(f"Test durations shape: {test_durations.shape}")
    print(f"Test events shape: {test_events.shape}")

    test_evaluator.set_params(torch.tensor(test_predictions).to(device))
    test_evaluator.time=test_durations
    test_evaluator.event=test_events
        
    print("I: Test results with all pats")
    test_evaluator.compute_metrics(verbose=True)
        
