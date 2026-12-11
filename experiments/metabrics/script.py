	
import sys
sys.path.append("../..")

import numpy as np

import pandas as pd
import matplotlib.pyplot as plt

#DATASET_DIR="/shared/workspace/lui/AUTH_PERSONEL_ONLY_diferre/brca_metabric/"
DATASET_DIR="/ceph/hpc/data/s25r10-02-users/calhasd/frida_backup/AUTH_PERSONEL_ONLY_diferre/brca_metabric/"

import torchtuples as tt

import torch

from autocurve.survival.aft import ExponentialSurvivalEvaluator, WeibullSurvivalEvaluator, GeneralizedGammaSurvivalEvaluator
from autocurve.survival.aft import WeibullSurv, ExponentialSurv, GeneralizedGammaSurv

from autocurve.survival.cox import CoxSurv, CoxSurvivalEvaluator

from autocurve.clinical.models import ModelBuilds, BatchDataLoader

from autocurve.utils import build_event_censor_indices, SingleTransitionCoxBatchSampler

from autocurve.rna.datasets import metabrics

BaselineHazardModel=metabrics.BaselineHazardModel

import numpy as np

dataset="METABRICS"
model_name="generalized_gamma"
epochs=100
batch_size=8
min_batch_events=batch_size//2
hidden_dim=32
gamma=0.
device="cuda:0"
save=False
save_path="./"
path_name=dataset+"_"+model_name

if(model_name=="exponential"):
	survival_evaluator_cls=ExponentialSurvivalEvaluator
	model_wrapper_cls=ExponentialSurv
elif(model_name=="weibull"):
	survival_evaluator_cls=WeibullSurvivalEvaluator
	model_wrapper_cls=WeibullSurv
elif(model_name=="generalized_gamma"):
	survival_evaluator_cls=GeneralizedGammaSurvivalEvaluator
	model_wrapper_cls=GeneralizedGammaSurv
elif(model_name=="cox"):
	survival_evaluator_cls=CoxSurvivalEvaluator
	model_wrapper_cls=CoxSurv

test_evaluator=survival_evaluator_cls(None, None)

test_predictions, test_seq_len, test_durations, test_events=[], [], [], []
test_mean, test_std=[],[]

data=metabrics.get_metabrics(dataset_dir=DATASET_DIR)
data_gene_info=dict(zip(('gene_ind_matrix', 'gene_ids', 'gene_names', 'individuals', 'targets'), data))
cv_model=metabrics.CV_METABRIC(**data_gene_info)

for fold in range(cv_model.n_splits):
	
	scaler=cv_model.get_split_scaler(fold)



	train_dataset, val_dataset, test_dataset=[metabrics.DatasetMETABRIC(d, dataset_dir=DATASET_DIR, scaler=scaler, **data_gene_info) for d in cv_model.get_split(fold)]
	
	batch_sampler=SingleTransitionCoxBatchSampler(*build_event_censor_indices(BatchDataLoader(train_dataset, shuffle=False, batch_size=1)), steps_per_epoch=len(train_dataset)//batch_size, batch_size=batch_size, min_events=min_batch_events, recycle_events=False, seed=0)
	train_loader=BatchDataLoader(train_dataset,batch_sampler=batch_sampler,num_workers=2,pin_memory=True)
	val_loader=torch.utils.data.DataLoader(val_dataset, batch_size=val_dataset.__len__(), shuffle=False, num_workers=2, prefetch_factor=4)
	test_loader=torch.utils.data.DataLoader(test_dataset, batch_size=test_dataset.__len__(), shuffle=False, num_workers=2, prefetch_factor=4)
	
	if(dataset=="ADNI"):
		net=model_build_fn(n_features=6, input_dim=7, hidden_dim=hidden_dim, )
	elif(dataset=="PPMI"):
		net=model_build_fn(n_features=65, input_dim=8, hidden_dim=hidden_dim, )
	elif(dataset=="METABRICS"):
		net=BaselineHazardModel(2, in_dim=train_dataset[0].input_ids.shape[0], hidden_dim=128, classes=1)
		#net=MLP_METABRICS(in_dim=train_dataset[0].input_ids.shape[0], hidden_dim=128, classes=1)
	else:
		raise NotImplementedError

	net.to(device)

	model=model_wrapper_cls(net, optimizer=tt.optim.Adam, loss=None, gamma=gamma, window=0.5, scale=1, scale_target=0.2, )

	model.optimizer.set_lr(1e-4)#for adni 5e-4 for 0.5 to 1, 
	#model.optimizer.set_lr(1e-6)#for ppmi

	model.fit_dataloader(train_loader,epochs,None,verbose=True, val_dataloader=val_loader,)

	results=model._predict(test_loader)
	test_predictions+=results[0]
	test_seq_len+=results[1]
	test_durations+=results[2]
	test_events+=results[3]
	test_mean.append(model.log_mean)
	test_std.append(model.log_std)
	

with torch.no_grad():
	
	test_predictions=torch.concatenate(test_predictions, dim=0)
	
	test_durations=torch.concatenate(test_durations, dim=0).cpu().numpy()
	test_events=torch.concatenate(test_events, dim=0).cpu().numpy().astype(int)
	
	test_evaluator.set_params(test_predictions, )
	test_evaluator.time=test_durations
	test_evaluator.event=test_events
	
	test_mean=float(np.mean(test_mean))
	test_std=float(np.mean(test_std))
	test_evaluator.log_mean=test_mean
	test_evaluator.log_std=test_std
	
	print("I: Test results with all pats")
	test_evaluator.compute_metrics(verbose=True)
	
	surv_df, times=test_evaluator.compute_surv_df()
	
	import matplotlib.pyplot as plt

	mean_surv = surv_df.mean(axis=1)

	fig=plt.figure(figsize=(10,5))
	ax=fig.add_subplot(1,1,1,)
	ax.plot(times, mean_surv, linewidth=3)
	ax.plot(times, surv_df, linewidth=0.5)
	ax.set_xlabel("Time")
	ax.set_ylabel("Survival probability")
	ax.set_title("Average predicted survival curve")
	if(save):
		fig.savefig(save_path+"/"+path_name, format="pdf")