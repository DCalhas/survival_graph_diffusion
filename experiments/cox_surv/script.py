import sys

sys.path.append("../../")

import copy

import numpy as np

import pandas as pd

import random

import socket

import torch
torch.cuda.init()

import torchtuples as tt

import warnings
warnings.filterwarnings("ignore")

import autocurve.clinical.datasets as datasets

from autocurve.clinical.models import ClinicalModule

from autocurve.survival.aft import ExponentialSurvivalEvaluator, WeibullSurvivalEvaluator, GeneralizedGammaSurvivalEvaluator
from autocurve.survival.aft import WeibullSurv, ExponentialSurv, GeneralizedGammaSurv

from autocurve.survival.cox import CoxSurv, CoxSurvivalEvaluator, cox_make_surv_df, cox_breslow_baseline_hazard

from pycox.evaluation import EvalSurv

from autocurve.clinical.models import ModelBuilds, BatchDataLoader

from autocurve.utils import build_event_censor_indices, SingleTransitionCoxBatchSampler

import argparse

parser = argparse.ArgumentParser(prog='CoxNLL', description='This script runs the clinical models to predict Cox partial likelihood risks for neurodegenerative disease symptom progression, particularly we study PPMI 2 to 3 HY, ADNI 0.5 to 1 CDR, and ADNI 1 to 2 CDR', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-d', '--dataset', type=str, default="ADNI", choices=["ADNI", "PPMI"], action='store')
parser.add_argument('-L', '--loss', type=str, default="cox", choices=["exponential", "weibull", "generalized_gamma", "cox"], action='store')
parser.add_argument('-E', '--encoder', type=str, default="LSTM", choices=["LSTM"], action='store')
parser.add_argument('-T', '--i_transition', type=int, default=2, choices=[1,2,3,4], action='store')
parser.add_argument('-r', '--norm_reg', type=str, default="l1", choices=["l1", "l2"], action='store')
parser.add_argument('-sM', '--state_medication', type=str, default="ON", choices=["ON", "OFF"], action='store')
parser.add_argument('-sp', '--spectral_optim', default=False, action='store_true')
#parser.add_argument('-l', '--lr', type=float, default=1e-2, action='store')
parser.add_argument('-f', '--folds', type=int, default=5, action='store')
parser.add_argument('-e', '--epochs', type=int, default=100, action='store')
parser.add_argument('-b', '--batch_size', type=int, default=8, action='store')
parser.add_argument('-bE', '--min_batch_events', type=int, default=4, action='store')
parser.add_argument('-G', '--gamma', type=float, default=0.0, action='store')
parser.add_argument('-H', '--hidden_dim', type=int, default=8, action='store')
parser.add_argument('-g', '--device', type=str, default='cuda:0', action='store')
parser.add_argument('-S', '--save', default=False, action='store_true')
parser.add_argument('-SP', '--save_path', type=str, default=None, action='store')
parser.add_argument('-s', '--seed', type=int, default=2, action='store')

options=parser.parse_args()

dataset=options.dataset.upper()
model_name=options.loss
encoder=options.encoder
spectral_optim=options.spectral_optim
norm_reg=options.norm_reg
state_medication=options.state_medication
folds=options.folds
epochs=options.epochs
i_transition=options.i_transition
if(dataset=="ADNI"):
	temporal_norm=300
	assert i_transition in [1,2]
elif(dataset=="PPMI"):
	temporal_norm=100
	assert i_transition in [2,]
gamma=options.gamma
hidden_dim=options.hidden_dim
min_batch_events=options.min_batch_events
batch_size=options.batch_size
eval_batch_size=1
device=options.device
save=options.save
save_path=options.save_path
seed=options.seed

np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)

#torch.use_deterministic_algorithms(True)
#torch.backends.cudnn.deterministic=True
#torch.backends.cudnn.benchmark=False

path_name=dataset+"_"+model_name+"_"+encoder+"_"+str(i_transition)

frida=socket.gethostname()[:2]!="gn"
vega=socket.gethostname()[:2]=="gn"

if(frida):
	pretrained_dir="/shared/home/david.calhas/ppmi_diferre/venv/lib/python3.11/site-packages/"+model_name.lower()
	ENV_DIR="/shared/home/david.calhas/ppmi_diferre/venv"
	DATASET_DIR="/shared/home/david.calhas/"+dataset.lower()
elif(vega):
	pretrained_dir="/ceph/hpc/data/s25r10-02-users/calhasd/ppmi_diferre/venv/lib/python3.11/site-packages/"+model_name.lower()
	ENV_DIR="/ceph/hpc/data/s25r10-02-users/calhasd/ppmi_differe/venv"
	DATASET_DIR="/ceph/hpc/data/s25r10-02-users/calhasd/"+dataset.lower()
else:
	raise NotImplementedError

if(save_path is None):
	save_path=DATASET_DIR

print("I: Running on vega="+str(vega)+" on frida="+str(frida))

torch.backends.cuda.sdp_kernel(enable_flash=True,enable_math=False,enable_mem_efficient=False)

if(model_name=="exponential"):
	raise NotImplementedError
	survival_evaluator_cls=ExponentialSurvivalEvaluator
	model_build_fn=ModelBuilds.exponential
	model_wrapper_cls=ExponentialSurv
elif(model_name=="weibull"):
	raise NotImplementedError
	survival_evaluator_cls=WeibullSurvivalEvaluator
	model_build_fn=ModelBuilds.weibull
	model_wrapper_cls=WeibullSurv
elif(model_name=="generalized_gamma"):
	raise NotImplementedError
	survival_evaluator_cls=GeneralizedGammaSurvivalEvaluator
	model_build_fn=ModelBuilds.generalized_gamma
	model_wrapper_cls=GeneralizedGammaSurv
elif(model_name=="cox"):
	survival_evaluator_cls=CoxSurvivalEvaluator
	model_build_fn=ModelBuilds.cox
	model_wrapper_cls=CoxSurv

test_evaluator=survival_evaluator_cls(None, None)
test_evaluator_g1=survival_evaluator_cls(None, None)
test_evaluator_g5=survival_evaluator_cls(None, None)

test_surv_df, test_seq_len, test_durations, test_events=[], [], [], []
test_mean, test_std=[],[]

cv_class=ClinicalModule.cv_class
dataset_class=ClinicalModule.dataset_class

cv_model=cv_class(i_transition=i_transition, dataset_dir=DATASET_DIR, )

for fold in range(cv_model.n_splits):

	train_dataset, val_dataset, test_dataset=[dataset_class(d, i_transition=i_transition, dataset_dir=DATASET_DIR, individuals=cv_model.individuals, transitions=cv_model.transitions, file_name="data"+type(cv_model).__name__) for d in cv_model.get_split(fold)]
	
	#batch_sampler=SingleTransitionCoxBatchSampler(*build_event_censor_indices(BatchDataLoader(train_dataset, shuffle=False, batch_size=1)), batch_size=batch_size, min_events=min_batch_events, recycle_events=False, seed=0)
	#train_loader=BatchDataLoader(train_dataset,batch_sampler=batch_sampler,num_workers=2,pin_memory=True)
	train_eval_loader=torch.utils.data.DataLoader(train_dataset, batch_size=train_dataset.__len__(), shuffle=False, num_workers=2, prefetch_factor=4)
	train_loader=torch.utils.data.DataLoader(train_dataset, batch_size=train_dataset.__len__(), shuffle=False, num_workers=2, prefetch_factor=4)
	val_loader=torch.utils.data.DataLoader(val_dataset, batch_size=val_dataset.__len__(), shuffle=False, num_workers=2, prefetch_factor=4)
	test_loader=torch.utils.data.DataLoader(test_dataset, batch_size=test_dataset.__len__(), shuffle=False, num_workers=2, prefetch_factor=4)

	if(dataset=="ADNI"):
		net=model_build_fn(n_features=6, input_dim=7, hidden_dim=hidden_dim, )
	elif(dataset=="PPMI"):
		net=model_build_fn(n_features=65, input_dim=8, hidden_dim=hidden_dim, )
	else:
		raise NotImplementedError

	net.to(device)

	model=model_wrapper_cls(net, optimizer=tt.optim.Adam, loss=None, gamma=gamma, temporal_norm=temporal_norm)

	model.optimizer.set_lr(1e-3)#for adni 5e-4 for 0.5 to 1, 
	#model.optimizer.set_lr(1e-6)#for ppmi

	model.fit_dataloader(train_loader,epochs,None,verbose=True, val_dataloader=val_loader, temporal_norm=temporal_norm)

	with torch.no_grad():
		results=model._predict(test_loader)
		train_info=model._predict(train_eval_loader)

		base_times, base_cumhaz=cox_breslow_baseline_hazard(torch.concatenate(train_info[0], dim=0).cpu().numpy().reshape(-1), torch.concatenate(train_info[2], dim=0).cpu().numpy().reshape(-1), torch.concatenate(train_info[3], dim=0).cpu().numpy().reshape(-1))
		surv, times=cox_make_surv_df(torch.concatenate(results[0], dim=0).cpu().numpy().reshape(-1), base_times, base_cumhaz)
		test_surv_df.append(pd.DataFrame(surv, index=np.asarray(times)))
		test_seq_len+=results[1]
		test_durations+=results[2]
		test_events+=results[3]
		test_mean.append(model.log_mean)
		test_std.append(model.log_std)

global_times=np.unique(np.concatenate([df.index.to_numpy() for df in test_surv_df]))
aligned_surv=[]
for surv_df_fold in test_surv_df:
	aligned_surv.append(surv_df_fold
					.reindex(surv_df_fold.index.union(global_times))
					.sort_index()
					.ffill()
					.reindex(global_times)
					.fillna(1.))

pooled_surv_df=pd.concat(aligned_surv, axis=1)

with torch.no_grad():
	
	test_seq_len=torch.concatenate(test_seq_len, dim=0)
	
	g1=torch.where(test_seq_len>1)[0].cpu().numpy()
	g5=torch.where(test_seq_len>5)[0].cpu().numpy()
	
	test_durations=torch.concatenate(test_durations, dim=0).cpu().numpy()
	test_events=torch.concatenate(test_events, dim=0).cpu().numpy().astype(int)
	
	pooled_surv_df_g1=pooled_surv_df.iloc[:,g1]
	pooled_surv_df_g5=pooled_surv_df.iloc[:,g5]

	tau=min(df.index.max() for df in test_surv_df)
	metric_times=np.linspace(global_times.min()+1e-6, tau -1e-6, 1000)

	ev=EvalSurv(pooled_surv_df, durations=test_durations, events=test_events, censor_surv="km")
	ev_g1=EvalSurv(pooled_surv_df_g1, durations=test_durations[g1], events=test_events[g1], censor_surv="km")
	ev_g5=EvalSurv(pooled_surv_df_g5, durations=test_durations[g5], events=test_events[g5], censor_surv="km")

	print("I: Test results with all pats")
	print(f"CoxSurvivalEvaluator c-index={ev.concordance_td():.4f}, IBS={ev.integrated_brier_score(np.linspace(global_times.min()-1e-6, global_times.max()+1e-6, 100)):.4f}")
	print("I: Test results with all pats w. >1 visit")
	print(f"CoxSurvivalEvaluator c-index={ev_g1.concordance_td():.4f}, IBS={ev_g1.integrated_brier_score(np.linspace(global_times.min()-1e-6, global_times.max()+1e-6, 100)):.4f}")
	print("I: Test results with all pats w. >5 visit")
	print(f"CoxSurvivalEvaluator c-index={ev_g5.concordance_td():.4f}, IBS={ev_g5.integrated_brier_score(np.linspace(global_times.min()-1e-6, global_times.max()+1e-6, 100)):.4f}")

	import matplotlib.pyplot as plt

	mean_surv=pooled_surv_df.to_numpy().mean(axis=1)

	fig=plt.figure(figsize=(10,5))
	ax=fig.add_subplot(1,1,1,)
	ax.plot(global_times, mean_surv, linewidth=3)
	ax.plot(global_times, pooled_surv_df.to_numpy(), linewidth=0.5)
	ax.set_xlabel("Time")
	ax.set_ylabel("Survival probability")
	ax.set_title("Average predicted survival curve")
	if(save):
		fig.savefig(save_path+"/"+path_name, format="pdf")