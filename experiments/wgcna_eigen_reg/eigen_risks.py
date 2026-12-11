import sys

import os

import json

import pickle

import copy

import argparse

import socket

import torch
torch.cuda.init()
import bitsandbytes as bnb

import anndata

import numpy as np

import xgboost as xgb

from xgboost import XGBRegressor

from transformers import get_polynomial_decay_schedule_with_warmup

from sklearn.metrics import roc_auc_score

from pycox.evaluation import EvalSurv

sys.path.append("../../")

from autocurve.rna import WGCNA

from autocurve.losses import MultiStateCoxLoss, neglog_normal_gamma_prior

import autocurve.utils as survival_utils

from autocurve.rna import get_topk_genes

from autocurve.stats import linregress

import autocurve.rna.datasets as datasets

from autocurve.rna.models import BatchDataLoader

parser = argparse.ArgumentParser(prog='EigenRisksTEDDY', description='This script runs the foundational models model to predict risk scores for neurodegenerative diseases', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-d', '--dataset', type=str, default="ADNI", choices=["ADNI", "PPMI"], action='store')
parser.add_argument('-m', '--model', type=str, default="TEDDY", choices=["TEDDY", "scFoundation", "Nicheformer", "Geneformer", "scGPT"], action='store')
parser.add_argument('-h5', '--write_dataset', default=False, action='store_true')
parser.add_argument('-S', '--save', type=bool, default=False, action='store')
parser.add_argument('-SD', '--save_dir', type=str, default=None, action='store')
parser.add_argument('-r', '--norm_reg', type=str, default="l1", choices=["l1", "l2"], action='store')
parser.add_argument('-sM', '--state_medication', type=str, default="ON", choices=["ON", "OFF"], action='store')
parser.add_argument('-fg', '--focal_gamma', type=float, default=2.0, action='store')
parser.add_argument('-sp', '--spectral_optim', default=False, action='store_true')
parser.add_argument('-mE', '--min_events', type=int, default=2, action='store')
parser.add_argument('-mT', '--min_transitions', type=int, default=1, action='store')
#parser.add_argument('-l', '--lr', type=float, default=1e-2, action='store')
parser.add_argument('-f', '--folds', type=int, default=5, action='store')
parser.add_argument('-e', '--epochs', type=int, default=100, action='store')
parser.add_argument('-b', '--batch_size', type=int, default=16, action='store')
parser.add_argument('-g', '--device', type=str, default='cuda:0', action='store')
#parser.add_argument('-I', '--name', type=str, default='retina', action='store')
#parser.add_argument('-dp', '--dataset_path', type=str, default='/media/generalstorage5/dacstorage/medmnist/', action='store')
#parser.add_argument('-m', '--gpu_memory', type=int, default=10000, action='store')
#parser.add_argument('-n', '--noise', type=float, default=0.5, action='store')
#parser.add_argument('-t', '--tau', type=float, default=1e0, action='store')
#parser.add_argument('-T', '--iterations', type=int, default=5, action='store')
#parser.add_argument('-Da', '--fractional_alpha', type=float, default=1.5, action='store')
#parser.add_argument('-cH', '--ablation_compute_entropy', default=False, action='store')
#parser.add_argument('-cE', '--ablation_compute_error', default=False, action='store')
#parser.add_argument('-r', '--recurrency', default=None, choices=["som", "crf", "hopfield", "energy", "neumann", "deq", "cornet", "crbp"], action='store')
#parser.add_argument('-f', '--frontend', default="resnet", choices=["resnet", "evnet"], action='store')
#parser.add_argument('-D', '--data_type', default="default", choices=["default", "stylized"], action='store')
#parser.add_argument('-s', '--seed', type=int, default=2, action='store')

options=parser.parse_args()

dataset=options.dataset.upper()
model_name=options.model
state_medication=options.state_medication
norm_reg=options.norm_reg
spectral_optim=options.spectral_optim
folds=options.folds
epochs=options.epochs
batch_size=options.batch_size
min_transitions=options.min_transitions
min_events=options.min_events
eval_batch_size=batch_size
device=options.device
write_dataset=options.write_dataset
save=options.save
save_dir=options.save_dir

if(model_name=="TEDDY"):
	from autocurve.rna.models import TEDDYModule as model_module
elif(model_name=="scFoundation"):
	from autocurve.rna.models import scFoundationModule as model_module
elif(model_name=="Nicheformer"):
	from autocurve.rna.models import NicheformerModule as model_module
elif(model_name=="Geneformer"):
	from autocurve.rna.models import GeneformerModule as model_module
elif(model_name=="scGPT"):
	from autocurve.rna.models import scGPTModule as model_module
else:
	raise NotImplementedError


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

if(save_dir is None):
	save_dir=DATASET_DIR

print("I: Running on vega="+str(vega)+" on frida="+str(frida))

torch.backends.cuda.sdp_kernel(enable_flash=True,enable_math=False,enable_mem_efficient=False)

CV_ModelClass=model_module.cv_class
ModelClass=model_module.model
DatasetClass=model_module.dataset_class

dataset_class=getattr(datasets, dataset)

gene_ind_matrix, genes_ids, genes_names, individuals, targets=dataset_class.get_dataset(dataset_dir=DATASET_DIR)

train_layers=np.arange(0,12,1)
rank=3

pred_test_embs=[]
pred_test_targets=[]
true_test_targets=[]
pred_xgboost_test=[]
shap_xgboost_test=[]

cv_results = {"xgb_models": [], "integrated_gradients": [], "integrated_genes": [], "wgcna_eigen_risk_analysis": [],"metrics": [],"risk_test": [],"baseline": [],"surv_df": [],"shap": [], "high_risk_expression": [], "high_risk_genes": [], "low_risk_expression": [], "low_risk_genes": [], "all_risk_expression": [], "all_risk_genes": []}

cv_model=CV_ModelClass(dataset_dir=DATASET_DIR, pretrained_dir=pretrained_dir, state=state_medication)

for fold in range(cv_model.n_splits):
	model=ModelClass.build(n_classes=len(dataset_class.state.states)-1, pretrained_dir=pretrained_dir)

	cv_model.create_h5(model=model, force=write_dataset and fold==0, file_name="data"+type(cv_model).__name__)
	
	train_dataset, val_dataset, test_dataset=[DatasetClass(d, dataset_dir=DATASET_DIR, individuals=cv_model.individuals, transitions=cv_model.transitions, file_name="data"+type(cv_model).__name__) for d in cv_model.get_split(fold)]

	batch_sampler=survival_utils.MultiTransitionCoxBatchSampler(*survival_utils.build_transition_pools(BatchDataLoader(train_dataset, shuffle=False, batch_size=1)), batch_size=batch_size, min_events=min_events, min_transitions=min_transitions, drop_last=True,seed=0)
	train_loader=BatchDataLoader(train_dataset,batch_sampler=batch_sampler,num_workers=2,pin_memory=True)
	#train_loader=BatchDataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=2, prefetch_factor=4)
	eval_train_loader=BatchDataLoader(train_dataset, batch_size=eval_batch_size, shuffle=False, num_workers=2, prefetch_factor=4)
	val_loader=BatchDataLoader(val_dataset, batch_size=eval_batch_size, shuffle=False, num_workers=2, prefetch_factor=4)
	test_loader=BatchDataLoader(test_dataset, batch_size=eval_batch_size, shuffle=False, num_workers=2, prefetch_factor=4)
	
	if(spectral_optim):
		for module_path, module in model.named_modules():
			if isinstance(module, torch.nn.Linear):
				register_parametrization(module, "weight", module.weight)
				
	trainable_params=model._trainable_params

	decay = set()
	no_decay = set()
	for name, param in trainable_params:
		if "bias" in name or "bn" in name or "Norm" in name:
			no_decay.add(name)
		else:
			decay.add(name)
	param_groups=[{"params": [p for n, p in trainable_params if n in decay], "weight_decay": 0.0},{"params": [p for n, p in trainable_params if n in no_decay], "weight_decay": 0.0},]
	
	loss_fn=MultiStateCoxLoss(gamma=2.)
	
	optimizer=torch.optim.AdamW(param_groups, lr=1e-4)
	
	model.to(device)

	best_epoch=-1
	best_metric = float("-inf")#np.inf#-1
	best_model=None

	train_history=[]
	val_history=[]
	for epoch in range(epochs):
		
		model.train()
		
		epoch_loss=0
		
		for i, batch in enumerate(train_loader):

			durations=batch.durations
			censoring=batch.censoring

			durations=durations.to(device=device,)
			censoring=censoring.to(device=device,)

			optimizer.zero_grad()

			loss=loss_fn(model(batch), durations, censoring)
			(loss+neglog_normal_gamma_prior(model._parameters_concatenated, model.raw_log_lambda, normfunc=norm_reg)).backward()
			#loss.backward()
			
			optimizer.step()

			epoch_loss += loss.item()
	
			print("Loss "+"{0:.4f}".format(loss.item())+" on instance "+str(i*batch_size)+"/"+str(train_loader.dataset.__len__())+" "+str(model._parameters_concatenated.sum()), end="\r")
	
		print("Epoch "+str(epoch+1)+" with loss "+"{0:.4f}".format(epoch_loss/(i+1)), end="\n")

		train_history.append(epoch_loss/(i+1))
		
		model.eval()
		with torch.no_grad():
			train_evaluator=survival_utils.SurvivalEvaluator(model, eval_train_loader)
			val_evaluator=survival_utils.SurvivalEvaluator(model, val_loader)
			val_metric=val_evaluator(verbose=False, return_weighted=True)[:,0].sum().item()
			if(val_metric>best_metric):
				val_evaluator(verbose=True)
				best_epoch=epoch
				best_metric=val_metric
				best_model=copy.deepcopy(model)
				print("best model with:", best_metric)
			
			val_history.append(val_metric)
		

	#integrated explanations
	explanations=[]
	explained_genes=[]
	with torch.autocast(device_type='cuda', dtype=torch.float16):
		for transition in range(len(dataset_class.state.states)-1):
			exp=[]
			exp_genes=[]
			for i, batch in enumerate(test_loader):
				e, eg=best_model.explain_embeddings(batch, transition, vocab=cv_model.vocab_list, verbose=True)
				exp.append(e.detach().cpu().numpy())
				exp_genes.append(eg)
			explanations.append(np.concatenate(exp, axis=0))
			explained_genes.append(np.concatenate(exp_genes, axis=0))
	print("Explained successfully for all transitions.")

	test_evaluator=survival_utils.SurvivalEvaluator(best_model, test_loader)
	
	with torch.autocast(device_type='cuda', dtype=torch.float32):
		with torch.no_grad(): train_risks=np.concatenate([best_model(batch).cpu().numpy() for i, batch in enumerate(eval_train_loader)], axis=0)
		with torch.no_grad(): test_risks=np.concatenate([best_model(batch).cpu().numpy() for i, batch in enumerate(test_loader)], axis=0)
	train_durations,train_events=survival_utils.collect_survival_targets(eval_train_loader)
	test_durations,test_events=survival_utils.collect_survival_targets(test_loader)

	X_train=gene_ind_matrix[train_dataset.indices]
	X_test=gene_ind_matrix[test_dataset.indices]
	wgcna=WGCNA(X_train, genes_ids, genes_names, cv_model.vocab_list)
	wgcna.fit(X_train, genes_ids=genes_ids, genes_names=genes_names)
	X_train_eigenwgcna=wgcna.transform(X_train, genes_ids)
	X_test_eigenwgcna=wgcna.transform(X_test, genes_ids)
	wgcna_eigen_analysis={}
	for eigen in range(X_train_eigenwgcna.shape[1]):
		for t in range(train_risks.shape[1]):
			wgcna_eigen_analysis["e"+str(eigen)+"_t"+str(t)]=linregress(X_train_eigenwgcna[:, eigen], train_risks[:, t], X_test_eigenwgcna[:, eigen], test_risks[:,t], wgcna)
	
	risk_test_all={}
	baseline_all={}
	surv_df_all={}
	metrics_test={}
	high_risk_expression_test_all={}
	high_risk_genes_test_all={}
	low_risk_expression_test_all={}
	low_risk_genes_test_all={}
	all_risk_expression_test_all={}
	all_risk_genes_test_all={}

	for t in range(len(dataset_class.state.states)-1):
	
		print(f"Transition {t}", end=":")
	
		train_time=train_durations[:, t]
		train_event=train_events[:, t]
		test_time=test_durations[:, t]
		test_event=test_events[:, t]
		train_mask=train_time != -1
		test_mask=test_time  != -1
	
		y_train_time=train_time[train_mask]
		y_train_event=train_event[train_mask]
		y_test_time=test_time[test_mask]
		y_test_event=test_event[test_mask]
		
		if np.sum(y_test_event) < 2:
			print("Too few events, skipping transition", t)
			continue
		
		base_times, base_cumhaz=survival_utils.breslow_baseline_hazard(train_risks[:, t][train_mask],y_train_time,y_train_event)
		surv_df=survival_utils.make_surv_df(test_risks[:, t][test_mask],base_times,base_cumhaz)

		risk_test_all[t]={"risk": test_risks[:, t][test_mask], "time": y_test_time, "event": y_test_event}
		baseline_all[t] = {"base_times": base_times, "base_cumhaz": base_cumhaz}
		surv_df_all[t]=surv_df
		try:
			ev=EvalSurv(surv_df,durations=y_test_time,events=y_test_event,censor_surv="km")
			
			c_td=ev.concordance_td()
			ibs=ev.integrated_brier_score(np.linspace(base_times.min(), base_times.max(), 100))

			metrics_test[t]={"c_td": c_td,"ibs": ibs}
		
			print(f"C-td: {c_td:.4f} | IBS: {ibs:.4f}")
		except Exception as e:
			continue

		#identify risk sets
		q_low, q_high=np.quantile(test_risks[:, t][test_mask], [0.25, 0.75])
		
		low_set=np.argwhere(test_risks[:, t][test_mask]<=q_low)
		high_set=np.argwhere(test_risks[:, t][test_mask]>=q_high)

		test_loader_topgenes=BatchDataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2, prefetch_factor=4)
		
		topgenes_low=[]
		topexpression_low=[]
		for i, batch in enumerate(test_loader_topgenes):
			if(i in low_set):
				top=get_topk_genes(best_model, batch, cv_model.vocab_list, )
				topgenes_low.append(top[0])
				topexpression_low.append(top[1])
		topgenes_low=np.concatenate(topgenes_low, axis=0)
		topexpression_low=np.concatenate(topexpression_low, axis=0)
		
		topgenes_high=[]
		topexpression_high=[]
		for i, batch in enumerate(test_loader_topgenes):
			if(i in high_set):
				top=get_topk_genes(best_model, (batch), cv_model.vocab_list, )
				topgenes_high.append(top[0])
				topexpression_high.append(top[1])
		topgenes_high=np.concatenate(topgenes_high, axis=0)
		topexpression_high=np.concatenate(topexpression_high, axis=0)

		topgenes=[]
		topexpression=[]
		for i, batch in enumerate(test_loader_topgenes):
			top=get_topk_genes(best_model, (batch), cv_model.vocab_list, )
			topgenes.append(top[0])
			topexpression.append(top[1])
		topgenes=np.concatenate(topgenes, axis=0)
		topexpression=np.concatenate(topexpression, axis=0)

		all_risk_expression_test_all[t]=topexpression
		all_risk_genes_test_all[t]=topgenes
		high_risk_expression_test_all[t]=topexpression_high
		high_risk_genes_test_all[t]=topgenes_high
		low_risk_expression_test_all[t]=topexpression_low
		low_risk_genes_test_all[t]=topgenes_low
				
	cv_results["metrics"].append(metrics_test)
	cv_results["risk_test"].append(risk_test_all)
	cv_results["baseline"].append(baseline_all)
	cv_results["surv_df"].append(surv_df_all)
	cv_results["high_risk_expression"].append(high_risk_expression_test_all)
	cv_results["high_risk_genes"].append(high_risk_genes_test_all)
	cv_results["low_risk_expression"].append(low_risk_expression_test_all)
	cv_results["low_risk_genes"].append(low_risk_genes_test_all)
	cv_results["all_risk_expression"].append(all_risk_expression_test_all)
	cv_results["all_risk_genes"].append(all_risk_genes_test_all)
	cv_results["wgcna_eigen_risk_analysis"].append(wgcna_eigen_analysis)
	cv_results["integrated_gradients"].append(explanations)
	cv_results["integrated_genes"].append(explained_genes)

	#evaluate on test set	
	_pred_test_embs=np.empty((len(test_loader.dataset), model.hidden_size))
	with torch.no_grad():
		for i, batch in enumerate(test_loader):
			_pred_test_embs[i*eval_batch_size:i*eval_batch_size+eval_batch_size,:]=best_model.encode(batch).cpu().numpy()
		pred_test_embs+=[_pred_test_embs]
	
mean_c_td={}
std_c_td={}
mean_ibs={}
std_ibs={}
for t in range(len(dataset_class.state.states) - 1):
	vals = [cv_results["metrics"][f][t]["c_td"] for f in range(folds) if t in cv_results["metrics"][f]]
	mean_c_td[t] = np.mean(vals)
	std_c_td[t] = np.std(vals)

	vals = [cv_results["metrics"][f][t]["ibs"] for f in range(folds) if t in cv_results["metrics"][f]]
	mean_ibs[t] = np.mean(vals)
	std_ibs[t] = np.std(vals)
print("Mean CItd:", mean_c_td, "std CItd:", std_c_td)
print("Mean IBS:", mean_ibs, "std IBS:", std_ibs)

pred_test_embs=np.concatenate(pred_test_embs, axis=0)

if(save):
	np.save(save_dir+"/"+type(model).__name__+"_pred.npy", np.array(pred_test_targets))
	np.save(save_dir+"/"+type(model).__name__+"_true.npy", np.array(true_test_targets))
	np.save(save_dir+"/"+type(model).__name__+"_embs.npy", np.array(pred_test_embs))

	with open(save_dir+"/"+type(model).__name__+"_cv_survival.pkl", "wb") as f:
		pickle.dump(cv_results, f)