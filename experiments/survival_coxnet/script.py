import sys

sys.path.append("/shared/home/david.calhas/ppmi_diferre/")

import sys

import os

import json

import pickle

import copy

import argparse

import socket

import anndata

import numpy as np

np.set_printoptions(threshold=np.inf)

import pandas as pd

import xgboost as xgb

from xgboost import XGBRegressor

from transformers import get_polynomial_decay_schedule_with_warmup

from sklearn.metrics import roc_auc_score

from pycox.evaluation import EvalSurv

from autocurve.rna import WGCNA

from autocurve.losses import MultiStateCoxLoss

import autocurve.utils as survival_utils

from autocurve.rna import get_topk_genes

from autocurve.stats import linregress

import autocurve.rna.datasets as datasets

from sklearn import set_config
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sksurv.datasets import load_breast_cancer
from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis
from sksurv.preprocessing import OneHotEncoder

from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.metrics import integrated_brier_score as IBS

from collections import defaultdict

parser = argparse.ArgumentParser(prog='ElasticCoxSurvival', description='This script runs the Elastic Cox survival regression', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-d', '--dataset', type=str, default="ADNI", choices=["ADNI", "PPMI"], action='store')

options=parser.parse_args()

dataset=options.dataset

frida=socket.gethostname()[:2]!="gn"
vega=socket.gethostname()[:2]=="gn"

if(frida):
	#pretrained_dir="/shared/home/david.calhas/ppmi_diferre/venv/lib/python3.11/site-packages/"+model_name.lower()
	ENV_DIR="/shared/home/david.calhas/ppmi_diferre/venv"
	DATASET_DIR="/shared/home/david.calhas/"+dataset.lower()
elif(vega):
	#pretrained_dir="/ceph/hpc/data/s25r10-02-users/calhasd/ppmi_diferre/venv/lib/python3.11/site-packages/"+model_name.lower()
	ENV_DIR="/ceph/hpc/data/s25r10-02-users/calhasd/ppmi_differe/venv"
	DATASET_DIR="/ceph/hpc/data/s25r10-02-users/calhasd/"+dataset.lower()
else:
	raise NotImplementedError

print("I: Running on vega="+str(vega)+" on frida="+str(frida))

dataset_class=getattr(datasets, dataset)

gene_ind_matrix, genes_ids, genes_names, individuals, targets=dataset_class.get_dataset(dataset_dir=DATASET_DIR)


def get_design_state(state, dataset_class, X, inds, dataset_dir="/shared/home/david.calhas/adni"):

	dataset_class=getattr(datasets, dataset)
	
	X=X.copy()
	inds=inds.copy()

	transitions=dataset_class.get_transitions(dataset_dir=dataset_dir)

	individuals_state=[]
	y_state=[]

	for ind in transitions:
		for t in transitions[ind]:
			if(t.orig==state):
				if(t.duration>=0.):
					y_state.append((t.orig!=t.dest, t.duration))
					individuals_state.append(ind)
					
	y_state=np.array(y_state, dtype=[("event", "?"), ("time", "i4")])
	individuals_state=np.array(individuals_state, dtype=individuals.dtype)

	valid=np.isin(inds, np.array(individuals_state, dtype=inds.dtype))
	inds=inds[valid]
	X=X[valid]

	valid=np.isin(individuals_state,inds, )
	y_state=y_state[valid]
	individuals_state=individuals_state[valid]

	y=np.empty((inds.shape[0],), dtype=y_state.dtype)
	for ind in inds:
		y[np.where(inds==ind)]=y_state[np.where(individuals_state==ind)]
		
	return X, y, inds


def cindex_scorer(estimator, X, y):
	risk = estimator.predict(X)
	cindex = concordance_index_censored(y["event"], y["time"], risk)[0]
	return cindex

def get_single_coxnet_coef(best_model):
	if hasattr(best_model, "named_steps"):
		cox = best_model.named_steps["cox"]
	else:
		cox = best_model   # assume it's CoxnetSurvivalAnalysis
	
	coef = cox.coef_

	coef = np.asarray(coef)
	if coef.ndim == 1:
		return coef
	
	if hasattr(cox, "alpha_") and cox.alpha_ is not None and hasattr(cox, "alphas_"):
		j = int(np.argmin(np.abs(cox.alphas_ - cox.alpha_)))
		return coef[:, j]

	return coef[:, -1]


outer_cv = KFold(n_splits=5, shuffle=True, random_state=42)
inner_cv = KFold(n_splits=5, shuffle=True, random_state=43)

l1_ratios = [0.1, 0.3, 0.5, 0.7, 0.9]
#alphas = np.logspace(-4, 1, 30)

param_grid = {"cox__l1_ratio": l1_ratios,"cox__n_alphas": [10], "cox__alpha_min_ratio": [0.01], "cox__fit_baseline_model": [True]}

pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),("scaler", StandardScaler(with_mean=True, with_std=True)),("cox", CoxnetSurvivalAnalysis())])

search = GridSearchCV(estimator=pipe,param_grid=param_grid,scoring=cindex_scorer,cv=inner_cv,n_jobs=1,error_score="raise",refit=True,return_train_score=False,verbose=3,)

outer_fold_results = []
best_params_per_fold = []

mask_genes_per_state = defaultdict(list)
coef_tables_per_state = defaultdict(list)
mask_genes_per_state = defaultdict(list)

for state in range(len(dataset_class.state.states) - 1):

	X, y, individuals_state = get_design_state(state, getattr(datasets, dataset), gene_ind_matrix, individuals, dataset_dir=DATASET_DIR)

	unique_inds=np.unique(individuals_state)

	if(not unique_inds.shape[0]>10):
		continue

	X = pd.DataFrame(X, columns=genes_names if dataset=="ADNI" else genes_ids)
	
	if not X.columns.is_unique:
		X = X.groupby(X.columns, axis=1).mean()

	ci_fold_scores = []
	ibs_fold_scores = []

	for fold, (tr_idx, te_idx) in enumerate(outer_cv.split(unique_inds), start=1):
		
		orig_genes = X.columns

		tr_idx=np.isin(individuals_state,unique_inds[tr_idx])
		te_idx=np.isin(individuals_state,unique_inds[te_idx])
		
		X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
		y_tr, y_te = y[tr_idx], y[te_idx]
		
		#filter genes
		log_var = np.log1p(X_tr.var(axis=0).to_numpy())
		mask = log_var > 0.5
		mask = pd.Series(mask, index=X_tr.columns)
		X_tr = X_tr.loc[:, mask]
		X_te = X_te.loc[:, mask]

		orig_idx=np.where(mask)[0]
		orig_genes=orig_genes[mask]
		mask_genes_per_state[state].append({"orig_idx": orig_idx,"orig_names": orig_genes})

		search.fit(X_tr, y_tr)

		best_model = search.best_estimator_
		
		#extract coefficients
		gene_names = X_tr.columns.to_numpy()
		coef_vec = get_single_coxnet_coef(best_model)
		coef_series = pd.Series(coef_vec, index=gene_names, name=f"state{state}_fold{fold}")
		coef_tables_per_state[state].append(coef_series)
		mask_genes_per_state[state].append(gene_names)
		
		risk_te = best_model.predict(X_te)
		
		cindex_te = concordance_index_censored(y_te["event"], y_te["time"], risk_te)[0]
		
		t_min = float(np.min(y_te["time"]))
		t_max = float(np.max(y_te["time"]))
		times = np.unique(y_tr["time"]).astype(float)
		times = times[(times >= t_min) & (times < t_max)]
		if times.shape[0] < 2:
			eps = 1e-8
			if t_max - t_min <= eps: ibs_te = np.nan
			else: times = np.linspace(t_min, np.nextafter(t_max, -np.inf), num=50)
		surv_funcs = best_model.predict_survival_function(X_te)
		pred_surv = np.row_stack([fn(times) for fn in surv_funcs])
		y_tr_sksurv = np.array(list(zip(y_tr["event"].astype(bool), y_tr["time"].astype(float))),dtype=[("event", bool), ("time", float)])
		y_te_sksurv = np.array(list(zip(y_te["event"].astype(bool), y_te["time"].astype(float))),dtype=[("event", bool), ("time", float)])
		try:
			ibs_te = IBS(y_tr_sksurv, y_te_sksurv, pred_surv, times)
		except:
			ibs_te=1.

		ci_fold_scores.append(cindex_te)
		ibs_fold_scores.append(ibs_te)

		best_params_per_fold.append({"state": state,"fold": fold,"best_params": search.best_params_,"inner_best_cindex": search.best_score_,"outer_cindex": cindex_te,})

	fold_results={"state": state,"outer_cindex_mean": float(np.mean(ci_fold_scores)),"outer_cindex_std": float(np.std(ci_fold_scores, ddof=1)) if len(ci_fold_scores) > 1 else 0.0, "outer_ibs_mean": float(np.mean(ibs_fold_scores)),"outer_ibs_std": float(np.std(ibs_fold_scores, ddof=1)) if len(ibs_fold_scores) > 1 else 0.0,}
	outer_fold_results.append(fold_results)
	print(fold_results)

	coef_df_union = pd.concat(coef_tables_per_state[state], axis=1).fillna(0.0)
	mean_coef_union = coef_df_union.mean(axis=1).sort_values(key=np.abs, ascending=False)
	common_genes = set(mask_genes_per_state[state][0])
	for g in mask_genes_per_state[state][1:]:
		common_genes &= set(g)

	common_genes = sorted(common_genes)
	if len(common_genes) > 0:
		coef_df_inter = coef_df_union.loc[common_genes]
		mean_coef_inter = coef_df_inter.mean(axis=1).sort_values(key=np.abs, ascending=False)
	else:
		mean_coef_inter = pd.Series(dtype=float)

	print(f"\nState {state}: genes passing filter per fold (min/median/max) = "
		f"{min(len(g) for g in mask_genes_per_state[state])}/"
		f"{int(np.median([len(g) for g in mask_genes_per_state[state]]))}/"
		f"{max(len(g) for g in mask_genes_per_state[state])}")
	
	for i, genes in enumerate(mask_genes_per_state[state], start=1):
		print(f" fold {i}: {len(genes)} genes")


	print(f"\nState {state}: Top 20 mean coefficients (UNION, missing=0)")
	print(mean_coef_union.head(20))

	print(f"\nState {state}: Top 20 mean coefficients (INTERSECTION)")
	print(mean_coef_inter.head(20) if len(mean_coef_inter) else "Intersection empty.")


df_outer = pd.DataFrame(outer_fold_results)
df_best = pd.DataFrame(best_params_per_fold)

print("Outer CV summary (per state):")
print(df_outer)

print("\nBest params per outer fold:")
print(df_best.head())