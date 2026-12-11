from scipy._lib._bunch import _make_tuple_bunch

#need to update this to the correct one for clinical. this comes from the rna that was done first in the project
BatchRepresentation=_make_tuple_bunch('BatchRepresentation', ['input_ids', 'latent', 'values', 'attention_mask', 'targets', 'durations', 'censoring'],)

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split, KFold
from sklearn.compose import ColumnTransformer, make_column_selector as selector
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from scipy import sparse

import pandas as pd

import random

import torch

def get_scaler(X):
	if not isinstance(X, pd.DataFrame):
		X=pd.DataFrame(X)

	num_pipe = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),("scale", StandardScaler()),])

	cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),("onehot", OneHotEncoder(handle_unknown="ignore",sparse_output=False,min_frequency=10,)),])

	scaler = ColumnTransformer([("num", num_pipe, selector(dtype_include=["number"])),("cat", cat_pipe, selector(dtype_exclude=["number"])),])

	return scaler.fit(X)


class DatasetSUPPORT():
	
	def __init__(self, indices=None, scaler=None):
		
		self.dataset=fetch_ucirepo(id=880)
		
		self.times = self.dataset.data.original['d.time']
		self.events = self.dataset.data.targets['death']
		
		self.X = self.dataset.data.features.copy()
		
		full = self.dataset.data.original
		self.times = full["d.time"].astype(float)
		self.events = full["death"].astype(bool)
		
		shortcut_cols = [c for c in ["surv2m", "surv6m", "prg2m", "prg6m"] if c in self.X.columns]
		self.X = self.X.drop(columns=shortcut_cols)
		
		support_fill = {"alb": 3.5,"pafi": 333.3,"bili": 1.01,"crea": 1.01,"bun": 6.51,"wblc": 9.0,"urine": 2502.0,}
		
		for col, val in support_fill.items():
			if col in self.X.columns:
				self.X[col] = self.X[col].fillna(val)
				
		if(scaler is not None):
			self.X=scaler.transform(self.X)
				
		if sparse.issparse(self.X):
			self.X = self.X.toarray()
		elif hasattr(self.X, "to_numpy"):
			self.X = self.X.to_numpy()
		else:
			self.X = np.asarray(self.X)
		
		if(indices is not None):
			self.X, self.times, self.events=self.X[indices], self.times[indices], self.events[indices]
		
		self.X=np.asarray(self.X)
	
	def __len__(self,):
		return self.X.shape[0]
	
	def __getitem__(self,idx):
		
		return BatchRepresentation(torch.tensor(self.X[idx]).float(), torch.tensor(0), torch.tensor(0), torch.tensor(0), torch.tensor(0), torch.tensor(self.times[idx]).long(), torch.tensor(self.events[idx]).bool())
	
	
class CV_SUPPORT():
	
	def __init__(self, folds=5,):
		
		self.dataset=DatasetSUPPORT(indices=None)
		
		self.individuals=np.array(list(np.arange(0, self.dataset.X.shape[0], 1)))
		
		self.unique_individuals=np.unique(self.individuals)
		
		random.shuffle(self.unique_individuals)

		self.event_inds=[]
		self.censored_inds=[]
		
		for ind in self.unique_individuals:
			if(ind in self.individuals):
				if(self.dataset.events[ind]):
					self.event_inds+=[ind]
				else:
					self.censored_inds+=[ind]

		self.event_idx=[]
		self.censored_idx=[]
		
		self.event_splits=[]
		self.censored_splits=[]
		
		self.event_idx=self.unique_individuals[np.argwhere(np.isin(self.unique_individuals, np.array(self.event_inds), ))]
		self.censored_idx=self.unique_individuals[np.argwhere(np.isin(self.unique_individuals, np.array(self.censored_inds), ))]
	
		self.event_idx=np.random.permutation(self.event_idx)
		self.censored_idx=np.random.permutation(self.censored_idx)
		
		self.n_splits=folds

		self.kfold=KFold(n_splits=self.n_splits)

		if(len(self.event_idx)>=self.n_splits): self.event_splits=list(self.kfold.split(self.event_idx))
		if(len(self.censored_idx)>=self.n_splits):  self.censored_splits=list(self.kfold.split(self.censored_idx))
				
		self.train_dataset=None
		self.test_dataset=None
		
	def get_split_scaler(self, i):
		train_dataset,_,_=self.get_split(i)
		
		X = self.dataset.X
		
		return get_scaler(X[train_dataset])
		
	
	def get_split(self, i, model=None):
		assert i < self.n_splits

		train_idx=[]
		val_idx=[]
		test_idx=[]

		#events			
		split_idx=self.event_splits[i]
		_train_idx=self.event_idx[split_idx[0]]
		_test_idx=self.event_idx[split_idx[1]]
		split=int(0.8*len(_train_idx))
		_val_idx=_train_idx[split:]
		_train_idx=_train_idx[:split]
		train_idx+=[np.argwhere(np.isin(self.individuals,self.unique_individuals[_train_idx])).reshape(-1)]
		val_idx+=[np.argwhere(np.isin(self.individuals,self.unique_individuals[_val_idx])).reshape(-1)]
		test_idx+=[np.argwhere(np.isin(self.individuals,self.unique_individuals[_test_idx])).reshape(-1)]

		
		split_idx=self.censored_splits[i]
		_train_idx=self.censored_idx[split_idx[0]]
		_test_idx=self.censored_idx[split_idx[1]]
		split=int(0.8*len(_train_idx))
		_val_idx=_train_idx[split:]
		_train_idx=_train_idx[:split]
		train_idx+=[np.argwhere(np.isin(self.individuals,self.unique_individuals[_train_idx])).reshape(-1)]
		val_idx+=[np.argwhere(np.isin(self.individuals,self.unique_individuals[_val_idx])).reshape(-1)]
		test_idx+=[np.argwhere(np.isin(self.individuals,self.unique_individuals[_test_idx])).reshape(-1)]
	
		return np.concatenate(train_idx, axis=0), np.concatenate(val_idx, axis=0), np.concatenate(test_idx, axis=0)