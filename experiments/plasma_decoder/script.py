import sys

sys.path.append("../../")

import os

import numpy as np

import pandas as pd

import torch

import warnings
warnings.filterwarnings("ignore")

import autocurve.survival.ode as ode

import autocurve.multiomics as multiomics

import argparse

parser=argparse.ArgumentParser(prog='PlasmaDecoder', description='This script fits the plasma template decoder of the landmark regional tau and amyloid state, c(0) = b_tau softplus(F w_tau), a(0) = b_amy softplus(F w_amy) with F the 4 standardised analytes and an intercept, on the participants with landmark plasma of each cross-validation fold, and reports held-out R2 and the correlation of the decoded twin log-hazard with the PET twin', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-c', '--cohort', type=str, required=True, help='regional_adni.pt', action='store')
parser.add_argument('-cv', '--cv', type=str, required=True, help='twin_cv output with the frozen rm_pet fits', action='store')
parser.add_argument('-p', '--plasma_csv', type=str, required=True, action='store')
parser.add_argument('-U', '--ucb_tau', type=str, required=True, action='store')
parser.add_argument('-s', '--seed', type=int, default=1, action='store')
parser.add_argument('-e', '--epochs', type=int, default=2000, action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

seed=options.seed
DA=torch.load(options.cohort, weights_only=False)
PA=DA["patients"]
rids=np.array([int(p["RID"]) for p in PA])
V=multiomics.load_plasma(options.plasma_csv, options.ucb_tau, set(rids.tolist()))
rows=[]
for fold in range(5):
	tr, te=ode.folds(PA, seed)[fold]
	mdl, ck=ode.load_model(os.path.join(options.cv, f"s{seed}_f{fold}", "rm_pet_model.pt"), DA["W"], DA["nodes"])
	Pn=ode.transform(PA, *ck["ref"])
	def pack(idx, means=None, sds=None):
		Z, means, sds=multiomics.stand(V, [int(rids[i]) for i in idx], means, sds)
		keep, X=[], []
		for i in idx:
			rid=int(rids[i])
			if(rid not in Z):
				continue
			t, z, mk=Z[rid]
			pre=t<=0.25
			if(not pre.any()):
				continue
			j=np.argmax(t[pre])
			keep.append(i)
			X.append(z[pre][j] * mk[pre][j])
		c0=torch.tensor(np.stack([Pn[i]["tau0"] for i in keep]), dtype=torch.float32)
		a0=torch.tensor(np.stack([Pn[i]["amy0"] for i in keep]), dtype=torch.float32)
		return keep, torch.tensor(np.stack(X), dtype=torch.float32), c0, a0, means, sds
	ktr, Xtr, c0tr, a0tr, means, sds=pack(tr)
	kte, Xte, c0te, a0te, _, _=pack(te, means, sds)
	dec, (bt, ba)=multiomics.fit_template(Xtr, c0tr, a0tr, options.epochs)
	with torch.no_grad():
		ch, ah=dec(Xte)
		r2c=1 - ((ch - c0te) ** 2).sum() / ((c0te - c0te.mean(0)) ** 2).sum()
		r2a=1 - ((ah - a0te) ** 2).sum() / ((a0te - a0te.mean(0)) ** 2).sum()
		rho=float(np.corrcoef(multiomics.logh0(mdl, ch, ah), multiomics.logh0(mdl, c0te, a0te))[0, 1])
	res=dict(fold=fold, n_tr=len(ktr), n_te=len(kte), r2_tau=float(r2c), r2_amy=float(r2a), logh0_corr=rho)
	rows.append(res)
	print(res, flush=True)
	if(fold==0):
		np.save(os.path.join(options.save_path, "b_tau.npy"), bt.numpy())
		np.save(os.path.join(options.save_path, "b_amy.npy"), ba.numpy())
df=pd.DataFrame(rows)
df.to_csv(os.path.join(options.save_path, "init_cv.csv"), index=False)
print(df.mean(numeric_only=True).round(4).to_string())
