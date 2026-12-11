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

parser=argparse.ArgumentParser(prog='PlasmaCompartment', description='This script fits plasma pTau217, Ab42/40, NfL and GFAP as a dynamic compartment driven by the simulated brain state of the frozen rate-map ODE (one fit per cross-validation fold), and compares its held-out error with the training mean and with carrying the landmark value forward', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-c', '--cohort', type=str, required=True, help='regional_adni.pt', action='store')
parser.add_argument('-cv', '--cv', type=str, required=True, help='twin_cv output with the frozen rm_pet fits', action='store')
parser.add_argument('-p', '--plasma_csv', type=str, required=True, help='UPENN_PLASMA_FUJIREBIO_QUANTERIX.csv', action='store')
parser.add_argument('-U', '--ucb_tau', type=str, required=True, help='UCBERKELEY_TAU_6MM.csv.gz (landmark dates)', action='store')
parser.add_argument('-s', '--seed', type=int, default=1, action='store')
parser.add_argument('-T', '--tmax', type=float, default=8.0, action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
step=ode.CFG["step"]
DA=torch.load(options.cohort, weights_only=False)
PA=DA["patients"]
rids=np.array([int(p["RID"]) for p in PA])
V=multiomics.load_plasma(options.plasma_csv, options.ucb_tau, set(rids.tolist()), options.tmax)
print(f"cohort {len(PA)}, with plasma visits in window: {np.array([r in V for r in rids]).sum()}")
g=np.round(np.arange(0.0, options.tmax + step / 2, step) / step) * step
rows=[]
for fold in range(5):
	tr, te=ode.folds(PA, options.seed)[fold]
	mdl, ck=ode.load_model(os.path.join(options.cv, f"s{options.seed}_f{fold}", "rm_pet_model.pt"), DA["W"], DA["nodes"])
	Pn=ode.transform(PA, *ck["ref"])
	res=multiomics.fit_compartment(mdl, Pn, V, rids, tr, te, g)
	res["fold"]=fold
	rows.append(res)
	print("fold", fold, {k: round(v, 4) for k, v in res.items() if k!="fold"}, flush=True)
df=pd.DataFrame(rows)
df.to_csv(os.path.join(options.save_path, "plasma_cv.csv"), index=False)
print(df.drop(columns="fold").mean().round(4).to_string())
