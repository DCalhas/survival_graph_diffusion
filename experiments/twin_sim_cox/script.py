import sys

sys.path.append("../../")

import os

import numpy as np

import pandas as pd

import torch

import warnings
warnings.filterwarnings("ignore")

import autocurve.survival.ode as ode

from autocurve.survival.eval import antolini_c, ibs_train_ipcw

import argparse

parser=argparse.ArgumentParser(prog='TwinSimCox', description='This script fits ridge Cox models on the regional state simulated by the fitted PET-only rate-map ODE instead of using the ODE hazard. ADNI: the fold model of one (seed, fold) simulates every participant from the landmark PET, the Cox is fitted on the training participants and evaluated on the test fold. NACC: the all-ADNI fit simulates ADNI (training) and NACC (test). Arms: cox_sim2 / cox_sim4 (simulated tau, amyloid and atrophy at 2 / 4 years), cox_reg_dsim4 (landmark regional PET + simulated 4-year change), cox_regional (landmark regional PET only, reference). C-index and IBS for CDR 0.5 and all, curves saved', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-c', '--cohort', type=str, required=True, help='folder with regional_adni.pt and regional_nacc.pt', action='store')
parser.add_argument('-D', '--data', type=str, default="adni", choices=["adni", "nacc"], help='adni: one CV fold, nacc: external validation', action='store')
parser.add_argument('-s', '--seed', type=int, default=1, action='store')
parser.add_argument('-f', '--fold', type=int, default=0, action='store')
parser.add_argument('-cv', '--cv', type=str, required=True, help='twin_cv output of rm_pet (s<seed>_f<fold>/rm_pet_model.pt)', action='store')
parser.add_argument('-n', '--nacc', type=str, required=True, help='twin_nacc output of rm_pet (rm_pet_s1_model.pt)', action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))

@torch.no_grad()
def sim_features(m, Pn, idx):
	R=m.R
	Y=ode.simulate(m, Pn, idx, np.zeros((len(Pn), 0), np.float32), np.array([0., 2., 4.]), method="rk4").numpy()
	x0, x2, x4=Y[0, :, :3 * R], Y[1, :, :3 * R], Y[2, :, :3 * R]
	return dict(sim2=x2, sim4=x4, d4=x4 - x0)

def fit_eval(Xtr, dtr, etr, Xte, dte, ete, st_te, grid, seed):
	Xtr, Xte=ode.standardise(Xtr, Xte)
	keep=Xtr.std(0)>1e-8#constant columns (e.g. atrophy at the landmark) break lifelines
	Xtr, Xte=Xtr[:, keep], Xte[:, keep]
	pen, _=ode.inner_ridge(Xtr, dtr, etr, seed)
	S, _=ode.cox_curves(Xtr, dtr, etr, Xte, grid, pen)
	out={}
	for part, mk in [("all", np.ones(len(dte), bool)), ("CDR 0.5", st_te==0.5)]:
		out[part]=dict(c=antolini_c(grid, S[:, mk], dte[mk], ete[mk]), ibs=ibs_train_ipcw(grid, S[:, mk], dte[mk], ete[mk], dtr, etr))
	return S, out, pen

DA=torch.load(os.path.join(options.cohort, "regional_adni.pt"), weights_only=False)
PA=DA["patients"]
if(options.data=="adni"):
	P=PA
	tr, te=ode.folds(P, options.seed)[options.fold]
	m, ck=ode.load_model(os.path.join(options.cv, f"s{options.seed}_f{options.fold}", "rm_pet_model.pt"), DA["W"], DA["nodes"])
	od=os.path.join(options.save_path, "adni", f"s{options.seed}_f{options.fold}")
	grid=ode.time_grid(P)
else:
	PN=torch.load(os.path.join(options.cohort, "regional_nacc.pt"), weights_only=False)["patients"]
	P=PA + PN
	tr, te=np.arange(len(PA)), np.arange(len(PA), len(P))
	m, ck=ode.load_model(os.path.join(options.nacc, "rm_pet_s1_model.pt"), DA["W"], DA["nodes"])
	od=os.path.join(options.save_path, "nacc")
	grid=ode.time_grid(PN)
d, e=ode.durations(P)
st=np.array([p["stage"] for p in P])
os.makedirs(od, exist_ok=True)

Pn=ode.transform(P, *ck["ref"])
F=sim_features(m, Pn, list(range(len(P))))
Xr=np.stack([np.r_[p["tau0"], p["amy0"]] for p in P])
arms={"cox_regional": Xr, "cox_sim2": F["sim2"], "cox_sim4": F["sim4"], "cox_reg_dsim4": np.c_[Xr, F["d4"]]}
rows=[]
for arm, X in arms.items():
	S, out, pen=fit_eval(X[tr], d[tr], e[tr], X[te], d[te], e[te], st[te], grid, options.seed)
	np.savez_compressed(os.path.join(od, f"{arm}_curves.npz"), grid=grid, test=te, S=S, stage=st[te])
	for part, v in out.items():
		rows.append(dict(arm=arm, seed=options.seed, fold=options.fold, part=part, ridge_pen=pen, **v))
	print(arm, " | ".join(f"{part} C {v['c']:.4f} IBS {v['ibs']:.4f}" for part, v in out.items()), "ridge", pen, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(od, "metrics.csv"), index=False)
