import sys

sys.path.append("../../")

import os

import glob

import json

import numpy as np

import pandas as pd

import torch

import warnings
warnings.filterwarnings("ignore")

import autocurve.survival.ode as ode

from autocurve.survival.eval import antolini_c, ibs_train_ipcw, nb25

import argparse

parser=argparse.ArgumentParser(prog='TwinTrajectoryOnly', description='This script contrasts two variants of the PET-only rate-map ODE against rm_pet on matched folds: rm_pet_traj (trained on the imaging trajectories only, no survival term) and rm_pet_re (random participant rates). Per (seed, fold) the difference in participant-level forecast MAE (tau, volume, amyloid), CDR 0.5 C-index and IBS with the Nadeau-Bengio test, the 80% coverage of the forecasts, the random-effect SD and the NACC forecast MAE', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-c', '--cohort', type=str, required=True, help='folder with regional_adni.pt', action='store')
parser.add_argument('-r', '--ref_cv', type=str, required=True, help='twin_cv output of rm_pet', action='store')
parser.add_argument('-rn', '--ref_nacc', type=str, required=True, help='twin_nacc output of rm_pet', action='store')
parser.add_argument('-t', '--traj_cv', type=str, required=True, help='twin_cv output of rm_pet_traj', action='store')
parser.add_argument('-tn', '--traj_nacc', type=str, required=True, help='twin_nacc output of rm_pet_traj', action='store')
parser.add_argument('-e', '--re_cv', type=str, required=True, help='twin_cv output of rm_pet_re', action='store')
parser.add_argument('-en', '--re_nacc', type=str, required=True, help='twin_nacc output of rm_pet_re', action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

P=torch.load(os.path.join(options.cohort, "regional_adni.pt"), weights_only=False)["patients"]
d, e=ode.durations(P)
st=np.array([p["stage"] for p in P])

def fold_metrics(path, s, k):
	if(not os.path.exists(path)):
		return None
	Z=np.load(path)
	tr, te=ode.folds(P, s)[k]
	m=st[te]==0.5
	F=np.load(path.replace("_curves.npz", "_forecast.npz"), allow_pickle=True)
	err=np.nanmean(np.abs(F["model"] - F["obs"]), 1)
	fc={f"mae_{mod}": float(pd.Series(err[F["mod"]==mod]).groupby(F["rid"][F["mod"]==mod]).mean().mean()) for mod in ["tau", "vol", "amy"]}
	ok=np.isfinite(Z["S"]).all()
	return dict(c05=antolini_c(Z["grid"], Z["S"][:, m], d[te][m], e[te][m]) if ok else np.nan,
		ibs05=ibs_train_ipcw(Z["grid"], Z["S"][:, m], d[te][m], e[te][m], d[tr], e[tr]) if ok else np.nan, **fc)

def nacc_mae(path):
	if(not os.path.exists(path)):
		return None
	F=pd.read_csv(path)
	return {f"mae_{mod}": float(g.groupby("id").model.mean().mean()) for mod, g in F.groupby("mod")}

out={}
for arm, cv, nacc in [("rm_pet_traj", options.traj_cv, options.traj_nacc), ("rm_pet_re", options.re_cv, options.re_nacc)]:
	rows=[]
	for s in range(1, 6):
		for k in range(5):
			a=fold_metrics(os.path.join(cv, f"s{s}_f{k}", f"{arm}_curves.npz"), s, k)
			r=fold_metrics(os.path.join(options.ref_cv, f"s{s}_f{k}", "rm_pet_curves.npz"), s, k)
			if(a and r):
				rows.append({**{q: a[q] - r[q] for q in a}, "s": s, "k": k})
	D=pd.DataFrame(rows)
	res={"folds": len(D)}
	for q in [c for c in D.columns if c not in ("s", "k")]:
		res[f"{arm}-rm_pet|{q}"]=dict(d=float(np.nanmean(D[q])), p=float(nb25(D[q].values)), arm_better=int(np.nansum(D[q]<0) if q!="c05" else np.nansum(D[q]>0)))
	cov=[json.load(open(f)) for f in glob.glob(os.path.join(cv, "s*_f*", f"{arm}_coverage.json"))]
	res["coverage_arm"]={k: float(np.mean([c[k] for c in cov])) for k in (cov[0] if cov else {})}
	if(arm=="rm_pet_re"):
		sd=[json.load(open(f)).get("re_sd") for f in glob.glob(os.path.join(cv, "s*_f*", f"{arm}_params.json"))]
		res["re_sd_mean"]=np.mean([x for x in sd if x], 0).round(4).tolist() if sd else None
	res["nacc_mae_arm"]=nacc_mae(os.path.join(nacc, f"{arm}_s1_forecast.csv"))
	res["nacc_mae_rm_pet"]=nacc_mae(os.path.join(options.ref_nacc, "rm_pet_s1_forecast.csv"))
	out[arm]=res
json.dump(out, open(os.path.join(options.save_path, "trajectory_only.json"), "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
