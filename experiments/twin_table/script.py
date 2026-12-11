import sys

sys.path.append("../../")

import os

import glob

import numpy as np

import pandas as pd

import torch

import warnings
warnings.filterwarnings("ignore")

import autocurve.survival.ode as ode

from autocurve.survival.eval import ibs_train_ipcw, antolini_c, interval_nll

import argparse

parser=argparse.ArgumentParser(prog='TwinTable', description='This script builds the main table: C-index, IBS and interval-censored NLL per arm for landmark CDR 0.5 and overall, ADNI cross-validation (mean +- SD over seeds of the fold means) and NACC (all-ADNI fit, participant bootstrap 95% CI), and adds the clinical reference Cox-CDR fitted on the same folds', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-c', '--cohort', type=str, required=True, help='folder with regional_adni.pt and regional_nacc.pt', action='store')
parser.add_argument('-cv', '--cv', type=str, required=True, help='output folder of experiments/twin_cv', action='store')
parser.add_argument('-n', '--nacc', type=str, required=True, help='output folder of experiments/twin_nacc', action='store')
parser.add_argument('-B', '--boot', type=int, default=1000, action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

NAMES={"cox_clin": "Cox-CDR", "cox_scalar": "Cox-PET_sc", "cox_regional": "Cox-PET_reg", "cox_regional_brainiac": "Cox-PET_reg+BrainIAC",
	"cox_regional_medsiglip": "Cox-PET_reg+MedSigLIP", "rm_pet": "ODE", "rm_pet_fb": "ODE+h(t)->tau", "rm_brainiac": "ODE+BrainIAC",
	"rm_medsiglip": "ODE+MedSigLIP", "rm_pet_slope": "ODE+slope", "rm_brainiac_slope": "ODE+slope+BrainIAC", "rm_medsiglip_slope": "ODE+slope+MedSigLIP"}

def safe(f, *a):
	try:
		return f(*a)
	except Exception:
		return np.nan

PA=torch.load(os.path.join(options.cohort, "regional_adni.pt"), weights_only=False)["patients"]
PN=torch.load(os.path.join(options.cohort, "regional_nacc.pt"), weights_only=False)["patients"]

#ADNI cross-validation
d, e=ode.durations(PA)
st=np.array([p["stage"] for p in PA])
L, R, E=np.array([p["L"] for p in PA]), np.array([p["R"] for p in PA]), np.array([p["event"] for p in PA])
Xc=np.stack([p["x_clin"] for p in PA])
rows=[]
for s in range(1, 6):
	for k in range(5):
		tr, te=ode.folds(PA, s)[k]
		fs=glob.glob(os.path.join(options.cv, f"s{s}_f{k}", "*_curves.npz"))
		if(not fs):
			continue
		grid=np.load(fs[0])["grid"]
		Xtr, Xte=ode.standardise(Xc[tr], Xc[te])
		Sc, _=ode.cox_curves(Xtr, d[tr], e[tr], Xte, grid, ode.CFG["cox_pen"])
		cur={"cox_clin": (Sc, False)}
		for f in fs:
			arm=os.path.basename(f)[:-len("_curves.npz")]
			Z=np.load(f)
			assert (Z["test"]==te).all()
			M=pd.read_csv(f.replace("_curves.npz", "_metrics.csv"))
			dv=bool(M.get("diverged", pd.Series([False])).fillna(False).astype(bool).iloc[0])
			cur[arm]=(None if dv or not np.isfinite(Z["S"]).all() else Z["S"], dv)
		for arm, (S, dv) in cur.items():
			for part, m in [("CDR 0.5", st[te]==0.5), ("all", np.ones(len(te), bool))]:
				r=dict(arm=arm, seed=s, fold=k, part=part, diverged=S is None)
				if(S is not None):
					idx=te[m]
					Sm=S[:, m]
					r.update(c=safe(antolini_c, grid, Sm, d[idx], e[idx]), ibs=safe(ibs_train_ipcw, grid, Sm, d[idx], e[idx], d[tr], e[tr]),
						nll=safe(interval_nll, grid, Sm, L[idx], R[idx], E[idx]) if arm.startswith("rm_") else np.nan)
				rows.append(r)
Rw=pd.DataFrame(rows)
A=Rw.groupby(["part", "arm", "seed"])[["c", "ibs", "nll"]].mean().groupby(["part", "arm"]).agg(["mean", "std"])
A.columns=["_".join(c) for c in A.columns]
A["folds"]=Rw[~Rw.diverged].groupby(["part", "arm"]).size()
A["diverged"]=Rw.groupby(["part", "arm"]).diverged.sum()
A=A.reset_index()
A.to_csv(os.path.join(options.save_path, "table_adni.csv"), index=False)

#NACC: all-ADNI fits, participant bootstrap (the same resamples for C and IBS)
dA, eA=ode.durations(PA)
dN, eN=ode.durations(PN)
stN=np.array([p["stage"] for p in PN])
LN, RN, EN=np.array([p["L"] for p in PN]), np.array([p["R"] for p in PN]), np.array([p["event"] for p in PN])
fs=glob.glob(os.path.join(options.nacc, "*_curves.npz"))
grid=np.load(fs[0])["grid"]
Xtr, Xte=ode.standardise(np.stack([p["x_clin"] for p in PA]), np.stack([p["x_clin"] for p in PN]))
cur={"cox_clin": ode.cox_curves(Xtr, dA, eA, Xte, grid, ode.CFG["cox_pen"])[0]}
for f in fs:
	arm=os.path.basename(f)[:-len("_s1_curves.npz")]
	Z=np.load(f)
	M=pd.read_csv(f.replace("_curves.npz", "_metrics.csv"))
	cur[arm]=None if bool(M.diverged.iloc[0]) or not np.isfinite(Z["S"]).all() else Z["S"]
rng=np.random.default_rng(0)
rows=[]
for part, m in [("CDR 0.5", stN==0.5), ("all", np.ones(len(PN), bool))]:
	idx0=np.where(m)[0]
	boots=[rng.choice(idx0, len(idx0)) for _ in range(options.boot)]
	for arm, S in cur.items():
		if(S is None):
			rows.append(dict(part=part, arm=arm, diverged=True))
			continue
		c=antolini_c(grid, S[:, idx0], dN[idx0], eN[idx0])
		bc=[safe(antolini_c, grid, S[:, ix], dN[ix], eN[ix]) for ix in boots]
		ib=[safe(ibs_train_ipcw, grid, S[:, ix], dN[ix], eN[ix], dN[ix], eN[ix]) for ix in boots]
		rows.append(dict(part=part, arm=arm, diverged=False, c=c, c_lo=float(np.nanpercentile(bc, 2.5)), c_hi=float(np.nanpercentile(bc, 97.5)),
			ibs=safe(ibs_train_ipcw, grid, S[:, idx0], dN[idx0], eN[idx0], dN[idx0], eN[idx0]), ibs_lo=float(np.nanpercentile(ib, 2.5)), ibs_hi=float(np.nanpercentile(ib, 97.5)),
			ibs_boot_failed=int(np.isnan(ib).sum()), nll=safe(interval_nll, grid, S[:, idx0], LN[idx0], RN[idx0], EN[idx0]) if arm.startswith("rm_") else np.nan))
N=pd.DataFrame(rows)
N.to_csv(os.path.join(options.save_path, "table_nacc.csv"), index=False)

for part in ["CDR 0.5", "all"]:
	print(f"\n== ADNI {part}")
	for _, r in A[A.part==part].iterrows():
		print("%-24s C %.3f +- %.3f  IBS %.4f +- %.4f  NLL %s  folds %s diverged %s" % (NAMES.get(r.arm, r.arm), r.c_mean, r.c_std, r.ibs_mean, r.ibs_std,
			"%.3f +- %.3f" % (r.nll_mean, r.nll_std) if np.isfinite(r.nll_mean) else "--", r.folds, int(r.diverged)))
	print(f"== NACC {part}")
	for _, r in N[N.part==part].iterrows():
		print("%-24s %s" % (NAMES.get(r.arm, r.arm), "diverged" if r.diverged else "C %.3f [%.3f, %.3f]  IBS %.4f [%.4f, %.4f]  NLL %s" % (r.c, r.c_lo, r.c_hi, r.ibs, r.ibs_lo, r.ibs_hi,
			"%.3f" % r.nll if np.isfinite(r.nll) else "--")))
