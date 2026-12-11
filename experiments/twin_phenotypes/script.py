import sys

sys.path.append("../../")

import os

import numpy as np

import pandas as pd

import torch

import warnings
warnings.filterwarnings("ignore")

import autocurve.survival.ode as ode

import argparse

parser=argparse.ArgumentParser(prog='TwinPhenotypes', description='This script extracts per-participant read-outs of the frozen rate-map ODE for genetic association: the landmark log-hazard, the simulated 2-year change in mean regional tau, amyloid and volume, the tau / amyloid / atrophy contributions to the log-hazard at 0 and 2 years and their 2-year cumulative contributions, all out of fold and averaged over the cross-validation seeds, plus the measured landmark meta-temporal tau and Centiloid', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-c', '--cohort', type=str, required=True, help='regional_adni.pt', action='store')
parser.add_argument('-cv', '--cv', type=str, required=True, help='twin_cv output with the rm_pet fits of all seeds and folds', action='store')
parser.add_argument('-H', '--horizon', type=float, default=2.0, action='store')
parser.add_argument('-m', '--method', type=str, default="dopri5", choices=["dopri5", "rk4"], action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
step=ode.CFG["step"]
DA=torch.load(options.cohort, weights_only=False)
PA=DA["patients"]
n=len(PA)
g=np.round(np.arange(0.0, options.horizon + step / 2, step) / step) * step
k0, k2=0, len(g) - 1

def contributions(m, c, a, u):
	"""Tau, amyloid and atrophy terms of the log-hazard, each with the other two channels set to zero."""
	z=torch.zeros_like(c)
	with torch.no_grad():
		return m.hazard_state(torch.stack([c, z, z], 1)).numpy().ravel(), m.hazard_state(torch.stack([z, a, z], 1)).numpy().ravel(), m.hazard_state(torch.stack([z, z, u], 1)).numpy().ravel()

acc={k: np.zeros(n) for k in ["logh0", "dtau", "dvol", "damy", "hztau0", "hzamy0", "hztau2", "hzamy2", "hzvol2", "cltau", "clamy", "clvol"]}
cnt=np.zeros(n)
for seed in range(1, 6):
	for fold in range(5):
		mf=os.path.join(options.cv, f"s{seed}_f{fold}", "rm_pet_model.pt")
		if(not os.path.exists(mf)):
			print(f"MISSING model s{seed}_f{fold}")
			continue
		tr, te=ode.folds(PA, seed)[fold]
		mdl, ck=ode.load_model(mf, DA["W"], DA["nodes"])
		R=mdl.R
		Pn=ode.transform(PA, *ck["ref"])
		c0=torch.tensor(np.stack([Pn[i]["tau0"] for i in te]), dtype=torch.float32)
		a0=torch.tensor(np.stack([Pn[i]["amy0"] for i in te]), dtype=torch.float32)
		with torch.no_grad():
			h=(mdl.head.bias + mdl.hazard_state(torch.stack([c0, a0, torch.zeros_like(c0)], 1))).numpy().ravel()
			Y=ode.simulate(mdl, Pn, te, np.zeros((n, 0), np.float32), g, method=options.method).detach().numpy()
		ht0, ha0, _=contributions(mdl, c0, a0, torch.zeros_like(c0))
		ht2, ha2, hu2=contributions(mdl, *[torch.tensor(Y[k2, :, j * R:(j + 1) * R], dtype=torch.float32) for j in range(3)])
		HT=np.zeros((len(g), len(te)))
		HA=np.zeros_like(HT)
		HU=np.zeros_like(HT)
		for ti in range(len(g)):
			HT[ti], HA[ti], HU[ti]=contributions(mdl, *[torch.tensor(Y[ti, :, j * R:(j + 1) * R], dtype=torch.float32) for j in range(3)])
		acc["logh0"][te]+=h
		acc["dtau"][te]+=(Y[k2, :, :R] - Y[k0, :, :R]).mean(1)
		acc["dvol"][te]+=(Y[k2, :, 2 * R:3 * R] - Y[k0, :, 2 * R:3 * R]).mean(1)
		acc["damy"][te]+=(Y[k2, :, R:2 * R] - Y[k0, :, R:2 * R]).mean(1)
		cnt[te]+=1
		acc["hztau0"][te]+=ht0
		acc["hzamy0"][te]+=ha0
		acc["hztau2"][te]+=ht2
		acc["hzamy2"][te]+=ha2
		acc["hzvol2"][te]+=hu2
		acc["cltau"][te]+=np.trapz(HT, g, axis=0)
		acc["clamy"][te]+=np.trapz(HA, g, axis=0)
		acc["clvol"][te]+=np.trapz(HU, g, axis=0)
ok=cnt>0
print(f"participants with out-of-fold values: {int(ok.sum())} of {n} (folds per participant: min {int(cnt[ok].min())}, max {int(cnt.max())})")
mean=lambda k: np.where(ok, acc[k] / np.maximum(cnt, 1), np.nan)
df=pd.DataFrame({"RID": [int(p["RID"]) for p in PA], "logh0_oof": mean("logh0"), "sim_dtau2y": mean("dtau"), "sim_dvol2y": mean("dvol"), "sim_damy2y": mean("damy"),
	"hz_tau0": mean("hztau0"), "hz_amy0": mean("hzamy0"), "hz_tau2y": mean("hztau2"), "hz_amy2y": mean("hzamy2"), "hz_vol2y": mean("hzvol2"),
	"cl_tau2y": mean("cltau"), "cl_amy2y": mean("clamy"), "cl_vol2y": mean("clvol"), "mt_tau0": [float(p["meta_temporal"]) for p in PA], "centiloid": [float(p["centiloid"]) for p in PA]})
df.to_csv(os.path.join(options.save_path, "twin_pheno_rid.tsv"), sep="\t", index=False)
