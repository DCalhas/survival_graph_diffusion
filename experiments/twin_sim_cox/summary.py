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

from autocurve.survival.eval import antolini_c, nb25

import argparse

parser=argparse.ArgumentParser(prog='TwinSimCoxSummary', description='This script summarises the Cox models on the simulated state: C-index and IBS per arm (CDR 0.5 and all, mean and SD over seeds), matched-fold contrasts against cox_regional and against the ODE hazard of rm_pet (ADNI, Nadeau-Bengio test), NACC CDR 0.5 point estimates with participant-bootstrap 95% CI', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-c', '--cohort', type=str, required=True, help='folder with regional_adni.pt and regional_nacc.pt', action='store')
parser.add_argument('-S', '--sim', type=str, required=True, help='output folder of script.py (adni/s<seed>_f<fold>, nacc)', action='store')
parser.add_argument('-cv', '--cv', type=str, required=True, help='twin_cv output of rm_pet (ODE hazard reference)', action='store')
parser.add_argument('-n', '--nacc', type=str, required=True, help='twin_nacc output of rm_pet (ODE hazard reference)', action='store')
parser.add_argument('-B', '--boot', type=int, default=1000, action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

ARMS, REFS=["cox_sim2", "cox_sim4", "cox_reg_dsim4"], ["cox_regional", "ode_hazard"]

M=pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(options.sim, "adni", "s*_f*", "metrics.csv"))])
P=torch.load(os.path.join(options.cohort, "regional_adni.pt"), weights_only=False)["patients"]
d, e=ode.durations(P)
st=np.array([p["stage"] for p in P])
ref=[]
for s in range(1, 6):
	for k in range(5):
		f=os.path.join(options.cv, f"s{s}_f{k}", "rm_pet_curves.npz")
		if(os.path.exists(f)):
			Z=np.load(f)
			te=Z["test"]
			for part, mk in [("all", np.ones(len(te), bool)), ("CDR 0.5", st[te]==0.5)]:
				ref.append(dict(arm="ode_hazard", seed=s, fold=k, part=part, c=antolini_c(Z["grid"], Z["S"][:, mk], d[te][mk], e[te][mk])))
A=pd.concat([M, pd.DataFrame(ref)])
T=A.groupby(["part", "arm", "seed"])[["c", "ibs"]].mean().groupby(["part", "arm"]).agg(["mean", "std"]).round(4)
T.columns=["_".join(c) for c in T.columns]
out={"adni": {"table": {"|".join(k): v for k, v in T.to_dict("index").items()}, "vs": {}}}
for part in ["CDR 0.5", "all"]:
	W=A[A.part==part].pivot_table(index=["seed", "fold"], columns="arm", values="c")
	for a_ in ARMS:
		for b_ in REFS:
			if(a_ in W and b_ in W):
				dd=(W[a_] - W[b_]).values
				out["adni"]["vs"][f"{part}|{a_}-{b_}"]=dict(d=float(np.nanmean(dd)), p=float(nb25(dd)), better=int(np.nansum(dd>0)), folds=int(np.isfinite(dd).sum()))
print(T.to_string(), flush=True)

#NACC, landmark CDR 0.5
PN=torch.load(os.path.join(options.cohort, "regional_nacc.pt"), weights_only=False)["patients"]
dN, eN=ode.durations(PN)
stN=np.array([p["stage"] for p in PN])
rng=np.random.default_rng(0)
idx=np.where(stN==0.5)[0]
boots=[rng.choice(idx, len(idx)) for _ in range(options.boot)]
files=glob.glob(os.path.join(options.sim, "nacc", "*_curves.npz"))
cur={os.path.basename(f)[:-len("_curves.npz")]: np.load(f)["S"] for f in files}
cur["ode_hazard"]=np.load(os.path.join(options.nacc, "rm_pet_s1_curves.npz"))["S"]
g=np.load(files[0])["grid"]
gref=np.load(os.path.join(options.nacc, "rm_pet_s1_curves.npz"))["grid"]
res={}
for arm, S in cur.items():
	gg=gref if arm=="ode_hazard" else g
	bc=[antolini_c(gg, S[:, b], dN[b], eN[b]) for b in boots]
	res[arm]=dict(c=float(antolini_c(gg, S[:, idx], dN[idx], eN[idx])), ci95=[float(np.nanpercentile(bc, 2.5)), float(np.nanpercentile(bc, 97.5))], _b=bc)
for a_ in ARMS:
	for b_ in REFS:
		if(a_ in res and b_ in res):
			dd=np.array(res[a_]["_b"]) - np.array(res[b_]["_b"])
			res[f"{a_}-{b_}"]=dict(d=res[a_]["c"] - res[b_]["c"], ci95=[float(np.nanpercentile(dd, 2.5)), float(np.nanpercentile(dd, 97.5))])
out["nacc_cdr05"]={k: {kk: vv for kk, vv in v.items() if kk!="_b"} for k, v in res.items()}
json.dump(out, open(os.path.join(options.save_path, "sim_cox.json"), "w"), indent=1)
print(json.dumps(out["adni"]["vs"], indent=1))
print(json.dumps(out["nacc_cdr05"], indent=1))
