import sys

sys.path.append("../../")

import os

import glob

import json

import numpy as np

import torch

import warnings
warnings.filterwarnings("ignore")

from scipy.stats import spearmanr

import autocurve.survival.ode as ode

import argparse

parser=argparse.ArgumentParser(prog='TwinRegionStability', description='This script measures how stable the hazard maps of the rate-map ODE (rm_pet) are across the ADNI cross-validation fold models: weight maps Q s_m (tau, amyloid, atrophy) and mean contribution maps to log h(0) over the NACC participants with landmark CDR 0.5 (each model with its own state transform), per map the top-5 frequency and median rank of each region, the Spearman correlation of every fold map with the all-ADNI map and the mean pairwise Spearman between fold maps', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-c', '--cohort', type=str, required=True, help='folder with regional_adni.pt and regional_nacc.pt', action='store')
parser.add_argument('-cv', '--cv', type=str, required=True, help='output folder of experiments/twin_cv (s*_f*/rm_pet_model.pt)', action='store')
parser.add_argument('-n', '--nacc', type=str, required=True, help='output folder of experiments/twin_nacc (rm_pet_s1_model.pt, the all-ADNI fit)', action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

DA=torch.load(os.path.join(options.cohort, "regional_adni.pt"), weights_only=False)
NODES=[str(n) for n in DA["nodes"]]
PN=torch.load(os.path.join(options.cohort, "regional_nacc.pt"), weights_only=False)["patients"]
idx=[i for i, p in enumerate(PN) if p["stage"]==0.5]

def pretty(n):
	return ("L " if n.startswith("lh_") else "R ") + n[3:]

def maps(path):
	m, ck=ode.load_model(path, DA["W"], DA["nodes"])
	Q=m.Q.numpy()
	s=m.s.detach().numpy()
	xs=m.x_scale.numpy()
	Pn=ode.transform(PN, *ck["ref"])
	c0=np.mean([Pn[i]["tau0"] for i in idx], 0)
	a0=np.mean([Pn[i]["amy0"] for i in idx], 0)
	w={k: Q @ s[j] for j, k in enumerate(["w_tau", "w_amyloid", "w_atrophy"])}
	return {**w, "contrib_tau": w["w_tau"] * c0 / xs[0], "contrib_amyloid": w["w_amyloid"] * a0 / xs[1]}

ref=maps(os.path.join(options.nacc, "rm_pet_s1_model.pt"))
F=[maps(f) for f in sorted(glob.glob(os.path.join(options.cv, "s*_f*", "rm_pet_model.pt")))]
out={"n_fold_models": len(F), "n_nacc_cdr05": len(idx) if len(idx)>=11 else "<11"}
md=["# Region stability of the hazard maps", "", f"{len(F)} ADNI CV fold models of the PET-ODE vs the published (all-ADNI) maps; contributions on NACC landmark CDR 0.5 (n = {out['n_nacc_cdr05']}).", ""]
for key in ["contrib_tau", "contrib_amyloid", "w_tau", "w_amyloid", "w_atrophy"]:
	M=np.stack([f[key] for f in F])
	ranks=(-M).argsort(1).argsort(1) + 1#1 = largest
	top5=(ranks<=5).sum(0)
	med=np.median(ranks, 0)
	rho_ref=[spearmanr(M[j], ref[key]).correlation for j in range(len(F))]
	pair=[spearmanr(M[i], M[j]).correlation for i in range(len(F)) for j in range(i + 1, len(F))]
	order=np.argsort(-top5 * 1000 + med)
	reg=[dict(region=pretty(NODES[r]), top5_folds=int(top5[r]), median_rank=float(med[r]), published_rank=int((-ref[key]).argsort().argsort()[r] + 1)) for r in order[:10]]
	out[key]=dict(spearman_vs_published_median=float(np.median(rho_ref)), spearman_vs_published_min=float(np.min(rho_ref)), pairwise_spearman_mean=float(np.mean(pair)), top_regions=reg)
	md+=[f"## {key}", "", f"Spearman with the published map: median {np.median(rho_ref):.2f} (min {np.min(rho_ref):.2f}); mean pairwise between fold maps {np.mean(pair):.2f}.", "",
		"| region | top-5 in fold models | median rank | rank in published map |", "|---|---|---|---|"] + [f"| {r['region']} | {r['top5_folds']}/{len(F)} | {r['median_rank']:.0f} | {r['published_rank']} |" for r in reg] + [""]
json.dump(out, open(os.path.join(options.save_path, "region_stability.json"), "w"), indent=1)
open(os.path.join(options.save_path, "region_stability.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
