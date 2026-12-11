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

parser=argparse.ArgumentParser(prog='RatemapPhenotypes', description='This script extracts the personalised log-rate maps (tau growth, atrophy) of the frozen feature-conditioned rate-map fits, out of fold and centred on each fit\'s training participants, averaged over the seeds; it reports their spread, seed reliability and the share explained by landmark burden', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-c', '--cohort', type=str, required=True, help='folder with regional_adni.pt and feat_landmark_adni.csv', action='store')
parser.add_argument('-cv', '--cv', type=str, required=True, help='twin_cv output with the feature-conditioned fits', action='store')
parser.add_argument('-a', '--arm', type=str, default="rm_feat_nocdr", action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

arm=options.arm
nocdr="nocdr" in arm
seeds=[1, 2, 3, 4, 5]
DA=torch.load(os.path.join(options.cohort, "regional_adni.pt"), weights_only=False)
PA=DA["patients"]
n=len(PA)
R=len(PA[0]["tau0"])
X=ode.features(os.path.join(options.cohort, "feat_landmark_adni.csv"), PA, "RID", nocdr)
maps=np.full((len(seeds), n, 2, R), np.nan)
for si, seed in enumerate(seeds):
	for fold in range(5):
		mf=os.path.join(options.cv, f"s{seed}_f{fold}", f"{arm}_model.pt")
		if(not os.path.exists(mf)):
			sys.exit(f"MISSING model s{seed}_f{fold}")
		tr, te=ode.folds(PA, seed)[fold]
		E=ode.feature_matrix(X, tr, nocdr)
		mdl, ck=ode.load_model(mf, DA["W"], DA["nodes"])
		assert E.shape[1]==ck["d_e"], (E.shape, ck["d_e"])
		with torch.no_grad():
			mte=mdl.rate_maps(torch.tensor(E[te])).numpy()
			mtr=mdl.rate_maps(torch.tensor(E[tr])).numpy()
		maps[si, te]=mte - mtr.mean(0)
assert np.isfinite(maps).all(), "participant without an out-of-fold map"
ps=maps.mean(-1)#(seed, n, 2) regional mean per seed
avg=maps.mean(0)#(n, 2, R)
df=pd.DataFrame({"RID": [int(p["RID"]) for p in PA], "rm_tau": avg[:, 0].mean(1), "rm_vol": avg[:, 1].mean(1)})
for si, seed in enumerate(seeds):
	df[f"rm_tau_s{seed}"]=ps[si, :, 0]
	df[f"rm_vol_s{seed}"]=ps[si, :, 1]
df.to_csv(os.path.join(options.save_path, "ratemap_pheno_rid.tsv"), sep="\t", index=False)
np.savez_compressed(os.path.join(options.save_path, "ratemap_maps.npz"), rid=df.RID.values, maps=avg.astype(np.float32))

L=[f"arm {arm}; participants with out-of-fold maps: {n}"]
F=pd.DataFrame(X, columns=ode.feat_cols(nocdr))
F=F.fillna(F.median())
Z=np.c_[np.ones(n), F[["meta_temporal", "centiloid", "age", "female", "apoe4"]].values]
for j, nm in enumerate(["rm_tau", "rm_vol"]):
	y=df[nm].values
	cs=np.corrcoef(ps[:, :, j])
	rel=cs[np.triu_indices(len(seeds), 1)].mean()
	res=y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
	r2=1 - res.var() / y.var()
	L.append(f"{nm}: between-person SD of log rate {y.std():.4f} (about {100 * y.std():.1f} % rate spread), range {y.min():.3f} to {y.max():.3f}; seed reliability (mean pairwise r) {rel:.3f}; R2 on (meta-temporal tau, Centiloid, age, sex, e4) {r2:.3f}")
	w=avg[:, j] - avg[:, j].mean(1, keepdims=True)
	L.append(f"{nm}: regional pattern SD (after removing each participant's mean) {w.std():.4f}")
open(os.path.join(options.save_path, "checks.txt"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
