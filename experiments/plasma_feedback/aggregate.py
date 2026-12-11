import os

import glob

import numpy as np

import pandas as pd

from scipy.stats import t as tdist

import argparse

parser=argparse.ArgumentParser(prog='PlasmaFeedbackAggregate', description='This script aggregates the plasma -> brain feedback folds: means and the Nadeau-Bengio corrected paired t-test of FREE - ZERO per metric', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-SP', '--save_path', type=str, default="./", help='folder with fb_fold*.csv', action='store')

options=parser.parse_args()

out=options.save_path
df=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(out, "fb_fold*.csv")))], ignore_index=True)
df.to_csv(os.path.join(out, "fb_cv.csv"), index=False)
print(f"folds: {len(df)}")
print(df[["fold", "sanity_absdiff", "paper_tau_mae", "tau_mae_zero", "tau_mae_free", "amy_mae_zero", "amy_mae_free", "vol_mae_zero", "vol_mae_free", "plasma_mse_zero", "plasma_mse_free",
	"delta_kappa", "delta_c", "delta_a"]].round(5).to_string(index=False))
rows=[]
for m in ["tau_mae", "amy_mae", "vol_mae", "plasma_mse"]:
	dlt=(df[m + "_free"] - df[m + "_zero"]).values
	k=len(dlt)
	rho=float((df.n_te / df.n_tr).mean())#test/train ratio
	se=np.sqrt((1.0 / k + rho) * dlt.var(ddof=1)) if k>1 else np.nan
	tt=dlt.mean() / se if se and se>0 else np.nan
	p=2 * tdist.sf(abs(tt), k - 1) if np.isfinite(tt) else np.nan
	rows.append(dict(metric=m, zero=df[m + "_zero"].mean(), free=df[m + "_free"].mean(), rel_change_pct=100 * dlt.mean() / df[m + "_zero"].mean(), nb_t=tt, nb_p=p))
res=pd.DataFrame(rows)
res.to_csv(os.path.join(out, "fb_test.csv"), index=False)
print(res.round(5).to_string(index=False))
print("deltas (mean over folds):", df[["delta_kappa", "delta_c", "delta_a"]].mean().round(4).to_dict())
