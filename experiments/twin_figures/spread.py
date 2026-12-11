"""Who the rate-map ODE fails on: out-of-fold regional forecasts pooled over seeds, regional forecast skill by converter group, and the
observed annual changes per participant used in the group spread maps."""
import os

import glob

import numpy as np

import pandas as pd

def adni_forecasts(cv, arm):
	"""Out-of-fold regional forecasts of one arm, one row per participant, modality and visit time (model: mean over seeds)."""
	rows=[]
	for f in sorted(glob.glob(os.path.join(cv, "s*_f*", f"{arm}_forecast.npz"))):
		Z=np.load(f, allow_pickle=True)
		for j in range(len(Z["rid"])):
			rows.append(dict(rid=int(Z["rid"][j]), mod=str(Z["mod"][j]), t=round(float(Z["t"][j]), 2), obs=Z["obs"][j], model=Z["model"][j], pers=Z["persistence"][j], pop=Z["pop_slope"][j]))
	D=pd.DataFrame(rows)
	return D.groupby(["rid", "mod", "t"]).agg(obs=("obs", "first"), pers=("pers", "first"), pop=("pop", "first"), model=("model", lambda x: np.mean(np.stack(list(x)), 0))).reset_index()

def groups(P, key="RID"):
	"""Landmark CDR 0.5 only: fast converters (dementia within 2 y), slow converters (after 2 y), non-converters (dementia-free >= 3 y)."""
	g={}
	for p in P:
		if(p["stage"]!=0.5):
			continue
		if(p["event"] and p["R"]<=2):
			g[p[key]]="fast converters"
		elif(p["event"]):
			g[p[key]]="slow converters"
		elif(p["L"]>=3):
			g[p[key]]="non-converters"
	return g

def regional_skill(A, sel=None):
	"""Per region 1 - MAE model / MAE baseline (visits pooled) vs persistence and vs the population slope; None if < 11 participants."""
	A=A if sel is None else A[A.rid.isin(sel)]
	out={}
	for mod in ["tau", "vol"]:
		B=A[A["mod"]==mod]
		if(B.rid.nunique()<11):
			out[mod]=None
			continue
		E={c: np.nanmean(np.abs(np.stack(list(B[c])) - np.stack(list(B.obs))), 0) for c in ["model", "pers", "pop"]}
		out[mod]=dict(vs_pers=1 - E["model"] / E["pers"], vs_pop=1 - E["model"] / E["pop"], n=B.rid.nunique())
	return out

def annual(p, kt, kv, base):
	"""Observed change per year at every follow-up with t > 0.5 y."""
	return [(np.asarray(p[kv][q], float) - base) / t for q, t in enumerate(p[kt]) if t>0.5]
