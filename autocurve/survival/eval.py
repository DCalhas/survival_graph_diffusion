"""Survival curves on a common grid: IBS with training censoring weights, Antolini C, interval-censored NLL, Nadeau-Bengio test."""
import numpy as np

import pandas as pd

from scipy import stats

from pycox.evaluation import EvalSurv

N_TEST_OVER_TRAIN=1. / 4

def km(times, events):
	"""Kaplan-Meier: unique event times and survival after each."""
	order=np.argsort(times)
	t, e=times[order], events[order]
	u=np.unique(t[e==1])
	s, out=1., []
	for x in u:
		s*=1 - ((t==x) & (e==1)).sum() / max((t>=x).sum(), 1)
		out.append(s)
	return u, np.array(out)

def km_at(u, s, x, left=False):
	i=np.searchsorted(u, x, side="left" if left else "right") - 1
	return np.where(i<0, 1., s[np.clip(i, 0, len(s) - 1)])

def ibs_train_ipcw(grid, S, d, e, d_train, e_train):
	"""IBS over grid[1:] of curves S (n_grid x n) with censoring weights from a Kaplan-Meier of the training censoring times."""
	u, s=km(d_train, 1 - e_train)
	G_t=np.clip(km_at(u, s, grid), 1e-3, None)
	G_T=np.clip(km_at(u, s, d, left=True), 1e-3, None)
	bs=[]
	for j, t in enumerate(grid):
		died=(d<=t) & (e==1)
		alive=d>t
		bs.append(np.mean(np.where(died, S[j] ** 2 / G_T, 0.) + np.where(alive, (1 - S[j]) ** 2 / G_t[j], 0.)))
	bs=np.array(bs)[1:]
	g=grid[1:]
	return np.trapz(bs, g) / (g[-1] - g[0])

def antolini_c(grid, S, d, e):
	return EvalSurv(pd.DataFrame(S, index=grid), d, e, censor_surv="km").concordance_td()

def nb25(diffs):
	"""Nadeau-Bengio corrected t-test p-value of paired differences over repeated CV folds (test/train ratio 1/4)."""
	d=np.asarray(diffs, dtype=float)
	d=d[np.isfinite(d)]
	if(len(d)<3 or not np.any(d!=0)):
		return np.nan
	t=d.mean() / np.sqrt((1. / len(d) + N_TEST_OVER_TRAIN) * d.var(ddof=1))
	return 2 * stats.t.sf(abs(t), df=len(d) - 1)

def read_curve(grid, S, t, step):
	"""S at times t (one per column): step function (previous grid value) or linear interpolation."""
	if(step):
		k=np.clip(np.searchsorted(grid, t, side="right") - 1, 0, len(grid) - 1)
		return S[k, np.arange(S.shape[1])]
	return np.array([np.interp(t[j], grid, S[:, j]) for j in range(S.shape[1])])

def interval_nll(grid, S, L, R, E, step=False):
	"""Mean interval-censored NLL of curves S (n_grid x n) for participants with (L, R, event) = (L, R, E): event in (L, R] ->
	-log(S(L) - S(R)), censored at L -> -log S(L). Follow-up is administratively censored at the grid horizon; S clipped to [1e-6, 1]."""
	h=grid[-1]
	l, r, e=np.minimum(L, h), np.asarray(R, float), np.asarray(E, bool).copy()
	e=e & (r<=h)
	r=np.where(e, r, h)
	Sl=np.clip(read_curve(grid, S, l, step), 1e-6, 1.)
	Sr=np.clip(read_curve(grid, S, r, step), 1e-6, 1.)
	return float(np.mean(np.where(e, -np.log(np.clip(Sl - Sr, 1e-6, 1.)), -np.log(Sl))))
