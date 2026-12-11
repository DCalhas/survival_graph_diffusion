"""Plasma pTau217, Ab42/40, NfL and GFAP as a compartment driven by the simulated brain state: dP/dt = alpha m(x(t)) + lam (pbar - P)."""
import numpy as np

import pandas as pd

import torch

from autocurve.survival.ode import simulate, CFG

ANALYTES=["pT217_F", "AB42_AB40_F", "NfL_Q", "GFAP_Q"]

LOGS=[True, False, True, True]#log-transformed before standardisation

def landmark_dates(ucb_tau_csv):
	"""RID -> date of the first QC-passing flortaucipir scan (the twin landmark)."""
	ucb=pd.read_csv(ucb_tau_csv, usecols=["RID", "SCANDATE", "TRACER", "qc_flag"], parse_dates=["SCANDATE"])
	ucb=ucb[(ucb.TRACER=="FTP") & (ucb.qc_flag>=1)].sort_values("SCANDATE")
	return ucb.drop_duplicates("RID").set_index("RID").SCANDATE

def load_plasma(plasma_csv, ucb_tau_csv, rids, tmax=8.0):
	"""Per RID: (years from the landmark, analyte values with NaN) for draws in [-1, tmax] years."""
	land=landmark_dates(ucb_tau_csv)
	T=pd.read_csv(plasma_csv, low_memory=False)
	T["date"]=pd.to_datetime(T.EXAMDATE, errors="coerce")
	for a in ANALYTES:
		T[a]=pd.to_numeric(T[a], errors="coerce")
	T=T.dropna(subset=["date"])
	T=T[T.RID.isin(rids) & T.RID.isin(land.index)]
	T["t"]=(T.date - T.RID.map(land)).dt.days / 365.25
	T=T[(T.t>=-1.0) & (T.t<=tmax)]
	V={}
	for rid, g in T.groupby("RID"):
		g=g.sort_values("t")
		V[int(rid)]=(g.t.values.astype(np.float32), g[ANALYTES].values.astype(np.float32))
	return V

def landmark_plasma(rids, plasma_csv, ucb_tau_csv, months=24):
	"""Latest draw on or before the landmark and at most `months` before it, per RID (values <= 0 are sentinels -> missing)."""
	land=landmark_dates(ucb_tau_csv)
	T=pd.read_csv(plasma_csv, low_memory=False)
	T["date"]=pd.to_datetime(T.EXAMDATE, errors="coerce")
	for f in ANALYTES:
		T[f]=pd.to_numeric(T[f], errors="coerce")
		T.loc[T[f]<=0, f]=np.nan
	T=T[T.RID.isin(rids) & T[ANALYTES].notna().any(axis=1)].copy()
	T["land"]=T.RID.map(land)
	T["months_before"]=(T.land - T.date).dt.days / 30.44
	T=T[(T.months_before>=0) & (T.months_before<=months)].sort_values("date").drop_duplicates("RID", keep="last")
	return T[["RID"] + ANALYTES + ["months_before"]]

def stand(V, rid_list, means=None, sds=None):
	"""Standardise analytes (log for pT217, NfL, GFAP); returns per-RID (t, z, mask) and (means, sds)."""
	if(means is None):
		X=np.concatenate([V[r][1] for r in rid_list if r in V], 0).copy()
		for k in range(4):
			if(LOGS[k]):
				X[:, k]=np.log(np.where(X[:, k]>0, X[:, k], np.nan))
		means=np.nanmean(X, 0)
		sds=np.nanstd(X, 0)
	out={}
	for r in rid_list:
		if(r not in V):
			continue
		t, x=V[r]
		z=x.copy()
		for k in range(4):
			if(LOGS[k]):
				z[:, k]=np.log(np.where(z[:, k]>0, z[:, k], np.nan))
		z=(z - means) / sds
		out[r]=(t, np.nan_to_num(z), ~np.isnan(z))
	return out, means, sds

def brain_path(mdl, Pn, idx, g):
	"""Simulated tau, amyloid and atrophy rate (-du/dt) on grid g (fixed-step RK4), each (B, T, R)."""
	R=mdl.R
	with torch.no_grad():
		Y=simulate(mdl, Pn, idx, np.zeros((len(Pn), 0), np.float32), g, method="rk4").detach()
	c=Y[:, :, :R]
	a=Y[:, :, R:2 * R]
	u=Y[:, :, 2 * R:3 * R]
	du=torch.zeros_like(u)
	du[:-1]=(u[1:] - u[:-1]) / CFG["step"]
	du[-1]=du[-2]
	return c.transpose(0, 1), a.transpose(0, 1), (-du).transpose(0, 1)

class PlasmaCompartment(torch.nn.Module):

	def __init__(self, R=68):
		super(PlasmaCompartment, self).__init__()
		self.vt=torch.nn.Parameter(torch.zeros(R))
		self.va=torch.nn.Parameter(torch.zeros(R))
		self.vd=torch.nn.Parameter(torch.zeros(R))
		self.gamma=torch.nn.Parameter(torch.tensor(0.5))
		self.alpha=torch.nn.Parameter(torch.tensor([1.0, -1.0, 1.0, 1.0]))
		self.loglam=torch.nn.Parameter(torch.log(torch.tensor([0.5, 0.5, 0.5, 0.5])))
		self.pbar=torch.nn.Parameter(torch.zeros(4))

	def drive(self, c, a, nd):
		"""(B, T, R) brain paths -> (B, T, 4) production terms."""
		wt=torch.softmax(self.vt, 0)
		wa=torch.softmax(self.va, 0)
		wd=torch.softmax(self.vd, 0)
		abar=a.mean(-1)
		m1=(c @ wt) * (1 + self.gamma * abar)
		m2=a @ wa
		m3=nd @ wd
		return torch.stack([m1, m2, m3, m3], -1)

	def path(self, c, a, nd, P0, g):
		"""Exponential integrator on the regular grid g, from P(0)=P0."""
		m=self.drive(c, a, nd) * self.alpha
		lam=torch.exp(self.loglam)
		dt=float(g[1] - g[0])
		B, T, _=m.shape
		P=torch.empty(B, T, 4)
		P[:, 0]=P0
		ed=torch.exp(-lam * dt)
		for ti in range(1, T):
			mk=0.5 * (m[:, ti - 1] + m[:, ti])
			target=self.pbar + mk / lam
			P[:, ti]=target + (P[:, ti - 1].clone() - target) * ed
		return P

def fit_compartment(mdl, Pn, V, rids, tr, te, g, epochs=300):
	"""Train the compartment on the brain paths of participants tr (frozen twin mdl), evaluate on te. Returns held-out MSE against the
	train mean and carry-forward of P(0), and the fitted gamma and clearance rates."""
	def prep(idx, means=None, sds=None):
		sub=[i for i in idx if int(rids[i]) in V]
		Z, means, sds=stand(V, [int(rids[i]) for i in sub], means, sds)
		c, a, nd=brain_path(mdl, Pn, sub, g)
		P0=torch.zeros(len(sub), 4)
		anch=torch.zeros(len(sub), 4, dtype=torch.bool)
		obs=[]
		for bi, i in enumerate(sub):
			t, z, mk=Z[int(rids[i])]
			pre=t<=0.25
			if(pre.any()):
				j=np.argmax(t[pre])
				P0[bi]=torch.tensor(z[pre][j] * mk[pre][j])
				anch[bi]=torch.tensor(mk[pre][j])
			post=t>0.25
			gi=np.clip(np.round(t[post] / (g[1] - g[0])).astype(int), 0, len(g) - 1)
			obs.append((bi, gi, torch.tensor(z[post]), torch.tensor(mk[post])))
		return sub, c, a, nd, P0, anch, obs, means, sds
	sub_tr, c_tr, a_tr, nd_tr, P0_tr, anch_tr, obs_tr, means, sds=prep(tr)
	sub_te, c_te, a_te, nd_te, P0_te, anch_te, obs_te, _, _=prep(te, means, sds)
	comp=PlasmaCompartment(mdl.R)
	opt=torch.optim.Adam(comp.parameters(), lr=0.05)
	def loss_of(P, obs):
		L=torch.tensor(0.0)
		nobs=0
		for bi, gi, z, mk in obs:
			if(len(gi)==0):
				continue
			L=L + (((P[bi, gi] - z) ** 2) * mk).sum()
			nobs+=int(mk.sum())
		return L / max(nobs, 1), nobs
	for ep in range(epochs):
		opt.zero_grad()
		P=comp.path(c_tr, a_tr, nd_tr, P0_tr, g)
		L, _=loss_of(P, obs_tr)
		L.backward()
		opt.step()
	with torch.no_grad():
		P=comp.path(c_te, a_te, nd_te, P0_te, g)
		mse, nobs=loss_of(P, obs_te)
		cf=torch.tensor(0.0)
		cfn=0
		mn=torch.tensor(0.0)
		mnn=0
		for bi, gi, z, mk in obs_te:
			mn=mn + ((z ** 2) * mk).sum()
			mnn+=int(mk.sum())
			m2=mk & anch_te[bi]
			cf=cf + (((P0_te[bi] - z) ** 2) * m2).sum()
			cfn+=int(m2.sum())
		res=dict(n_tr=len(sub_tr), n_te=len(sub_te), n_obs=nobs, mse_model=float(mse), mse_mean=float(mn / max(mnn, 1)), mse_carry=float(cf / max(cfn, 1)),
			n_obs_carry=cfn, gamma=float(comp.gamma), lam_p217=float(torch.exp(comp.loglam[0])), lam_ab=float(torch.exp(comp.loglam[1])),
			lam_nfl=float(torch.exp(comp.loglam[2])))
	return res
