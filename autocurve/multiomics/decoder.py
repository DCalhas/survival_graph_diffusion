"""Landmark tau and amyloid state decoded from blood and CSF markers: c(0) = b_tau softplus(F w_tau), a(0) = b_amy softplus(F w_amy)."""
import itertools

import numpy as np

import pandas as pd

import torch

from torch.nn.functional import softplus

from torchdiffeq import odeint

from autocurve.survival.ode.predict import RTOL, ATOL

PLASMA=["pT217_F", "AB42_AB40_F", "NfL_Q", "GFAP_Q"]

PLASMA_LOG=[True, False, True, True]

CSF=["ABETA42", "PTAU", "TAU"]

def logh0(m, c, a):
	"""Landmark log-hazard of the frozen twin for given regional states."""
	with torch.no_grad():
		return (m.head.bias + m.hazard_state(torch.stack([c, a, torch.zeros_like(c)], 1))).numpy().ravel()

def fit_template(X, c0, a0, epochs=2000):
	"""Plasma template decoder: X (n, 4) standardised analytes (missing = 0); returns a function X -> (c(0), a(0))."""
	bt=torch.nn.Parameter(torch.log(torch.expm1(c0.mean(0).clamp(min=1e-3))))
	ba=torch.nn.Parameter(torch.log(torch.expm1(a0.mean(0).clamp(min=1e-3))))
	wt=torch.nn.Parameter(torch.zeros(5))
	wa=torch.nn.Parameter(torch.zeros(5))
	opt=torch.optim.Adam([bt, ba, wt, wa], lr=0.02)
	def dec(X):
		F=torch.cat([X, torch.ones(len(X), 1)], 1)
		return softplus(bt)[None] * softplus(F @ wt)[:, None], softplus(ba)[None] * softplus(F @ wa)[:, None]
	for ep in range(epochs):
		opt.zero_grad()
		ch, ah=dec(X)
		(((ch - c0) ** 2).mean() + ((ah - a0) ** 2).mean()).backward()
		opt.step()
	return dec, (softplus(bt).detach(), softplus(ba).detach())

def simulated_change(m, c, a, g):
	"""Mean regional change of tau, amyloid and volume between g[0] and g[-1] (dopri5); batch first, per participant with a step cap if
	the batch fails. Returns (n, 3), NaN where a solve failed."""
	R=m.R
	n=len(c)
	out=np.full((n, 3), np.nan)
	def run(ci, ai, cap):
		B=len(ci)
		m._m=m.rate_maps(torch.zeros(B, 0))
		m._dr=None
		y0=torch.cat([ci, ai, torch.zeros(B, R), m.head.bias.expand(B)[:, None], torch.zeros(B, 1)], 1)
		Y=odeint(m, y0, torch.tensor(g, dtype=torch.float32), method="dopri5", rtol=RTOL, atol=ATOL, options={"max_num_steps": cap})
		d=(Y[-1] - Y[0]).numpy()
		return np.c_[d[:, :R].mean(1), d[:, R:2 * R].mean(1), d[:, 2 * R:3 * R].mean(1)]
	with torch.no_grad():
		try:
			out[:]=run(c, a, 20000)
		except Exception:
			for i in range(n):
				try:
					out[i]=run(c[i:i + 1], a[i:i + 1], 5000)[0]
				except Exception:
					pass
	return out

def load_marker_tables(plasma_csv, csf_csv):
	"""Per RID (dates, values): plasma panel (log pT217, Ab42/40, log NfL, log GFAP) and CSF Elecsys (log Ab42, pTau181, tTau)."""
	T=pd.read_csv(plasma_csv, low_memory=False)
	T["t"]=pd.to_datetime(T.EXAMDATE, errors="coerce")
	for a in PLASMA:
		T[a]=pd.to_numeric(T[a], errors="coerce")
	T=T.dropna(subset=["t", "pT217_F"]).sort_values("t")
	for a, lg in zip(PLASMA, PLASMA_LOG):
		if(lg):
			T[a]=np.log(T[a].where(T[a]>0))
	pl={int(r): (g.t.values, g[PLASMA].values.astype(float)) for r, g in T.groupby("RID")}
	S=pd.read_csv(csf_csv, low_memory=False)
	S["t"]=pd.to_datetime(S.EXAMDATE, errors="coerce")
	for a in CSF:
		S[a]=np.log(pd.to_numeric(S[a].astype(str).str.replace("[<>]", "", regex=True), errors="coerce").where(lambda x: x>0))
	S=S.dropna(subset=["t"])
	S=S[S[["ABETA42", "PTAU"]].notna().any(axis=1)]
	S=S.groupby(["RID", "t"], as_index=False)[CSF].mean().sort_values("t")
	cs={int(r): (g.t.values, g[CSF].values.astype(float)) for r, g in S.groupby("RID")}
	return pl, cs

def stage_at(cd, t0):
	"""Landmark CDR stage at t0 with the cohort builder's rule (latest visit in [-180, 0] d, else first in (0, 30] d; 0 or 0.5; no
	confirmed higher stage before); None if not eligible. cd = (visit dates, global CDR)."""
	if(cd is None):
		return None
	d=(cd[0] - np.datetime64(t0)).astype("timedelta64[D]").astype(float)
	g=cd[1]
	before, after=np.where((d>=-180) & (d<=0))[0], np.where((d>0) & (d<=30))[0]
	if(len(before)):
		near=before[-1]
	elif(len(after)):
		near=after[0]
	else:
		return None
	s0=g[near]
	if(s0 not in (0.0, 0.5) or (g[:near]>s0).sum()>=2):
		return None
	return float(s0)

def nearest(tab, rid, t0, lo, hi):
	"""Values of the draw nearest to t0 within [lo, hi] days, or None."""
	if(rid not in tab):
		return None
	t, v=tab[rid]
	d=(t - np.datetime64(t0)).astype("timedelta64[D]").astype(float)
	ok=np.where((d>=lo) & (d<=hi))[0]
	if(not len(ok)):
		return None
	return v[ok[np.abs(d[ok]).argmin()]]

def marker_features(pv, cv, amean, age, st):
	"""Standardised predictor blocks (winsorised at 3 SD, missing = 0) and availability masks. pv (n, 4), cv (n, 3), amean (n,), age (n,)
	with NaN = missing; st = {"pl", "cs", "am", "age"} -> (mean, sd)."""
	def z(x, k):
		return (x - st[k][0]) / st[k][1]
	P, Cc, A, G=z(pv, "pl"), z(cv, "cs"), z(amean, "am"), z(age, "age")
	mP, mC, mA=np.isfinite(pv[:, 0]), np.isfinite(cv[:, :2]).any(1), np.isfinite(amean)
	nwin=int((np.abs(P[mP])>3).sum() + (np.abs(Cc[mC])>3).sum())
	P, Cc, A, G=[np.clip(np.nan_to_num(x), -3, 3) for x in (P, Cc, A, G)]
	return dict(P=P, C=Cc, A=A, G=G, mP=mP, mC=mC, mA=mA, nwin=nwin)

def tau_inputs(f, sP, sC, sA):
	"""Design of the tau decoder: plasma, CSF and measured mean amyloid blocks (each times its availability), age, indicators, intercept."""
	sP, sC, sA=[np.asarray(s, float)[:, None] for s in (sP, sC, sA)]
	return torch.tensor(np.c_[f["P"] * sP, f["C"] * sC, f["A"][:, None] * sA, f["G"], sP, sC, sA, np.ones(len(sP))], dtype=torch.float32)

def amyloid_inputs(f, sP, sC):
	"""Design of the amyloid decoder: plasma and CSF blocks, age, indicators, intercept."""
	sP, sC=[np.asarray(s, float)[:, None] for s in (sP, sC)]
	return torch.tensor(np.c_[f["P"] * sP, f["C"] * sC, f["G"], sP, sC, np.ones(len(sP))], dtype=torch.float32)

def fit_missing_modality(f, c0, a0, idx, epochs=2000):
	"""Template decoders trained on participants idx (rows of f) with every sub-pattern of their available blocks as an extra copy
	(amyloid is measured for every training participant). Returns (tau decoder, amyloid decoder), functions of a design matrix."""
	XC, YC, XA, YA=[], [], [], []
	for sP, sC, sA in itertools.product([0, 1], repeat=3):
		if(sP + sC + sA==0):
			continue
		k=idx[(f["mP"][idx]>=sP) & (f["mC"][idx]>=sC)]
		if(len(k)):
			sub={q: f[q][k] for q in ["P", "C", "A", "G"]}
			XC.append(tau_inputs(sub, np.full(len(k), sP), np.full(len(k), sC), np.full(len(k), sA)))
			YC.append(c0[k])
			if(sA==0):
				XA.append(amyloid_inputs(sub, np.full(len(k), sP), np.full(len(k), sC)))
				YA.append(a0[k])
	XC, YC, XA, YA=torch.cat(XC), torch.cat(YC), torch.cat(XA), torch.cat(YA)
	bt=torch.nn.Parameter(torch.log(torch.expm1(c0[idx].mean(0).clamp(min=1e-3))))
	ba=torch.nn.Parameter(torch.log(torch.expm1(a0[idx].mean(0).clamp(min=1e-3))))
	wc=torch.nn.Parameter(torch.zeros(XC.shape[1]))
	wa=torch.nn.Parameter(torch.zeros(XA.shape[1]))
	opt=torch.optim.Adam([bt, ba, wc, wa], lr=0.02)
	for ep in range(epochs):
		opt.zero_grad()
		ch=softplus(bt)[None] * softplus(XC @ wc)[:, None]
		ah=softplus(ba)[None] * softplus(XA @ wa)[:, None]
		(((ch - YC) ** 2).mean() + ((ah - YA) ** 2).mean()).backward()
		opt.step()
	bt, ba, wc, wa=[x.detach() for x in (bt, ba, wc, wa)]
	dec_c=lambda X: softplus(bt)[None] * softplus(X @ wc)[:, None]
	dec_a=lambda X: softplus(ba)[None] * softplus(X @ wa)[:, None]
	return dec_c, dec_a
