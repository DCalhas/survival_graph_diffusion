"""Rate-head inputs: pre-landmark features, landmark plasma and landmark tau-PET embeddings."""
import numpy as np

import pandas as pd

from autocurve.survival.ode.models import N_PC

FEAT_COLS=["age", "female", "apoe4", "meta_temporal", "centiloid", "cdr_global", "cdr_sb"] + [f"cdr_box{i}" for i in range(6)] + ["log_hippo", "log_vent"]
FEAT_MISS=["apoe4", "cdr_global", "log_hippo"]#fixed missing-indicator columns (APOE, pre-landmark CDR, pre-landmark MRI)
PLASMA_COLS=[("pT217_F", True), ("AB42_AB40_F", False), ("NfL_Q", True), ("GFAP_Q", True)]#(column, log-transformed)

def feat_cols(nocdr=False):
	"""Feature columns; nocdr drops the CDR inputs (the outcome's instrument)."""
	return [c for c in FEAT_COLS if not (nocdr and c.startswith("cdr"))]

def features(csv_path, P, key="RID", nocdr=False):
	"""Pre-landmark features (autocurve.mri.datasets.landmark_features output) aligned with P; NaN = missing."""
	F=pd.read_csv(csv_path).set_index(key)
	return F.loc[[p[key] for p in P], feat_cols(nocdr)].values.astype(float)

def feature_matrix(X, tr, nocdr=False):
	"""Median imputation + fixed missing indicators + z-scoring, all with training-row statistics; columns constant in training dropped."""
	cols=feat_cols(nocdr)
	X=np.array(X, float)
	miss=np.stack([~np.isfinite(X[:, cols.index(c)]) for c in FEAT_MISS if c in cols], 1).astype(float)
	med=np.nanmedian(X[tr], 0)
	X=np.where(np.isfinite(X), X, med)
	X=np.c_[X, miss]
	mu, sd=X[tr].mean(0), X[tr].std(0)
	keep=sd>1e-6
	return ((X[:, keep] - mu[keep]) / sd[keep]).astype(np.float32)

def plasma_matrix(csv_path, P, tr):
	"""Landmark-time plasma (autocurve.multiomics.landmark_plasma output): log pTau217, Ab42/40, log NfL, log GFAP, z-scored on the
	training participants with a value; missing = 0 (the head returns its population bias). Returns (E (n, 4), has any plasma (n,))."""
	T=pd.read_csv(csv_path).set_index("RID")
	X=np.full((len(P), len(PLASMA_COLS)), np.nan)
	for i, p in enumerate(P):
		rid=int(p.get("RID", -1))
		if(rid in T.index):
			X[i]=[np.log(T.at[rid, c]) if lg else T.at[rid, c] for c, lg in PLASMA_COLS]
	trm=np.zeros(len(P), bool)
	trm[list(tr)]=True
	mu=np.array([np.nanmean(X[trm & np.isfinite(X[:, j]), j]) for j in range(X.shape[1])])
	sd=np.array([np.nanstd(X[trm & np.isfinite(X[:, j]), j]) + 1e-6 for j in range(X.shape[1])])
	E=np.where(np.isfinite(X), (X - mu) / sd, 0.)
	return E.astype(np.float32), np.isfinite(X).any(1)

def embed_pcs(X, ok, tr, n_pc=N_PC):
	"""z-score + PCA on the training participants with an image; unit-variance scores; participants without an image -> 0."""
	itr=np.array([i for i in tr if ok[i]])
	mu, sd=X[itr].mean(0), X[itr].std(0) + 1e-6
	Zt=(X[itr] - mu) / sd
	_, S, Vt=np.linalg.svd(Zt, full_matrices=False)
	n_pc=min(n_pc, len(itr) - 1)
	V=Vt[:n_pc].T
	scale=S[:n_pc] / np.sqrt(len(itr))
	E=((X - mu) / sd) @ V / scale
	E[~ok]=0.
	return E.astype(np.float32)

def embeddings(emb_path, P, image_of, key="RID", mask_path=None):
	"""(n, d) landmark-image embeddings in the order of P and a mask of participants that have one. image_of: participant id -> image id.
	mask_path: embeddings of another encoder whose non-finite entries also mark the image as missing (SUVR maps with infinite voxels)."""
	E=np.load(emb_path, allow_pickle=True)["emb"].item()
	iid=[image_of.get(p[key]) for p in P]
	ok=np.array([i in E and bool(np.isfinite(E[i]).all()) for i in iid])
	if(mask_path is not None):
		B=np.load(mask_path, allow_pickle=True)["emb"].item()
		ok&=np.array([i in B and bool(np.isfinite(B[i]).all()) for i in iid])
	d=len(next(iter(E.values())))
	X=np.zeros((len(P), d), np.float32)
	for j, i in enumerate(iid):
		if(i in E):
			X[j]=E[i]
	return X, ok
