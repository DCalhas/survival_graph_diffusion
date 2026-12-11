import os

import numpy as np

import pandas as pd

from scipy.stats import norm

RID_PATTERN=r"_S_(\d{4,5})$"

def iid_column(df):
	"""Individual-ID column of a plink2 table."""
	return "#IID" if "#IID" in df.columns else "IID"

def rid_from_iid(iids):
	"""ADNI RID from IIDs of the form ddd_S_dddd (NaN for other ID formats, e.g. ADNI4)."""
	return pd.to_numeric(pd.Series(iids).astype(str).str.extract(RID_PATTERN)[0], errors="coerce")

def read_id_list(path):
	"""Set of IIDs in the last column of a plink keep/id file."""
	return set(pd.read_csv(path, sep="\t").iloc[:, -1].astype(str))

def panel_samples(panel_dir, keep=None):
	"""Unrelated panel samples with an ADNI RID (one row per RID), optionally restricted to a keep list."""
	psam=pd.read_csv(os.path.join(panel_dir, "all.psam"), sep="\t")
	ids=psam[iid_column(psam)].astype(str)
	df=pd.DataFrame({"IID": ids, "RID": rid_from_iid(ids).values}).dropna()
	df["RID"]=df.RID.astype(int)
	df=df.drop_duplicates("RID")
	df=df[df.IID.isin(read_id_list(os.path.join(panel_dir, "king.king.cutoff.in.id")))]
	if(keep):
		df=df[df.IID.isin(read_id_list(keep))]
	return df

def read_eigenvec(path):
	"""plink2 eigenvec table with the ID column named IID."""
	ev=pd.read_csv(path, sep="\t")
	return ev.rename(columns={iid_column(ev): "IID"})

def pc_columns(ev, n_pcs=10):
	return [c for c in ev.columns if c.startswith("PC")][:n_pcs]

def core_samples(ev, sd, n_pcs=6):
	"""IIDs within sd standard deviations of the eigenvec sample mean on the first n_pcs components."""
	pcs=pc_columns(ev, n_pcs)
	z=((ev[pcs] - ev[pcs].mean()) / ev[pcs].std()).abs().max(axis=1)
	return set(ev.loc[z<=sd, "IID"].astype(str))

def trim_pcs(df, pcs, sd=6.0, sequential=False):
	"""Drop samples further than sd SD from the sample mean on the given PCs (jointly, or one PC after the other)."""
	if(sequential):
		for pc in pcs:
			m, s=df[pc].mean(), df[pc].std()
			df=df[(df[pc] - m).abs()<=sd * s]
		return df
	sub=df[pcs]
	z=(sub - sub.mean()) / (sub.std() + 1e-12)
	return df[(z.abs()<sd).all(axis=1)]

def add_array_dummies(df, batch_path, reference="adni3_1st", dtype=int):
	"""Merge the genotyping array of each sample and add one dummy per array other than the reference."""
	ab=pd.read_csv(batch_path, sep="\t")
	acol=[c for c in ab.columns if c.upper().endswith("IID")][0]
	df=df.merge(ab.rename(columns={acol: "IID"})[["IID", "ARRAY"]], on="IID").reset_index(drop=True)
	cols=[]
	for a in sorted(df.ARRAY.unique()):
		if(a!=reference):
			df["arr_" + a]=(df.ARRAY==a).astype(dtype)
			cols.append("arr_" + a)
	return df, cols

def add_dummies(df, column, prefix, reference, dtype=float):
	"""One dummy per level of column other than the reference."""
	cols=[]
	for a in sorted(df[column].unique()):
		if(a!=reference):
			df[prefix + "_" + a]=(df[column]==a).astype(dtype)
			cols.append(prefix + "_" + a)
	return df, cols

def rank_int(x, observed=False):
	"""Rank-inverse-normal transform; the denominator is the number of observed values when observed=True, else len(x)."""
	r=x.rank(method="average")
	n=x.notna().sum() if observed else len(x)
	return pd.Series(norm.ppf((r - 0.5) / n), index=x.index)

def rank_int_within(df, column, group):
	"""Rank-inverse-normal transform of column within each level of group."""
	return df.groupby(group)[column].transform(lambda x: rank_int(x, observed=True))

def nonconstant(df, cols):
	return [c for c in cols if df[c].nunique()>1]

def full_rank(df, cols):
	"""Drop trailing columns until an intercept plus cols has full column rank."""
	cols=list(cols)
	while(np.linalg.matrix_rank(np.c_[np.ones(len(df)), df[cols].values.astype(float)])<len(cols) + 1):
		cols=cols[:-1]
	return cols

def write_plink(df, cols, path, na_rep=""):
	"""Write #FID IID cols as a plink2 pheno/covar/keep file (FID 0)."""
	out=df[["IID"] + list(cols)].copy()
	out.insert(0, "#FID", 0)
	out.to_csv(path, sep="\t", index=False, na_rep=na_rep)

def masked(k):
	"""Count as text, with counts below 11 (other than zero) shown as <11."""
	return str(int(k)) if k>=11 or k==0 else "<11"

def european_ancestry(eigenvec_path, demog_path, pcs=("PC1", "PC2", "PC3", "PC4"), ref_sd=4.0, sd=6.0):
	"""Genetic European subset: within sd SD on each PC of the self-reported White non-Hispanic cloud (trimmed once at ref_sd)."""
	ev=pd.read_csv(eigenvec_path, sep="\t")
	ic=iid_column(ev)
	ev["RID"]=rid_from_iid(ev[ic]).values
	dg=pd.read_csv(demog_path, low_memory=False).sort_values("VISDATE").drop_duplicates("RID")[["RID", "PTRACCAT", "PTETHCAT"]]
	d=ev.merge(dg, on="RID", how="left")
	pcs=list(pcs)
	ref=d[(d.PTRACCAT.astype(str)=="5") & (d.PTETHCAT.astype(str)!="1")]
	mu, s=ref[pcs].mean(), ref[pcs].std()
	ref=ref[(((ref[pcs] - mu) / s).abs()<ref_sd).all(axis=1)]
	mu, s=ref[pcs].mean(), ref[pcs].std()
	d["eur"]=(((d[pcs] - mu) / s).abs()<sd).all(axis=1)
	d=d.rename(columns={ic: "IID"})
	return d, ref
