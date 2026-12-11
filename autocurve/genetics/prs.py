import gzip

import os

import pandas as pd

import statsmodels.api as sm

def panel_ids(pvar_path):
	"""Variant IDs of a plink2 pvar."""
	ids=set()
	with open(pvar_path) as f:
		for line in f:
			if(line.startswith("#")):
				continue
			ids.add(line.split("\t", 4)[2])
	return ids

def match_pgs(pgs_path, ids):
	"""PGS Catalog hmPOS SNP weights matched to chr:pos:ref:alt panel IDs; returns rows, indels skipped, unmatched."""
	rows, miss, indel=[], 0, 0
	with gzip.open(pgs_path, "rt") as f:
		hdr=None
		for line in f:
			if(line.startswith("#")):
				continue
			p=line.rstrip("\n").split("\t")
			if(hdr is None):
				hdr={k: i for i, k in enumerate(p)}
				continue
			c, pos=p[hdr["hm_chr"]], p[hdr["hm_pos"]]
			ea, oa, w=p[hdr["effect_allele"]], p[hdr["other_allele"]], p[hdr["effect_weight"]]
			if(len(ea)!=1 or len(oa)!=1):
				indel+=1
				continue
			for vid in (f"{c}:{pos}:{oa}:{ea}", f"{c}:{pos}:{ea}:{oa}"):
				if(vid in ids):
					rows.append((vid, ea, w, c, int(pos)))
					break
			else:
				miss+=1
	return rows, indel, miss

def write_score_files(rows, out_dir, region=("19", 45000000, 45800000)):
	"""plink2 --score files score_full.txt and score_noapoe.txt (region excluded); returns the number excluded."""
	os.makedirs(out_dir, exist_ok=True)
	n_region=0
	with open(os.path.join(out_dir, "score_full.txt"), "w") as a, open(os.path.join(out_dir, "score_noapoe.txt"), "w") as b:
		a.write("ID\tA1\tW\n")
		b.write("ID\tA1\tW\n")
		for vid, ea, w, c, pos in rows:
			a.write(f"{vid}\t{ea}\t{w}\n")
			if(c==region[0] and region[1]<=pos<=region[2]):
				n_region+=1
				continue
			b.write(f"{vid}\t{ea}\t{w}\n")
	return n_region

def read_score(path):
	"""IID and standardised PRS from a plink2 sscore file."""
	sc=pd.read_csv(path, sep="\t")
	sid=[c for c in sc.columns if c.upper().endswith("IID")][0]
	scol="SCORE1_AVG" if "SCORE1_AVG" in sc.columns else [c for c in sc.columns if c.startswith("SCORE")][0]
	return sc[[sid, scol]].rename(columns={sid: "IID", scol: "PRS"})

def associate(df, pheno, covs, score="PRS"):
	"""OLS of pheno on the score plus covariates (complete cases): n, beta, se, p, partial R2 of the score."""
	d=df.dropna(subset=[pheno, score] + covs)
	r=sm.OLS(d[pheno].astype(float), sm.add_constant(d[[score] + covs].astype(float))).fit()
	r0=sm.OLS(d[pheno].astype(float), sm.add_constant(d[covs].astype(float))).fit()
	return dict(n=int(r.nobs), beta=r.params[score], se=r.bse[score], p=r.pvalues[score], partial_r2=1 - (1 - r.rsquared) / (1 - r0.rsquared))
