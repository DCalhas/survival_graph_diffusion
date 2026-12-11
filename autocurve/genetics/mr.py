import gzip

import os

import subprocess

import numpy as np

import pandas as pd

from scipy.stats import norm, t as tdist, chi2

P_THRESHOLD=5e-8

APOE_REGION=(19, 45.0e6, 45.8e6)

PALINDROMIC=["AT", "TA", "CG", "GC"]

def read_pvar(path):
	"""chr, pos, ID, REF, ALT of a plink2 pvar."""
	return pd.read_csv(path, sep="\t", comment="#", header=None, usecols=[0, 1, 2, 3, 4], names=["chr", "pos", "ID", "REF", "ALT"])

def _significant(ch, columns, p_threshold):
	if("nlp" in columns):
		nlp=pd.to_numeric(ch[columns["nlp"]], errors="coerce")
		ch=ch[nlp>=-np.log10(p_threshold)].copy()
		ch["_p"]=np.power(10.0, -np.minimum(pd.to_numeric(ch[columns["nlp"]], errors="coerce"), 300.0))
	else:
		p=pd.to_numeric(ch[columns["p"]], errors="coerce")
		ch=ch[p<p_threshold].copy()
		ch["_p"]=pd.to_numeric(ch[columns["p"]], errors="coerce").clip(lower=1e-300)
	return ch

def read_exposure(path, columns, sep="\t", per_sd=False, n=None, p_threshold=P_THRESHOLD, chunksize=None, strict=False):
	"""Rows with p<p_threshold as chr, pos, ea, oa, eaf, beta, se, p; per_sd rescales raw-unit effects from z, frequency and n."""
	if(chunksize):
		reader=pd.read_csv(path, sep=sep, chunksize=chunksize, low_memory=False, skipinitialspace=True)
	else:
		reader=[pd.read_csv(path, sep=sep, low_memory=False, skipinitialspace=True)]
	keep=[]
	for ch in reader:
		ch.columns=[c.strip() for c in ch.columns]
		ch=_significant(ch, columns, p_threshold)
		if(len(ch) or not chunksize):
			keep.append(ch)
	d=pd.concat(keep, ignore_index=True) if chunksize else keep[0]
	if("marker" in columns):
		mk=d[columns["marker"]].astype(str).str.split(":", expand=True)
		d=d[mk[2]=="SNP"].copy()
		mk=mk.loc[d.index]
		d["chr"]=pd.to_numeric(mk[0], errors="coerce")
		d["pos"]=pd.to_numeric(mk[1], errors="coerce")
	else:
		d["chr"]=pd.to_numeric(d[columns["chr"]], errors="coerce")
		d["pos"]=pd.to_numeric(d[columns["pos"]], errors="coerce")
	eaf=pd.to_numeric(d[columns["eaf"]], errors="coerce") if columns.get("eaf") else pd.Series(np.nan, index=d.index)
	o=pd.DataFrame(dict(chr=d.chr, pos=d.pos, ea=d[columns["ea"]].astype(str).str.upper().str.strip(), oa=d[columns["oa"]].astype(str).str.upper().str.strip(),
						eaf=eaf, beta=pd.to_numeric(d[columns["beta"]], errors="coerce"), se=pd.to_numeric(d[columns["se"]], errors="coerce"), p=d["_p"]))
	if(per_sd):
		nn=float(n) if n else pd.to_numeric(d[columns["n"]], errors="coerce")
		z=o.beta / o.se
		o["beta"]=z / np.sqrt(2 * o.eaf * (1 - o.eaf) * (nn + z ** 2))
		o["se"]=o.beta / z
	if(strict):
		pal=(o.ea + o.oa).isin(PALINDROMIC)
		o=o[~(pal & o.eaf.isna())]#strand cannot be resolved without a frequency
		return o.dropna(subset=["chr", "pos", "beta", "se"]).astype({"chr": int, "pos": int})
	return o.dropna(subset=["chr", "pos", "beta"]).astype({"chr": int, "pos": int})

def read_exposure_by_rsid(path, reference_path, p_threshold=P_THRESHOLD, chunksize=2_000_000):
	"""Significant variants of a file without positions; positions and frequencies by rsID from a harmonised reference file."""
	d=pd.read_csv(path, sep="\t")
	d=d[pd.to_numeric(d.p_value, errors="coerce")<p_threshold].copy()
	rs=set(d.variant_id)
	parts=[ch[ch.variant_id.isin(rs)] for ch in pd.read_csv(reference_path, sep="\t", chunksize=chunksize,
			usecols=["variant_id", "chromosome", "base_pair_location", "effect_allele", "other_allele", "effect_allele_frequency"])]
	m=d.merge(pd.concat(parts).drop_duplicates("variant_id"), on="variant_id")
	ea, oa=m.a1.astype(str).str.upper(), m.a2.astype(str).str.upper()
	f=pd.to_numeric(m.effect_allele_frequency, errors="coerce")
	eaf=np.where((ea==m.effect_allele) & (oa==m.other_allele), f, np.where((ea==m.other_allele) & (oa==m.effect_allele), 1 - f, np.nan))
	o=pd.DataFrame(dict(chr=pd.to_numeric(m.chromosome, errors="coerce"), pos=pd.to_numeric(m.base_pair_location, errors="coerce"), ea=ea, oa=oa, eaf=eaf,
						beta=pd.to_numeric(m.beta, errors="coerce"), se=pd.to_numeric(m.standard_error, errors="coerce"), p=pd.to_numeric(m.p_value, errors="coerce").clip(lower=1e-300)))
	counts=dict(significant=len(d), mapped=len(m), consistent=int(np.isfinite(eaf).sum()))
	return o.dropna(subset=["chr", "pos", "beta", "se", "eaf"]).astype({"chr": int, "pos": int}), counts

def read_exposure_odds_ratio(path, p_threshold=P_THRESHOLD):
	"""Significant variants of an odds-ratio file without frequencies: beta=log(OR), se from p, palindromic SNPs dropped."""
	d=pd.read_csv(path, sep="\t")
	p=pd.to_numeric(d.p_value, errors="coerce")
	d=d[p<p_threshold].copy()
	p=p.loc[d.index].clip(lower=1e-300)
	b=np.log(pd.to_numeric(d.odds_ratio, errors="coerce"))
	se=b.abs() / norm.isf(p / 2)
	o=pd.DataFrame(dict(chr=pd.to_numeric(d.chromosome, errors="coerce"), pos=pd.to_numeric(d.base_pair_location, errors="coerce"), ea=d.effect_allele.astype(str).str.upper(),
						oa=d.other_allele.astype(str).str.upper(), eaf=np.nan, beta=b, se=se, p=p))
	o=o[~(o.ea + o.oa).isin(PALINDROMIC)]
	return o.replace([np.inf, -np.inf], np.nan).dropna(subset=["chr", "pos", "beta", "se"]).astype({"chr": int, "pos": int})

def read_pgs_lead_variants(path):
	"""Lead variants of a PGS Catalog hmPOS scoring file as exposure rows (log-odds weights, no se)."""
	rows=[]
	with gzip.open(path, "rt") as f:
		hdr=None
		for line in f:
			if(line.startswith("#")):
				continue
			p=line.rstrip("\n").split("\t")
			if(hdr is None):
				hdr={k: i for i, k in enumerate(p)}
				continue
			try:
				rows.append(dict(chr=int(p[hdr["hm_chr"]]), pos=int(p[hdr["hm_pos"]]), ea=p[hdr["effect_allele"]], oa=p[hdr["other_allele"]],
								eaf=float(p[hdr["allelefrequency_effect"]] or "nan"), beta=float(p[hdr["effect_weight"]]), se=np.nan, p=1e-9))
			except ValueError:
				pass
	return pd.DataFrame(rows)

def harmonise(d, pvar, region=APOE_REGION, palindromic_band=(0.42, 0.58)):
	"""Exposure SNPs matched to the panel and oriented to ALT, without the region and ambiguous palindromic SNPs."""
	d=d[d.ea.str.len().eq(1) & d.oa.str.len().eq(1) & d.ea.isin(list("ACGT")) & d.oa.isin(list("ACGT"))].copy()
	d=d[~((d.chr==region[0]) & d.pos.between(region[1], region[2]))]
	pal=(d.ea + d.oa).isin(PALINDROMIC)
	d=d[~(pal & d.eaf.between(*palindromic_band))]
	m=d.merge(pvar, on=["chr", "pos"])
	same=(m.ea==m.ALT) & (m.oa==m.REF)
	flip=(m.ea==m.REF) & (m.oa==m.ALT)
	m=m[same | flip].copy()
	fl=(m.ea==m.REF)
	m.loc[fl, "beta"]=-m.loc[fl, "beta"]
	m.loc[fl, "eaf"]=1 - m.loc[fl, "eaf"]
	return m.sort_values("p").drop_duplicates("ID")

def clump(m, prefix, plink2, pfile, keep, p1=P_THRESHOLD, r2=0.001, kb=10000, threads=8, memory=20000):
	"""plink2 LD clumping on the keep subset (1 Mb distance pruning if plink2 fails); returns rows and method label."""
	m[["ID", "p"]].rename(columns={"p": "P"}).to_csv(prefix + ".in.tsv", sep="\t", index=False)
	m[["ID"]].to_csv(prefix + ".ids", index=False, header=False)
	base=[plink2, "--pfile", pfile, "--keep", keep, "--extract", prefix + ".ids",
		"--clump", prefix + ".in.tsv", "--clump-id-field", "ID", "--clump-p-field", "P", "--clump-p1", str(p1), "--clump-p2", "1",
		"--clump-r2", str(r2), "--clump-kb", str(kb), "--threads", str(threads), "--memory", str(memory), "--out", prefix]
	for extra in (["--clump-unphased"], []):
		r=subprocess.run(base + extra, capture_output=True, text=True)
		if(r.returncode==0 and os.path.exists(prefix + ".clumps")):
			c=pd.read_csv(prefix + ".clumps", sep=r"\s+")
			idc="ID" if "ID" in c.columns else [x for x in c.columns if x.upper().endswith("ID")][0]
			return m[m.ID.isin(set(c[idc]))], "plink_r2_%s_%gMb" % (r2, kb / 1000)
	print("[%s] plink clump failed, falling back to 1 Mb distance pruning:" % os.path.basename(prefix), (r.stdout + r.stderr)[-300:].replace("\n", " "))
	keep_ids=[]
	taken={}
	for _, r_ in m.sort_values("p").iterrows():
		if(all(abs(r_.pos - q)>1_000_000 for q in taken.get(r_.chr, []))):
			keep_ids.append(r_.ID)
			taken.setdefault(r_.chr, []).append(r_.pos)
	return m[m.ID.isin(keep_ids)], "distance_1Mb"

def mean_f(sel):
	"""Mean F statistic (beta/se)^2 of an instrument set (NaN without se)."""
	return float(((sel.beta / sel.se) ** 2).mean()) if len(sel) and sel.se.notna().all() else np.nan

def read_outcome(path, ids=None, freq=False, chunksize=1_000_000):
	"""plink2 --glm output with BETA (and A1_FREQ) oriented to ALT, optionally only the variants in ids."""
	cols=["ID", "ALT", "A1", "OBS_CT", "BETA", "SE"] + (["A1_FREQ"] if freq else [])
	if(ids is None):
		o=pd.read_csv(path, sep="\t", usecols=cols)
	else:
		o=pd.concat([ch[ch.ID.isin(ids)] for ch in pd.read_csv(path, sep="\t", usecols=cols, chunksize=chunksize)])
	fl=o.A1!=o.ALT
	o.loc[fl, "BETA"]*=-1
	if(freq):
		o.loc[fl, "A1_FREQ"]=1 - o.loc[fl, "A1_FREQ"]
	return o

def ivw(be, bo, so):
	"""Inverse-variance weighted estimate with multiplicative random effects: beta, se, p, Cochran Q, Q p."""
	w=be ** 2 / so ** 2
	b=bo / be
	est=(w * b).sum() / w.sum()
	k=len(be)
	Q=(w * (b - est) ** 2).sum()
	phi=max(1.0, Q / (k - 1)) if k>1 else 1.0
	se=np.sqrt(phi / w.sum())
	return est, se, 2 * norm.sf(abs(est / se)), Q, (chi2.sf(Q, k - 1) if k>1 else np.nan)

def weighted_median_point(be, bo, so):
	b=bo / be
	w=be ** 2 / so ** 2
	o=np.argsort(b)
	b, w=b[o], w[o]
	cw=(np.cumsum(w) - 0.5 * w) / w.sum()
	j=np.searchsorted(cw, 0.5)
	if(j==0):
		return b[0]
	if(j>=len(b)):
		return b[-1]
	return b[j - 1] + (b[j] - b[j - 1]) * (0.5 - cw[j - 1]) / (cw[j] - cw[j - 1])

def weighted_median(be, se_e, bo, so, rng, B=1000):
	"""Weighted median estimate with a parametric bootstrap se (exposure effects resampled only when all se are finite)."""
	est=weighted_median_point(be, bo, so)
	bs=[]
	for _ in range(B):
		be_b=rng.normal(be, se_e) if np.isfinite(se_e).all() else be
		bs.append(weighted_median_point(be_b, rng.normal(bo, so), so))
	se=np.std(bs)
	return est, se, 2 * norm.sf(abs(est / se))

def egger(be, bo, so):
	"""MR-Egger: slope, se, p, intercept, se, p (NaN with fewer than 4 instruments)."""
	k=len(be)
	if(k<4):
		return [np.nan] * 6
	sg=np.sign(be)
	be, bo=be * sg, bo * sg
	w=1 / so ** 2
	X=np.column_stack([np.ones(k), be])
	XtW=X.T * w
	cov=np.linalg.inv(XtW @ X)
	co=cov @ (XtW @ bo)
	res=bo - X @ co
	sig=max(1.0, np.sqrt((w * res ** 2).sum() / (k - 2)))
	se=np.sqrt(np.diag(cov)) * sig
	p=2 * tdist.sf(np.abs(co / se), k - 2)
	return co[1], se[1], p[1], co[0], se[0], p[0]

def estimate(sel, outcome, rng=None, full=True, min_snps=1):
	"""IVW (and with full weighted median, MR-Egger) for one exposure-outcome pair with at least min_snps instruments."""
	d=sel.merge(outcome[["ID", "BETA", "SE"]], on="ID").dropna(subset=["BETA", "SE"])
	r=dict(n_snps=len(d))
	if(len(d)<max(min_snps, 1)):
		return r
	be, se_e, bo, so=d.beta.values, d.se.values, d.BETA.values, d.SE.values
	b1, s1, p1, Q, pq=ivw(be, bo, so)
	r.update(ivw_beta=b1, ivw_se=s1, ivw_p=p1, Q=Q, Q_p=pq)
	if(full):
		b2, s2, p2=weighted_median(be, se_e, bo, so, rng)
		b3, s3, p3, a0, sa, pa=egger(be, bo, so)
		r.update(wmedian_beta=b2, wmedian_se=s2, wmedian_p=p2, egger_beta=b3, egger_se=s3, egger_p=p3, egger_intercept=a0, egger_int_se=sa, egger_int_p=pa)
	return r

def benjamini_hochberg(p, m):
	"""Benjamini-Hochberg q-values for p with family size m."""
	p=np.asarray(p, float)
	o=np.argsort(p)
	q=np.full(len(p), np.nan)
	prev=1.0
	for rank, i in list(enumerate(o, 1))[::-1]:
		prev=min(prev, p[i] * m / rank)
		q[i]=prev
	return q

def frequency_check(sel, outcome):
	"""Number of instruments with a frequency and correlation of exposure frequency (ALT) with the panel ALT frequency."""
	d=sel.merge(outcome[["ID", "A1_FREQ"]], on="ID")
	d=d[np.isfinite(d.eaf)]
	return len(d), (float(np.corrcoef(d.eaf, d.A1_FREQ)[0, 1]) if len(d)>5 else np.nan)

def null_calibration(z, alpha=0.05):
	"""Sum of squared z over null exposures against its chi-square reference: statistic, k, critical value, p."""
	z=pd.Series(z)
	s=float((z ** 2).sum())
	k=int(z.notna().sum())
	return s, k, chi2.isf(alpha, k), chi2.sf(s, k)
