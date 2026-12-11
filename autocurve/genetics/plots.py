import glob

import os

import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

from scipy.stats import chi2

def lambda_gc(p):
	"""Genomic-control inflation factor of 1-df p-values."""
	return float(np.median(chi2.isf(p, 1)) / chi2.isf(0.5, 1))

def manhattan(df, title, path):
	"""Manhattan plot of a GWAS table sorted by #CHROM, POS, with 5e-8 and 1e-5 lines."""
	x, off, ticks=[], 0, []
	for c, grp in df.groupby("#CHROM"):
		x.append(grp.POS.values + off)
		ticks.append(off + grp.POS.values.mean())
		off+=grp.POS.max() + 1e6
	xall=np.concatenate(x)
	with plt.style.context("default"):#independent of styles set by other imported packages
		fig, ax=plt.subplots(figsize=(12, 4))
		colors=np.where(df["#CHROM"] % 2==0, "#4C72B0", "#99AABB")
		ax.scatter(xall, -np.log10(df.P), s=2, c=colors, rasterized=True)
		ax.axhline(-np.log10(5e-8), color="r", lw=0.7)
		ax.axhline(-np.log10(1e-5), color="orange", lw=0.7, ls="--")
		ax.set_xticks(ticks)
		ax.set_xticklabels(df["#CHROM"].unique(), fontsize=7)
		ax.set_xlabel("chromosome")
		ax.set_ylabel("-log10 p")
		ax.set_title(title)
		fig.tight_layout()
		fig.savefig(path, dpi=150)
		plt.close(fig)

def qq(p, title, path):
	"""QQ plot of p-values against the uniform."""
	p=np.sort(p)
	exp=-np.log10((np.arange(1, len(p) + 1) - 0.5) / len(p))
	with plt.style.context("default"):
		fig, ax=plt.subplots(figsize=(4, 4))
		ax.plot(exp, -np.log10(p), ".", ms=2)
		ax.plot([0, exp.max()], [0, exp.max()], "r-", lw=0.7)
		ax.set_xlabel("expected -log10 p")
		ax.set_ylabel("observed")
		ax.set_title(title)
		fig.tight_layout()
		fig.savefig(path, dpi=150)
		plt.close(fig)

def summarise_gwas(glm_dir, out_dir=None, top_p=1e-5, region=(19, 45300000, 45550000)):
	"""Lambda, top hits (p<top_p), Manhattan and QQ plots for every gwas.<pheno>.glm.linear in glm_dir; returns the summary table."""
	out_dir=out_dir or glm_dir
	os.makedirs(out_dir, exist_ok=True)
	summary=[]
	for f in sorted(glob.glob(os.path.join(glm_dir, "gwas.*.glm.linear"))):
		name=os.path.basename(f).split(".")[1]
		df=pd.read_csv(f, sep="\t", usecols=["#CHROM", "POS", "ID", "A1_FREQ", "OBS_CT", "BETA", "SE", "P"])
		df=df.dropna(subset=["P"])
		lam=lambda_gc(df.P)
		top=df[df.P<top_p].sort_values("P")
		top.to_csv(os.path.join(out_dir, f"top_{name}.csv"), index=False)
		reg=df[(df["#CHROM"]==region[0]) & (df.POS.between(region[1], region[2]))]
		summary.append(dict(pheno=name, n=int(df.OBS_CT.max()), n_variants=len(df), lambda_gc=round(lam, 4),
							n_p_lt_1e5=len(top), n_gw_sig=int((df.P<5e-8).sum()), apoe_region_min_p=float(reg.P.min()) if len(reg) else np.nan))
		df=df.sort_values(["#CHROM", "POS"])
		manhattan(df, f"{name}  (lambda={lam:.3f})", os.path.join(out_dir, f"manhattan_{name}.png"))
		qq(df.P.values, f"{name}  lambda={lam:.3f}", os.path.join(out_dir, f"qq_{name}.png"))
	summary=pd.DataFrame(summary)
	summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
	return summary

def mr_scatter(ax, be, bo, so, b_ivw, s_ivw, p_ivw, b_median, title, xlabel, ylabel, ink="#0b0b0b", muted="#52514e", line_ivw="#2a78d6", line_median="#eb6834", surface="#fcfcfb"):
	"""Instrument effects on exposure vs outcome with the IVW and weighted-median slopes through zero (axes created by the caller)."""
	ax.set_facecolor(surface)
	ax.errorbar(be, bo, yerr=so, fmt="none", ecolor="#c9c8c2", elinewidth=0.7, zorder=1)
	ax.scatter(be, bo, s=22, color=muted, edgecolor=surface, linewidth=0.8, zorder=2)
	xs=np.array([0, be.max() * 1.05])
	ax.plot(xs, b_ivw * xs, color=line_ivw, lw=2, zorder=3, label=f"IVW slope = {b_ivw:.2f} (se {s_ivw:.2f}, p = {p_ivw:.1g})")
	ax.plot(xs, b_median * xs, color=line_median, lw=2, ls=(0, (5, 3)), zorder=3, label=f"weighted median slope = {b_median:.2f}")
	ax.axhline(0, color="#b5b4ae", lw=0.8, zorder=0)
	ax.set_xlim(0, be.max() * 1.08)
	ax.set_title(title, loc="left", fontsize=12, color=ink, pad=10)
	ax.set_xlabel(xlabel, color=muted, fontsize=10)
	ax.set_ylabel(ylabel, color=muted, fontsize=10)
	ax.tick_params(colors=muted, labelsize=9)
	for k, sp in ax.spines.items():
		if(k in ("top", "right")):
			sp.set_visible(False)
		else:
			sp.set_color("#b5b4ae")
	ax.legend(loc="upper left", frameon=False, fontsize=9.5, labelcolor=ink)
