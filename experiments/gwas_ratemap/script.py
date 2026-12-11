import sys

sys.path.append("../../")

import os

import argparse

import numpy as np

import pandas as pd

from autocurve.genetics.phenotypes import panel_samples, read_eigenvec, pc_columns, trim_pcs, add_array_dummies, rank_int, nonconstant, write_plink, masked

parser=argparse.ArgumentParser(prog='GWASRateMap', description='Builds the plink2 files of the GWAS of the regional rate-map phenotypes: rank-inverse-normal tau and volume rates and the first two pattern PCs of each map; covariate sets A1 (age, sex, PC1-10, array, APOE e4), A2 (A1 + landmark tau and Centiloid) and A4 (A1 without e4).', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-p', '--panel', type=str, required=True, action='store', help='panel folder (all.psam, king.king.cutoff.in.id, pca.eigenvec, array_batch.tsv)')
parser.add_argument('-R', '--ratemap', type=str, required=True, action='store', help='folder with ratemap_pheno_rid.tsv and ratemap_maps.npz')
parser.add_argument('-t', '--twin_pheno', type=str, required=True, action='store', help='twin_pheno_rid.tsv')
parser.add_argument('-f', '--features', type=str, required=True, action='store', help='landmark feature table with RID, age, female, apoe4')
parser.add_argument('-o', '--out', type=str, required=True, action='store')
parser.add_argument('-k', '--keep', type=str, default=None, action='store', help='optional keep list (e.g. European subset)')
parser.add_argument('-e', '--eigenvec', type=str, default=None, action='store', help='optional eigenvec replacing the panel PCs')

options=parser.parse_args()

panel=options.panel
ratemap=options.ratemap
twin_pheno=options.twin_pheno
features=options.features
out=options.out
keep=options.keep
eigenvec=options.eigenvec or os.path.join(panel, "pca.eigenvec")

os.makedirs(out, exist_ok=True)

df=panel_samples(panel, keep)
rm=pd.read_csv(os.path.join(ratemap, "ratemap_pheno_rid.tsv"), sep="\t")[["RID", "rm_tau", "rm_vol"]]
tw=pd.read_csv(twin_pheno, sep="\t")[["RID", "logh0_oof", "mt_tau0", "centiloid"]]
df=df.merge(rm, on="RID").merge(tw, on="RID").dropna(subset=["rm_tau", "logh0_oof"])
df=df.merge(pd.read_csv(features)[["RID", "age", "female", "apoe4"]], on="RID").dropna(subset=["age", "female"])

ev=read_eigenvec(eigenvec)
pcs=pc_columns(ev, 10)
df=df.merge(ev[["IID"] + pcs], on="IID")
df=trim_pcs(df, pcs[:4])

df, arr_cols=add_array_dummies(df, os.path.join(panel, "array_batch.tsv"), dtype=int)
arr_cols=nonconstant(df, arr_cols)

#pattern phenotypes: first two PCs of the maps after removing each participant's regional mean
Z=np.load(os.path.join(ratemap, "ratemap_maps.npz"))
pos={int(r): i for i, r in enumerate(Z["rid"])}
mp=Z["maps"][[pos[r] for r in df.RID]]
phenos=["rm_tau", "rm_vol"]
for j, nm in enumerate(["tau", "vol"]):
	w=mp[:, j] - mp[:, j].mean(1, keepdims=True)
	w=w - w.mean(0)
	U, sv, _=np.linalg.svd(w, full_matrices=False)
	ve=sv ** 2 / (sv ** 2).sum()
	for k in range(2):
		df[f"rm_{nm}_pc{k + 1}"]=U[:, k] * sv[k]
		phenos.append(f"rm_{nm}_pc{k + 1}")
	print(f"pattern PCs {nm}: variance explained PC1 {ve[0]:.3f}, PC2 {ve[1]:.3f}")
for p in phenos:
	df[p + "_int"]=rank_int(df[p])
df["mt_tau0_cov"]=rank_int(df["mt_tau0"])
df["centiloid_cov"]=rank_int(df["centiloid"])

nmiss=int(df.apoe4.isna().sum())
df["apoe4_missing"]=df.apoe4.isna().astype(int)
df["apoe4"]=df.apoe4.fillna(df.apoe4.median())
e4=["apoe4"] + (["apoe4_missing"] if nmiss>=5 else [])#missing indicator only when not negligible

print("analysis sample n =", masked(len(df)), "; e4 missing in the feature table:", masked(nmiss))
print("pairwise r (analysis sample):")
print(df[["rm_tau", "rm_vol", "mt_tau0", "centiloid", "logh0_oof", "age", "apoe4"]].corr().round(3).to_string())

write_plink(df, [p + "_int" for p in phenos], os.path.join(out, "pheno.plink"))
base=["age", "female"] + pcs + arr_cols
for tag, cols in [("A1", base + e4), ("A2", base + e4 + ["mt_tau0_cov", "centiloid_cov"]), ("A4", base)]:
	write_plink(df, cols, os.path.join(out, f"covar_{tag}.plink"))
