import sys

sys.path.append("../../")

import os

import argparse

import numpy as np

import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from autocurve.genetics import mr as M

from autocurve.genetics.plots import mr_scatter

parser=argparse.ArgumentParser(prog='MRScatter', description='MR scatter plots, one point per instrument (effect on the exposure vs effect on the twin hazard, oriented so the exposure effect is positive) with the IVW and weighted-median slopes, for AD liability and education.', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-g', '--outcome', type=str, required=True, action='store', help='plink2 --glm output of the twin hazard (e.g. 10-PC European setting)')
parser.add_argument('-i', '--instruments', type=str, required=True, action='store', help='folder with instruments_<exposure>.csv')
parser.add_argument('-o', '--out', type=str, required=True, action='store', help='output png')

options=parser.parse_args()

outcome=options.outcome
instruments=options.instruments
out=options.out

SURFACE="#fcfcfb"
PANELS=[("AD_liability", "Alzheimer's genetic risk", "effect on AD risk (log-odds per allele)"),
	("Education", "Years of education", "effect on education (SD per allele)")]

o=M.read_outcome(outcome)
with plt.style.context("default"):#independent of styles set by other imported packages
	fig, axes=plt.subplots(1, 2, figsize=(11.5, 4.8), facecolor=SURFACE)
	for ax, (name, title, xl) in zip(axes, PANELS):
		d=pd.read_csv(os.path.join(instruments, f"instruments_{name}.csv")).merge(o[["ID", "BETA", "SE"]], on="ID").dropna(subset=["BETA", "SE", "beta"])
		sg=np.sign(d.beta.values)
		be, bo, so=d.beta.values * sg, d.BETA.values * sg, d.SE.values
		b1, s1, p1, Q, pq=M.ivw(be, bo, so)
		bm=M.weighted_median_point(be, bo, so)
		mr_scatter(ax, be, bo, so, b1, s1, p1, bm, f"{title} ({len(d)} variants)", xl, "effect on twin hazard (SD per allele)", surface=SURFACE)
		print(name, "ivw", round(b1, 4), round(s1, 4), "median", round(bm, 4))
	fig.suptitle("Each point is one genetic variant. The slope of the line through zero is the MR estimate.", x=0.012, ha="left", fontsize=10.5, color="#52514e", y=0.995)
	fig.tight_layout(rect=(0, 0, 1, 0.96))
	fig.savefig(out, dpi=160, facecolor=SURFACE)
	print("saved", out)
