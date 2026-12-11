import sys

sys.path.append("../../")

import os

import numpy as np

import pandas as pd

import torch

import warnings
warnings.filterwarnings("ignore")

import autocurve.mri.datasets as datasets

import autocurve.multiomics as multiomics

import argparse

parser=argparse.ArgumentParser(prog='TwinCohort', description='This script builds the ADNI and NACC regional PET cohorts of the rate-map ODE (time to the next CDR stage from the first tau PET landmark), their strictly pre-landmark participant features and the landmark-time plasma of ADNI', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-r', '--raw_dir', type=str, required=True, help='ADNI tables: UCBERKELEY_TAU_6MM, UCBERKELEY_AMY_6MM, CDR, PTDEMOG, APOERES, ADSP_PHC_T1_FS (csv.gz)', action='store')
parser.add_argument('-n', '--nacc_dir', type=str, required=True, help='NACC UDS and SCAN tables', action='store')
parser.add_argument('-g', '--graph', type=str, required=True, help='DK68 cortical surface graph (npz with W and nodes)', action='store')
parser.add_argument('-p', '--plasma_csv', type=str, required=True, help='UPENN_PLASMA_FUJIREBIO_QUANTERIX.csv', action='store')
parser.add_argument('-o', '--outcome', type=str, default="dementia", choices=["dementia", "stage"], action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

raw_dir=options.raw_dir
nacc_dir=options.nacc_dir
graph=options.graph
plasma_csv=options.plasma_csv
nxt=datasets.NEXT_DEMENTIA if options.outcome=="dementia" else datasets.NEXT_STAGE
save_path=options.save_path

mask=lambda k: "<11" if 0<k<11 else k

adni=datasets.build_adni_regional(raw_dir, graph, nxt)
torch.save(adni, os.path.join(save_path, "regional_adni.pt"))
P=adni["patients"]
print("ADNI participants", len(P), "events", mask(sum(p["event"] for p in P)), "exclusions", adni["exclusions"])
for s0 in nxt:
	Q=[p for p in P if p["stage"]==s0]
	print("  landmark CDR", s0, "n", mask(len(Q)), "events", mask(sum(p["event"] for p in Q)))
print("amyloid SUVR->CL fits (slope, intercept, r):", {k: tuple(round(v, 3) for v in f) for k, f in adni["amy_fit"].items()})

nacc=datasets.build_nacc_regional(nacc_dir, graph, adni["amy_fit"]["FBP"], nxt)
torch.save(nacc, os.path.join(save_path, "regional_nacc.pt"))
PN=nacc["patients"]
print("NACC participants", len(PN), "events", mask(sum(p["event"] for p in PN)), "exclusions", nacc["exclusions"])
print("with follow-up tau", mask(sum(len(p["t_tau"])>0 for p in PN)), "amyloid", mask(sum(len(p["t_amy"])>0 for p in PN)), "volume", mask(sum(len(p["t_vol"])>0 for p in PN)))

for name, F in [("adni", datasets.landmark_features_adni(P, raw_dir)), ("nacc", datasets.landmark_features_nacc(PN, nacc_dir))]:
	F.to_csv(os.path.join(save_path, f"feat_landmark_{name}.csv"), index=False)
	print(name, "feature coverage", F[datasets.FEATURE_COLS[:-2]].notna().mean().round(2).to_dict())

T=multiomics.landmark_plasma([int(p["RID"]) for p in P], plasma_csv, os.path.join(raw_dir, "UCBERKELEY_TAU_6MM.csv.gz"))
T.to_csv(os.path.join(save_path, "plasma_landmark_adni.csv"), index=False)
print(f"{mask(len(T))} of {len(P)} ADNI participants with a plasma sample within 24 months before the landmark")
