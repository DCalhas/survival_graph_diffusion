import sys

sys.path.append("../../")

import os

import pandas as pd

import torch

from autocurve.mri.datasets import pick_landmark_images

import argparse

parser=argparse.ArgumentParser(prog='TwinPETLandmarks', description='This script writes the image id lists of the landmark PET images (outcome-free): the first QC-passing flortaucipir scan per participant (ADNI: the cohort landmark of the UCB table, NACC: the first tau image) and the amyloid image nearest to it within 365 d', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-c', '--cohort', type=str, required=True, help='ADNI regional cohort (.pt with patients and their RID)', action='store')
parser.add_argument('-U', '--ucb_tau', type=str, required=True, help='UCBERKELEY_TAU_6MM.csv.gz', action='store')
parser.add_argument('-I', '--image_index', type=str, required=True, help='ADNI image index (pet_index.csv)', action='store')
parser.add_argument('-N', '--nacc_index', type=str, required=True, help='NACC image index (nacc_pet_index.csv)', action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

save_path=options.save_path
os.makedirs(save_path, exist_ok=True)

def write(name, tau, amy):
	open(os.path.join(save_path, f"landmark_iids_{name}.txt"), "w").write("\n".join(list(tau.iid) + list(amy.iid)) + "\n")
	open(os.path.join(save_path, f"landmark_iids_{name}_tau.txt"), "w").write("\n".join(list(tau.iid)) + "\n")

ucb=pd.read_csv(options.ucb_tau, usecols=["PTID", "RID", "SCANDATE", "TRACER", "qc_flag"], parse_dates=["SCANDATE"])
ucb=ucb[(ucb.TRACER=="FTP") & (ucb.qc_flag>=1)].sort_values("SCANDATE").drop_duplicates("RID")
rids={p["RID"] for p in torch.load(options.cohort, weights_only=False)["patients"]}
ucb=ucb[ucb.RID.isin(rids)]
tau, amy=pick_landmark_images(pd.read_csv(options.image_index), dict(zip(ucb.PTID, ucb.SCANDATE)))
write("adni", tau, amy)
print("ADNI cohort", len(rids), "| landmark tau images", len(tau), "| amyloid images", len(amy), "| both", len(set(tau.PTID) & set(amy.PTID)))

N=pd.read_csv(options.nacc_index)
first=N[N.family=="tau"].sort_values("acq_date").drop_duplicates("PTID")
tau, amy=pick_landmark_images(N, dict(zip(first.PTID, pd.to_datetime(first.acq_date))))
write("nacc", tau, amy)
print("NACC FTP participants", first.PTID.nunique(), "| landmark tau images", len(tau), "| amyloid images", len(amy), "| both", len(set(tau.PTID) & set(amy.PTID)))
