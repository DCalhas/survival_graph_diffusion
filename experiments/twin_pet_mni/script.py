import sys

sys.path.append("../../")

import os

import glob

import numpy as np

import pandas as pd

import nibabel as nb

import autocurve.mri.pet as pet

import argparse

parser=argparse.ArgumentParser(prog='TwinPETMNI', description='This script indexes the ADNI IDA and NACC SCAN PET downloads and takes every PET image into the MNI152 2 mm grid without a T1 (static image from the tracer window, tracer template, rigid + affine registration, SUVR with the cerebellar reference regions, regional QC), one stage at a time and idempotent per image', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-d', '--dataset', type=str, default="adni", choices=["adni", "nacc"], action='store')
parser.add_argument('-s', '--stage', type=str, required=True, choices=["index", "atlas", "static", "template", "template_mean", "pib_template", "mni"], help='template and template_mean: ADNI only (tracer templates through the T1), pib_template: NACC only (PiB template from the FBP template)', action='store')
parser.add_argument('-D', '--data_dir', type=str, required=True, help='ADNI: IDA download (pet_tau/, pet_amyloid/), NACC: NACC directory (scan_pet/)', action='store')
parser.add_argument('-Q', '--qc_csv', type=str, default=None, help='NACC SCAN PET QC table (index stage of NACC)', action='store')
parser.add_argument('-I', '--image_index', type=str, required=True, help='image index csv, written by the index stage', action='store')
parser.add_argument('-O', '--out_dir', type=str, default=None, help='processed images (static/, template_route/, suvr_mni2mm/), default data_dir', action='store')
parser.add_argument('-M', '--mni_dir', type=str, required=True, help='atlas2mm.npz, template_<tracer>.nii.gz and the FastSurfer segmentation of the MNI152 T1 (seg/)', action='store')
parser.add_argument('-T', '--pre_mri', type=str, default=None, help='ADNI T1 already affine to MNI152 (<PTID>/<date>/<series>/N4.BET.FLIRT.nii.gz), template stage', action='store')
parser.add_argument('-fsl', '--fsl_data', type=str, default=os.path.expanduser("~/fsl/data"), action='store')
parser.add_argument('-ants', '--ants_bin', type=str, default=os.path.expanduser("~/ants/bin"), action='store')
parser.add_argument('-dcm', '--dcm2niix', type=str, default=os.path.expanduser("~/mri/bin/dcm2niix"), action='store')
parser.add_argument('-F', '--fast', type=int, default=0, help='1: average the window frames without per-frame rigid realignment', action='store')
parser.add_argument('-t', '--tracers', type=str, default="FTP,FBP,FBB", action='store')
parser.add_argument('-C', '--cap', type=int, default=120, help='template visits per tracer', action='store')
parser.add_argument('-o', '--only', type=str, default=None, help='file with the image ids to process (e.g. the landmark images)', action='store')
parser.add_argument('-p', '--part', type=int, default=0, action='store')
parser.add_argument('-n', '--nparts', type=int, default=1, action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

dataset=options.dataset
stage=options.stage
out_dir=options.out_dir or options.data_dir
mni_dir=options.mni_dir
atlas_file=os.path.join(mni_dir, "atlas2mm.npz")
part=options.part
os.makedirs(options.save_path, exist_ok=True)

if(stage=="index"):
	if(dataset=="adni"):
		M=pet.adni_pet_series(options.data_dir)
		print("series", len(M), "with data", int(M.zip.notna().sum()), "by tracer:", M.tracer_code.fillna("other").value_counts().to_dict())
		S=pet.adni_pet_index(M)
	else:
		S=pet.nacc_pet_index(options.data_dir, options.qc_csv)
	S.to_csv(options.image_index, index=False)
	print(S.groupby(["family", "tracer_code"]).agg(images=("iid", "size"), participants=("PTID", "nunique")).to_string())
	if(dataset=="adni"):
		print("frames:", S.frames.value_counts().head(8).to_dict())
	sys.exit(0)

if(stage=="atlas"):
	A=pet.mni_atlas(options.fsl_data, glob.glob(os.path.join(mni_dir, "seg", "*", "mri", "aparc.DKTatlas+aseg.deep.mgz"))[0])
	np.savez_compressed(atlas_file, **A)
	print({k: int(A[k].sum()) for k in ["brain", "ref_FTP", "ref_amy"]}, "DKT labels", len(np.unique(A["dkt"])))
	sys.exit(0)

A=pet.load_atlas(atlas_file)
V=pet.read_index(options.image_index)
if(options.only):
	V=V[V.iid.isin(set(open(options.only).read().split()))]
static=lambda r: pet.static_image(r, options.data_dir, out_dir, options.dcm2niix, options.ants_bin, options.fast==1)
template=lambda tr: os.path.join(mni_dir, f"template_{tr}.nii.gz")

if(stage=="template_mean"):
	for tr in options.tracers.split(","):
		fs=sorted(glob.glob(os.path.join(out_dir, "template_route", "*", f"*_{tr}_suvr2mm.nii.gz")))
		pet.mean_template([nb.load(f).get_fdata(dtype=np.float32) for f in fs], A["affine"], template(tr))
		print(tr, "template from", len(fs))
	sys.exit(0)

if(stage=="pib_template"):
	maps=[]
	for r in V[V.tracer_code=="PIB"].drop_duplicates("PTID").sample(frac=1, random_state=0).head(60).itertuples():
		try:
			S, _=pet.suvr_template(r, A, static(r)[0], template("FBP"), options.ants_bin)
			maps.append(S)
		except Exception as e:
			print("pib template skip", r.iid, str(e)[-120:])
	if(len(maps)<20):
		sys.exit(f"PiB template: only {len(maps)} usable scans, not written")
	pet.mean_template(maps, A["affine"], template("PIB"))
	print("PIB template from", len(maps))
	sys.exit(0)

if(stage=="template"):
	V=pet.template_visits(V, options.pre_mri, options.tracers.split(","), options.cap)

V=V.iloc[part::options.nparts]
rows, fails=[], []
regional_csv=os.path.join(options.save_path, f"{dataset}_pet_regional_part{part}.csv")
for r in V.itertuples():
	try:
		if(stage=="static"):
			static(r)
		elif(stage=="template"):
			out=os.path.join(out_dir, "template_route", pet.stem(r) + "_suvr2mm.nii.gz")
			t1=pet.nearest_pre_mri(options.pre_mri, r.PTID, r.acq_date)
			if(not os.path.exists(out) and t1 is not None):
				pet.template_visit(r, A, static(r)[0], t1[0], out, options.fsl_data, options.ants_bin)
		elif(stage=="mni"):
			f, note=static(r)
			rows.append(pet.mni_visit(r, A, f, note, template(r.tracer_code), os.path.join(out_dir, "suvr_mni2mm", pet.stem(r) + "_suvr.nii.gz"), options.ants_bin))
	except Exception as e:#recorded, never silently dropped
		fails.append(dict(PTID=r.PTID, acq_date=r.acq_date, iid=r.iid, tracer=r.tracer_code, stage=stage, error=str(e)[-300:]))
	if(rows and len(rows)%20==0):
		pd.DataFrame(rows).to_csv(regional_csv, index=False)
if(rows):
	pd.DataFrame(rows).to_csv(regional_csv, index=False)
pd.DataFrame(fails).to_csv(os.path.join(options.save_path, f"{dataset}_pet_fail_{stage}_part{part}.csv"), index=False)
print(dataset, stage, "part", part, "images", len(V), "ok", len(V) - len(fails), "failed", len(fails))
