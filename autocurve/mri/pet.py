"""PET into the MNI152 2 mm grid without a per-person T1: download indices (ADNI IDA zips, NACC SCAN), static images from the tracer
uptake window, tracer templates, rigid + affine registration to the template, SUVR with tracer-specific cerebellar reference regions
and regional DKT summaries. Needs dcm2niix, ANTs and the FSL standard/atlas data."""
import os

import re

import io

import glob

import json

import shutil

import zipfile

import tempfile

import subprocess

import xml.etree.ElementTree as ET

import numpy as np

import pandas as pd

import nibabel as nb

from nibabel.processing import resample_from_to

WINDOWS={"FTP": (80, 100), "FBP": (50, 70), "FBB": (90, 110), "PIB": (40, 70)}#uptake windows in minutes
NSTATIC=4#frames kept when there is no frame timing
INF_CB=[11, 13, 14, 16, 17, 19, 20, 22, 23, 25]#FSL cerebellar atlas index + 1: L/R Crus II, VIIb, VIIIa, VIIIb, IX (no vermis, no X)
META_T=[1006, 2006, 1016, 2016, 1007, 2007, 1009, 2009, 1015, 2015, 18, 54]
FRONTAL=[1028, 1003, 1027, 1018, 1019, 1020, 1012, 1014]
CING=[1002, 1026, 1023, 1010]
PARIET=[1029, 1008, 1031, 1025]
LTEMP=[1030, 1015]
AMY_SUM=[l + h for l in FRONTAL + CING + PARIET + LTEMP for h in (0, 1000)]
ADNI_SETS={"tau": ("pet_tau", "pettau"), "amyloid": ("pet_amyloid", "petamyloid")}
NACC_TRACERS={1: "FDG", 2: "PIB", 3: "FBP", 4: "FBB", 5: "NAV", 6: "FTP", 7: "MK6240", 8: "PI2620"}

def tracer_family(tr):
	"""IDA radiopharmaceutical -> (family, tracer code); NAV4694, PiB and others -> (None, None)."""
	t=(tr or "").lower()
	if(re.search(r"av1451|av-1451|flortaucipir", t)):
		return "tau", "FTP"
	if(re.search(r"av45|av-45|florbetapir", t)):
		return "amyloid", "FBP"
	if(re.search(r"florbetaben|fbb|av1|neuraceq", t)):
		return "amyloid", "FBB"
	return None, None

def adni_pet_series(root, sets=ADNI_SETS):
	"""Every series of the IDA download (root/<dir>/<stem>_IDA_Metadata.zip, <stem>.zip, <stem>_dataset.zip) with its zip and member prefix."""
	rows=[]
	for fam, (d, stem) in sets.items():
		with zipfile.ZipFile(os.path.join(root, d, stem + "_IDA_Metadata.zip")) as z:
			for n in z.namelist():
				if(not n.endswith(".xml")):
					continue
				r=ET.parse(io.BytesIO(z.read(n))).getroot()
				g=lambda p: (r.find(p).text if r.find(p) is not None else None)
				if(g(".//imagingProtocol/imageUID") is None):
					continue
				proto={p.get("term"): p.text for p in r.iter("protocol")}
				rows.append(dict(set=fam, PTID=g(".//subjectIdentifier"), acq_date=(g(".//series/dateAcquired") or "")[:10],
					iid="I" + g(".//imagingProtocol/imageUID"), description=g(".//imagingProtocol/description"),
					tracer=proto.get("Radiopharmaceutical"), frames=proto.get("Frames"), manufacturer=proto.get("Manufacturer")))
		members={}
		for zf in (stem + ".zip", stem + "_dataset.zip"):
			with zipfile.ZipFile(os.path.join(root, d, zf)) as z:
				for n in z.namelist():
					p=n.split("/")
					if(len(p)>=6 and p[4].startswith("I")):
						members.setdefault(p[4], (os.path.join(d, zf), "/".join(p[:5]) + "/"))
		for r in rows:
			if(r["set"]==fam):
				r["zip"], r["prefix"]=members.get(r["iid"], (None, None))
	M=pd.DataFrame(rows)
	M[["family", "tracer_code"]]=M.tracer.apply(lambda t: pd.Series(tracer_family(t)))
	M["frames"]=pd.to_numeric(M.frames, errors="coerce").fillna(1)
	M["ac"]=M.description.fillna("").str.contains(r"\bAC\b|_AC_|AC_|Attenuation|Coreg", regex=True)
	return M

def adni_pet_index(M):
	"""One series per participant, date and tracer family: attenuation corrected first, then more frames, then the smallest image id."""
	return M[M.zip.notna() & M.family.notna()].sort_values(["PTID", "acq_date", "family", "ac", "frames", "iid"],
		ascending=[True, True, True, False, False, True], kind="stable").drop_duplicates(["PTID", "acq_date", "family"])

def nacc_pet_index(nacc_dir, qc_csv, scan_dir="scan_pet"):
	"""NACC SCAN PET with a raw file: flortaucipir and the amyloid scans (PiB, FBP, FBB) of participants with a flortaucipir scan, one
	series per participant, date and family. zip is the absolute path of the SCAN file, prefix is empty."""
	qc=pd.read_csv(qc_csv)
	qc["uid"]=pd.to_numeric(qc.LONIUID.astype(str).str.lstrip("I"), errors="coerce")
	files={}
	for f in os.listdir(os.path.join(nacc_dir, scan_dir)):
		m=re.match(r"SCAN_(NACC\d+)_I(\d+)_", f)
		if(m):
			files[int(m.group(2))]=os.path.join(nacc_dir, scan_dir, f)
	Q=qc[qc.uid.isin(files)].copy()
	Q["tracer_code"]=Q.RADIOTRACER.map(NACC_TRACERS)
	Q=Q[Q.tracer_code.isin(["FTP", "PIB", "FBP", "FBB"])]
	Q=Q[Q.NACCID.isin(set(Q[Q.tracer_code=="FTP"].NACCID))]
	Q["family"]=np.where(Q.tracer_code=="FTP", "tau", "amyloid")
	S=pd.DataFrame(dict(PTID=Q.NACCID, acq_date=pd.to_datetime(Q.SCANDATE).dt.strftime("%Y-%m-%d"), iid="I" + Q.uid.astype(int).astype(str),
		tracer_code=Q.tracer_code, family=Q.family, zip=Q.uid.map(files), prefix=""))
	return S.sort_values(["family", "PTID", "acq_date", "iid"], ascending=[False, True, True, True], kind="stable").drop_duplicates(["PTID", "acq_date", "family"])

def read_index(path):
	"""Image index (adni_pet_index / nacc_pet_index csv); an empty zip prefix stays "" (not NaN)."""
	return pd.read_csv(path, dtype={"prefix": str}).fillna({"prefix": ""}).reset_index(drop=True)

def stem(r):
	return os.path.join(r.PTID, f"{r.acq_date}_{r.iid}_{r.tracer_code}")

def ants(cmd, ants_bin, threads=4):
	p=subprocess.run([os.path.join(ants_bin, cmd[0])] + cmd[1:], env=dict(os.environ, ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=str(threads)),
		capture_output=True, text=True)
	if(p.returncode):
		raise RuntimeError(p.stderr[-1500:])

def mni_atlas(fsl_data, seg):
	"""MNI152 2 mm brain mask, DKT labels (FastSurfer aparc.DKTatlas+aseg of the MNI152 T1) and reference regions: ref_FTP = inferior
	cerebellar grey (FSL cerebellar atlas, MNIflirt maxprob 25 %), ref_amy = whole cerebellum (atlas + FastSurfer labels 7, 8, 46, 47)."""
	ref=nb.load(os.path.join(fsl_data, "standard", "MNI152_T1_2mm_brain_mask.nii.gz"))
	dkt=np.asarray(resample_from_to(nb.load(seg), ref, order=0).dataobj).astype(np.int32)
	cb=np.asarray(resample_from_to(nb.load(os.path.join(fsl_data, "atlases", "Cerebellum", "Cerebellum-MNIflirt-maxprob-thr25-1mm.nii.gz")), ref, order=0).dataobj).astype(np.int32)
	brain=np.asarray(ref.dataobj)>0
	return dict(dkt=dkt, affine=ref.affine, brain=brain, ref_FTP=np.isin(cb, INF_CB) & brain, ref_amy=((cb>0) | np.isin(dkt, [7, 8, 46, 47])) & brain)

def load_atlas(path):
	A=np.load(path)
	return {k: A[k] for k in A.files}

def select_frames(n, j, tracer, windows=WINDOWS, nstatic=NSTATIC):
	"""Frames of an n-frame series inside the tracer window (30 s tolerance) from the dcm2niix sidecar j, else the last nstatic frames."""
	keep, note=list(range(n)), "all frames"
	if(j is not None):
		st, du=j.get("FrameTimesStart"), j.get("FrameDuration")
		if(st and du and len(st)==n):
			w0, w1=windows[tracer]
			du=[x / 1000 if x>1000 else x for x in du]
			sel=[k for k in range(len(st)) if st[k]>=w0 * 60 - 30 and st[k] + du[k]<=w1 * 60 + 30]
			if(sel):
				keep, note=sel, f"window frames {len(sel)}/{len(st)}"
	if(note=="all frames" and n>nstatic):
		keep, note=list(range(n - nstatic, n)), f"last {nstatic} of {n} frames (no timing)"
	return keep, note

def realign_mean(d, affine, tmp, ants_bin):
	"""Each frame rigidly registered (MI) to the mean frame, then averaged."""
	mean=os.path.join(tmp, "mean.nii.gz")
	nb.save(nb.Nifti1Image(d.mean(3), affine), mean)
	frames=[]
	for k in range(d.shape[3]):
		fk=os.path.join(tmp, f"f{k}.nii.gz")
		nb.save(nb.Nifti1Image(d[..., k], affine), fk)
		ants(["antsRegistration", "-d", "3", "--float", "1", "-o", f"[{tmp}/r{k}_,{tmp}/r{k}.nii.gz]", "-n", "Linear", "-r", f"[{mean},{fk},1]",
			"-t", "Rigid[0.1]", "-m", f"MI[{mean},{fk},1,32,Regular,0.5]", "-c", "[200x100x50,1e-6,10]", "-f", "4x2x1", "-s", "2x1x0vox"], ants_bin)
		frames.append(nb.load(f"{tmp}/r{k}.nii.gz").get_fdata(dtype=np.float32))
	return np.mean(frames, axis=0)

def static_image(r, zip_root, out_root, dcm2niix, ants_bin, fast=False, windows=WINDOWS):
	"""Static image of one series (r: index row): DICOM from the zip -> dcm2niix -> window frames, realigned to their mean and averaged
	(fast: plain average). Written once to out_root/static/<stem>_static.nii.gz with a json note; returns (path, note)."""
	f=os.path.join(out_root, "static", stem(r) + "_static.nii.gz")
	if(os.path.exists(f)):
		return f, json.load(open(f[:-len(".nii.gz")] + ".json"))["note"]
	os.makedirs(os.path.dirname(f), exist_ok=True)
	tmp=tempfile.mkdtemp(dir=os.environ.get("SLURM_TMPDIR", "/tmp"))
	try:
		with zipfile.ZipFile(os.path.join(zip_root, r.zip)) as z:
			for n in z.namelist():
				if(n.startswith(r.prefix) and not n.endswith("/")):
					z.extract(n, os.path.join(tmp, "dcm"))
		p=subprocess.run([dcm2niix, "-z", "y", "-b", "y", "-ba", "y", "-f", "pet", "-o", tmp, os.path.join(tmp, "dcm", r.prefix)], capture_output=True, text=True)
		made=sorted(glob.glob(os.path.join(tmp, "pet*.nii.gz")), key=os.path.getsize)
		if(not made):
			raise RuntimeError("dcm2niix: " + p.stderr[-300:])
		img=nb.load(made[-1])
		d=img.get_fdata(dtype=np.float32)
		js=made[-1][:-len(".nii.gz")] + ".json"
		note="single frame"
		if(d.ndim==4 and d.shape[3]>1):
			keep, note=select_frames(d.shape[3], json.load(open(js)) if os.path.exists(js) else None, r.tracer_code, windows)
			d=d[..., keep]
			if(fast and d.shape[3]>1):
				d=d.mean(3)
				note+=" (fast: no frame realignment)"
			elif(d.shape[3]>1):
				d=realign_mean(d, img.affine, tmp, ants_bin)
			else:
				d=d[..., 0]
		elif(d.ndim==4):
			d=d[..., 0]
		nb.save(nb.Nifti1Image(d.astype(np.float32), img.affine), f)
		json.dump({"note": note, "iid": r.iid}, open(f[:-len(".nii.gz")] + ".json", "w"))
		return f, note
	finally:
		shutil.rmtree(tmp, ignore_errors=True)

def to_suvr(warped, tracer, A):
	"""SUVR inside the brain mask: flortaucipir / inferior cerebellar grey, amyloid tracers / whole cerebellum. Returns (SUVR, reference)."""
	P=nb.load(warped).get_fdata(dtype=np.float32)
	ref=float(P[A["ref_FTP"] if tracer=="FTP" else A["ref_amy"]].mean())
	return np.where(A["brain"], P / ref, 0.).astype(np.float32), ref

def register_affine(pet, tpl, out, tmp, ants_bin):
	"""Rigid then affine MI registration of a static PET to a template, linear resampling on the template grid."""
	ants(["antsRegistration", "-d", "3", "--float", "1", "-o", f"[{tmp}/a_]", "-n", "Linear", "-r", f"[{tpl},{pet},1]",
		"-t", "Rigid[0.1]", "-m", f"MI[{tpl},{pet},1,32,Regular,0.5]", "-c", "[1000x500x250,1e-6,10]", "-f", "4x2x1", "-s", "2x1x0vox",
		"-t", "Affine[0.1]", "-m", f"MI[{tpl},{pet},1,32,Regular,0.5]", "-c", "[1000x500x250,1e-6,10]", "-f", "4x2x1", "-s", "2x1x0vox"], ants_bin)
	ants(["antsApplyTransforms", "-d", "3", "-i", pet, "-r", tpl, "-t", f"{tmp}/a_0GenericAffine.mat", "-n", "Linear", "-o", out], ants_bin)

def register_t1(pet, t1, mni2mm, out, tmp, ants_bin):
	"""Rigid MI registration of a static PET to a T1 already in MNI space, linear resampling on the MNI152 2 mm grid."""
	ants(["antsRegistration", "-d", "3", "--float", "1", "-o", f"[{tmp}/c_]", "-n", "Linear", "-r", f"[{t1},{pet},1]",
		"-t", "Rigid[0.1]", "-m", f"MI[{t1},{pet},1,32,Regular,0.5]", "-c", "[1000x500x250x0,1e-6,10]", "-f", "8x4x2x1", "-s", "3x2x1x0vox"], ants_bin)
	ants(["antsApplyTransforms", "-d", "3", "-i", pet, "-r", mni2mm, "-t", f"{tmp}/c_0GenericAffine.mat", "-n", "Linear", "-o", out], ants_bin)

def nearest_pre_mri(pre_mri, ptid, date, maxgap=365):
	"""(path, gap in days) of the participant's MNI-registered T1 (pre_mri/<PTID>/<date...>/*/N4.BET.FLIRT.nii.gz) nearest to date, or None."""
	best=None
	for f in glob.glob(os.path.join(pre_mri, ptid, "*", "*", "N4.BET.FLIRT.nii.gz")):
		g=abs((pd.Timestamp(f.split("/")[-3][:10]) - pd.Timestamp(date)).days)
		if(g<=maxgap and (best is None or g<best[1])):
			best=(f, g)
	return best

def template_visits(V, pre_mri, tracers, cap=120):
	"""Template visits: the first visit per participant and tracer with a T1 within 365 d, up to cap per tracer (random_state 0)."""
	V=V.sort_values(["tracer_code", "PTID", "acq_date"]).drop_duplicates(["tracer_code", "PTID"])
	V=V[[nearest_pre_mri(pre_mri, r.PTID, r.acq_date) is not None for r in V.itertuples()]]
	V=V[V.tracer_code.isin(tracers)]
	return V.groupby("tracer_code", group_keys=False).apply(lambda g: g.sample(min(len(g), cap), random_state=0))

def template_visit(r, A, pet, t1, out, fsl_data, ants_bin):
	"""SUVR of one template visit in MNI 2 mm through its T1 (written once to out)."""
	if(os.path.exists(out)):
		return out
	os.makedirs(os.path.dirname(out), exist_ok=True)
	tmp=tempfile.mkdtemp(dir=os.environ.get("SLURM_TMPDIR", "/tmp"))
	try:
		register_t1(pet, t1, os.path.join(fsl_data, "standard", "MNI152_T1_2mm_brain.nii.gz"), f"{tmp}/w.nii.gz", tmp, ants_bin)
		S, _=to_suvr(f"{tmp}/w.nii.gz", r.tracer_code, A)
		nb.save(nb.Nifti1Image(S, A["affine"]), out)
		return out
	finally:
		shutil.rmtree(tmp, ignore_errors=True)

def suvr_template(r, A, pet, tpl, ants_bin):
	"""SUVR map of a static PET registered to a tracer template (in memory)."""
	tmp=tempfile.mkdtemp(dir=os.environ.get("SLURM_TMPDIR", "/tmp"))
	try:
		register_affine(pet, tpl, f"{tmp}/w.nii.gz", tmp, ants_bin)
		return to_suvr(f"{tmp}/w.nii.gz", r.tracer_code, A)
	finally:
		shutil.rmtree(tmp, ignore_errors=True)

def regional(S, T, A):
	"""Regional QC of an MNI SUVR map S: correlation with the tracer template T in the brain mask, meta-temporal and amyloid-summary
	composites and the mean SUVR of every cortical DKT label."""
	m=A["brain"]
	row=dict(ncc_template=float(np.corrcoef(S[m], T[m])[0, 1]), meta_temporal=float(S[np.isin(A["dkt"], META_T)].mean()), amy_summary=float(S[np.isin(A["dkt"], AMY_SUM)].mean()))
	row.update({f"dkt{l}": float(S[A["dkt"]==l].mean()) for l in np.unique(A["dkt"]) if l>=1000})
	return row

def mni_visit(r, A, pet, note, tpl, out, ants_bin):
	"""SUVR map of one visit in MNI 2 mm through its tracer template (written once to out) and its regional QC row."""
	if(not os.path.exists(out)):
		os.makedirs(os.path.dirname(out), exist_ok=True)
		S, _=suvr_template(r, A, pet, tpl, ants_bin)
		nb.save(nb.Nifti1Image(S, A["affine"]), out)
	S=nb.load(out).get_fdata(dtype=np.float32)
	row=dict(PTID=r.PTID, acq_date=r.acq_date, iid=r.iid, tracer=r.tracer_code, note=note)
	row.update(regional(S, nb.load(tpl).get_fdata(dtype=np.float32), A))
	return row

def mean_template(maps, affine, out):
	M=np.mean(maps, axis=0)
	nb.save(nb.Nifti1Image(M.astype(np.float32), affine), out)
