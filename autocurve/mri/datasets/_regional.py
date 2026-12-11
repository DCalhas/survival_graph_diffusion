"""Regional PET cohorts (ADNI UC Berkeley tables, NACC SCAN tables) for the time to the next CDR stage from the first tau PET
landmark, and strictly pre-landmark participant features."""
import os

import numpy as np

import pandas as pd

BOX=["CDMEMORY", "CDORIENT", "CDJUDGE", "CDCOMMUN", "CDHOME", "CDCARE"]
BOX_NACC=["MEMORY", "ORIENT", "JUDGMENT", "COMMUN", "HOMEHOBB", "PERSCARE"]
VALID_NACC={0., 0.5, 1., 2., 3.}
YEAR=365.25
NEXT_DEMENTIA={0.0: 1.0, 0.5: 1.0}#time to dementia (confirmed CDR >= 1) from CDR 0 or 0.5
NEXT_STAGE={0.0: 0.5, 0.5: 1.0}#time to the next CDR stage
FEATURE_COLS=["age", "female", "apoe4", "cdr_global", "cdr_sb"] + [f"cdr_box{i}" for i in range(6)] + ["meta_temporal", "centiloid", "log_hippo", "log_vent", "cdr_gap_days", "mri_gap_days"]

def dk_columns(nodes, kind):
	return ["CTX_%s_%s_%s" % (n[:2].upper(), n[3:].upper(), kind) for n in nodes]

def amyloid_fbp_equivalent(amy, cols):
	"""Per-tracer linear SUVR -> Centiloid from UCB's own columns, then Centiloid -> florbetapir SUVR, applied to every regional SUVR."""
	fit={}
	for tr, g in amy.dropna(subset=["SUMMARY_SUVR", "CENTILOIDS"]).groupby("TRACER"):
		a, b=np.polyfit(g.SUMMARY_SUVR, g.CENTILOIDS, 1)
		fit[tr]=(a, b, float(np.corrcoef(g.SUMMARY_SUVR, g.CENTILOIDS)[0, 1]))
	a_f, b_f, _=fit["FBP"]
	out=amy.copy()
	for tr, (a, b, _) in fit.items():
		m=out.TRACER==tr
		out.loc[m, cols]=((a * out.loc[m, cols] + b) - b_f) / a_f
	return out, fit

def events(s, t0, nxt=NEXT_DEMENTIA):
	"""s: CDR visits of one participant (sorted, VISDATE, CDGLOBAL), t0: landmark scan date. Returns (L, R, event, landmark row, s0) in
	years from t0, or the exclusion reason (str)."""
	d=(s.VISDATE - t0).dt.days.values
	g=s.CDGLOBAL.values.astype(float)
	before, after=np.where((d>=-180) & (d<=0))[0], np.where((d>0) & (d<=30))[0]
	if(len(before)):
		near=before[-1]
	elif(len(after)):
		near=after[0]
	else:
		return "no_landmark_cdr"
	s0=g[near]
	if(s0 not in nxt):
		return "stage_not_0_or_05"
	if((g[:near]>s0).sum()>=2):
		return "reverter"
	f=np.arange(near + 1, len(g))
	f=f[d[f]>0]
	if(not (d[f]>90).any()):
		return "no_followup"
	t, up=d[f] / YEAR, g[f]>=nxt[s0]
	for k in range(len(f)):
		if(up[k] and up[k:].sum()>=2):
			return (t[k - 1] if k>0 else 0.), t[k], True, near, s0
	if(up[-1]):
		return (t[-2] if len(t)>1 else 0.), np.nan, False, near, s0
	return t[-1], np.nan, False, near, s0

def build_adni_regional(raw_dir, graph_npz, nxt=NEXT_DEMENTIA):
	"""ADNI cohort from UCBERKELEY_TAU_6MM, UCBERKELEY_AMY_6MM, CDR and PTDEMOG (csv.gz in raw_dir) and the DK68 surface graph.
	Returns {"patients", "nodes", "W", "amy_fit", "exclusions"}."""
	G=np.load(graph_npz, allow_pickle=True)
	nodes=[str(n) for n in G["nodes"]]
	sv, vv=dk_columns(nodes, "SUVR"), dk_columns(nodes, "VOLUME")
	tau=pd.read_csv(os.path.join(raw_dir, "UCBERKELEY_TAU_6MM.csv.gz"), parse_dates=["SCANDATE"])
	tau=tau[(tau.TRACER=="FTP") & (tau.qc_flag>=1)].sort_values(["RID", "SCANDATE"])
	amy=pd.read_csv(os.path.join(raw_dir, "UCBERKELEY_AMY_6MM.csv.gz"), parse_dates=["SCANDATE"])
	amy=amy[(amy.qc_flag>=1) & amy.TRACER.isin(["FBP", "FBB"])]
	amy, fit=amyloid_fbp_equivalent(amy, sv)
	cdr=pd.read_csv(os.path.join(raw_dir, "CDR.csv.gz"), parse_dates=["VISDATE"]).dropna(subset=["VISDATE", "CDGLOBAL"])
	cdr=cdr[cdr.CDGLOBAL>=0].sort_values(["RID", "VISDATE"])
	cdr_rids=set(cdr.RID)
	dem=pd.read_csv(os.path.join(raw_dir, "PTDEMOG.csv.gz")).dropna(subset=["PTDOBYY"]).groupby("RID").first()
	dem["byear"]=pd.to_datetime(dem.PTDOBYY).dt.year
	P, excl=[], {k: 0 for k in ["no_cdr", "no_landmark_cdr", "stage_not_0_or_05", "reverter", "no_followup", "censored_at_0", "no_amyloid", "missing_inputs"]}
	for rid, tg in tau.groupby("RID"):
		lm=tg.iloc[0]
		t0=lm.SCANDATE
		e=events(cdr[cdr.RID==rid], t0, nxt) if rid in cdr_rids else "no_cdr"
		if(isinstance(e, str)):
			excl[e]+=1
			continue
		L, R, ev, near, s0=e
		if(not ev and L==0):
			excl["censored_at_0"]+=1
			continue
		ag=amy[amy.RID==rid]
		gap=(ag.SCANDATE - t0).dt.days
		if(not (gap.abs()<=365).any()):
			excl["no_amyloid"]+=1
			continue
		a0=ag.loc[gap.abs().idxmin()]
		c=cdr[cdr.RID==rid].iloc[near]
		x=np.r_[c[BOX].values.astype(float), t0.year - dem.byear.get(rid, np.nan), float(dem.PTGENDER.get(rid, "")=="Female"), s0]
		tau0, amy0, v0=lm[sv].values.astype(float) - 1, a0[sv].values.astype(float) - 1, lm[vv].values.astype(float)
		if(not (np.isfinite(x).all() and np.isfinite(tau0).all() and np.isfinite(amy0).all() and (v0>0).all())):
			excl["missing_inputs"]+=1
			continue
		ft, fa=tg.iloc[1:], ag[ag.SCANDATE>t0]
		P.append(dict(RID=int(rid), stage=s0, L=float(L), R=float(R), event=bool(ev), x_clin=x, tau0=tau0, amy0=amy0,
			meta_temporal=float(lm.META_TEMPORAL_SUVR),
			centiloid=float(a0.CENTILOIDS) if np.isfinite(a0.CENTILOIDS) else float(fit[a0.TRACER][0] * a0.SUMMARY_SUVR + fit[a0.TRACER][1]),
			t_tau=((ft.SCANDATE - t0).dt.days.values / YEAR), tau=ft[sv].values.astype(float) - 1,
			vol=np.log(ft[vv].values.astype(float) / v0),
			t_amy=((fa.SCANDATE - t0).dt.days.values / YEAR), amy=fa[sv].values.astype(float) - 1))
	return {"patients": P, "nodes": nodes, "W": G["W"], "amy_fit": fit, "exclusions": excl}

def _nacc_dk(nodes):
	return ["CTX%s%s%s" % (n[:2].upper(), n[3:].upper(), "SUVR") for n in nodes]

def _nacc_pet(nacc_dir, fn_clariti, fn_mp, nodes, extra):
	"""SCAN regional PET tables (CLARiTI and mixed protocol, which differ only in underscores), QC-passed, one row per scan and tracer."""
	out=[]
	for path, style in [(os.path.join(nacc_dir, "investigator_scan_clariti_pet_csv_nacc75", fn_clariti), "clariti"),
			(os.path.join(nacc_dir, "investigator_scan_pet_mp_csv_nacc75", fn_mp), "mp")]:
		if(not os.path.exists(path)):
			continue
		d=pd.read_csv(path)
		d.columns=[c.upper().replace("_", "") for c in d.columns]
		if("QCSTATUS" not in d.columns):
			d["QCSTATUS"]=1#mixed-protocol tables carry no QC column (released as QC-passed)
		cols=_nacc_dk(nodes)
		keep=["NACCID", "LONIUID", "SCANDATE", "TRACER", "QCSTATUS"] + [c for c in extra if c in d.columns]
		X=d[keep].copy()
		X[[f"r{i}" for i in range(len(nodes))]]=d[cols].values
		X["source"]=style
		out.append(X)
	D=pd.concat(out, ignore_index=True)
	D["SCANDATE"]=pd.to_datetime(D.SCANDATE)
	return D[D.QCSTATUS==1].sort_values(["NACCID", "SCANDATE"]).drop_duplicates(["NACCID", "SCANDATE", "TRACER"])

def build_nacc_regional(nacc_dir, graph_npz, adni_fbp_fit, nxt=NEXT_DEMENTIA, require_mri=False):
	"""NACC cohort with the ADNI rules, from NACC's UDS (investigator_nacc75.csv) and SCAN PET / MRI tables in nacc_dir. Amyloid regional
	SUVR -> Centiloid (per tracer, fitted on SCAN's own Centiloids) -> ADNI florbetapir-equivalent SUVR with adni_fbp_fit = (slope,
	intercept) of the ADNI florbetapir fit. Volumes (t_vol, vol) are log ratios relative to the landmark MRI at t_m0 (MRI optional).
	Returns {"patients", "nodes", "amy_fit_nacc", "exclusions"}."""
	G=np.load(graph_npz, allow_pickle=True)
	nodes=[str(n) for n in G["nodes"]]
	R=len(nodes)
	rc=[f"r{i}" for i in range(R)]
	tau=_nacc_pet(nacc_dir, "investigator_scan_clariti_taupetnpdka_nacc75.csv", "investigator_scan_mp_taupetnpdka_nacc75.csv", nodes, ["METATEMPORALSUVR"])
	tau=tau[tau.TRACER==6]
	amy=_nacc_pet(nacc_dir, "investigator_scan_clariti_amyloidpetnpdka_nacc75.csv", "investigator_scan_mp_amyloidpetnpdka_nacc75.csv", nodes, ["NPDKASUMMARYSUVR"])
	amy=amy[amy.TRACER.isin([2, 3, 4, 5])]
	PET, MP=os.path.join(nacc_dir, "investigator_scan_clariti_pet_csv_nacc75"), os.path.join(nacc_dir, "investigator_scan_pet_mp_csv_nacc75")
	cl=pd.concat([pd.read_csv(os.path.join(p, f)) for p, f in [(PET, "investigator_scan_clariti_amyloidpetgaain_nacc75.csv"),
		(MP, "investigator_scan_mp_amyloidpetgaain_nacc75.csv")] if os.path.exists(os.path.join(p, f))])
	cl.columns=[c.upper().replace("_", "") for c in cl.columns]
	amy=amy.merge(cl[["LONIUID", "CENTILOIDS"]].drop_duplicates("LONIUID"), on="LONIUID", how="left")
	fit={}
	for tr, g in amy.dropna(subset=["NPDKASUMMARYSUVR", "CENTILOIDS"]).groupby("TRACER"):
		a, b=np.polyfit(g.NPDKASUMMARYSUVR, g.CENTILOIDS, 1)
		fit[int(tr)]=(a, b, float(np.corrcoef(g.NPDKASUMMARYSUVR, g.CENTILOIDS)[0, 1]))
		m=amy.TRACER==tr
		amy.loc[m, rc]=((a * amy.loc[m, rc] + b) - adni_fbp_fit[1]) / adni_fbp_fit[0]
	amy["CL"]=amy.CENTILOIDS.fillna(amy.apply(lambda r: fit[int(r.TRACER)][0] * r.NPDKASUMMARYSUVR + fit[int(r.TRACER)][1] if int(r.TRACER) in fit else np.nan, axis=1))
	U=pd.read_csv(os.path.join(nacc_dir, "investigator_nacc75.csv"), usecols=["NACCID", "VISITDATE", "NACCAGE", "NACCSEX", "CDRGLOB"] + BOX_NACC)
	U["VISDATE"]=pd.to_datetime(U.VISITDATE, errors="coerce")
	U=U.dropna(subset=["VISDATE"])
	U=U[U.CDRGLOB.isin(VALID_NACC)].rename(columns={"CDRGLOB": "CDGLOBAL"}).sort_values(["NACCID", "VISDATE"])
	M=pd.read_csv(os.path.join(nacc_dir, "investigator_scan_clariti_mri_csv_nacc75", "investigator_scan_clariti_mrisbm_nacc75.csv"))
	M.columns=[c.upper() for c in M.columns]
	M["SCANDT"]=pd.to_datetime(M.SCANDT, errors="coerce")
	vcols=["%s%sGVOL" % (n[:2].upper(), n[3:].upper()) for n in nodes]
	for c in vcols:
		if(c not in M.columns):
			M[c]=np.nan
	P, excl=[], {k: 0 for k in ["no_cdr", "no_landmark_cdr", "stage_not_0_or_05", "reverter", "no_followup", "censored_at_0", "no_amyloid", "no_mri", "missing_inputs"]}
	ids_cdr=set(U.NACCID)
	for nid, tg in tau.groupby("NACCID"):
		lm=tg.iloc[0]
		t0=lm.SCANDATE
		if(nid not in ids_cdr):
			excl["no_cdr"]+=1
			continue
		s=U[U.NACCID==nid]
		e=events(s, t0, nxt)
		if(isinstance(e, str)):
			excl[e]+=1
			continue
		L, Rr, ev, near, s0=e
		if(not ev and L==0):
			excl["censored_at_0"]+=1
			continue
		ag=amy[amy.NACCID==nid]
		gap=(ag.SCANDATE - t0).dt.days
		if(not (gap.abs()<=365).any()):
			excl["no_amyloid"]+=1
			continue
		a0=ag.loc[gap.abs().idxmin()]
		mg=M[M.NACCID==nid]
		mgap=(mg.SCANDT - t0).dt.days
		if((mgap.abs()<=365).any()):
			m0=mg.loc[mgap.abs().idxmin()]
		elif(require_mri):
			excl["no_mri"]+=1
			continue
		else:#no landmark MRI: volume states simulated but never scored
			m0=None
		c=s.iloc[near]
		box=c[BOX_NACC].values.astype(float)
		x=np.r_[box, float(c.NACCAGE), float(c.NACCSEX==2), s0]
		tau0, amy0=lm[rc].values.astype(float) - 1, a0[rc].values.astype(float) - 1
		v0=m0[vcols].values.astype(float) if m0 is not None else np.full(R, np.nan)
		if(not (np.isin(box, list(VALID_NACC)).all() and 0<c.NACCAGE<120 and np.isfinite(tau0).all() and np.isfinite(amy0).all())):
			excl["missing_inputs"]+=1
			continue
		ft, fa=tg.iloc[1:], ag[ag.SCANDATE>t0]
		fm=mg[mg.SCANDT>m0.SCANDT] if m0 is not None else mg.iloc[0:0]
		P.append(dict(NACCID=nid, stage=s0, L=float(L), R=float(Rr), event=bool(ev), x_clin=x, tau0=tau0, amy0=amy0,
			meta_temporal=float(lm.METATEMPORALSUVR) if "METATEMPORALSUVR" in lm else np.nan, centiloid=float(a0.CL), amyloid_gap_days=int(gap.loc[a0.name]),
			amyloid_tracer=int(a0.TRACER), t_tau=((ft.SCANDATE - t0).dt.days.values / YEAR), tau=ft[rc].values.astype(float) - 1,
			t_amy=((fa.SCANDATE - t0).dt.days.values / YEAR), amy=fa[rc].values.astype(float) - 1,
			t_vol=((fm.SCANDT - t0).dt.days.values / YEAR), vol=np.log(fm[vcols].values.astype(float) / v0),
			v0_gap_days=int(mgap.loc[m0.name]) if m0 is not None else None, t_m0=float(mgap.loc[m0.name]) / YEAR if m0 is not None else np.nan))
	return {"patients": P, "nodes": nodes, "amy_fit_nacc": fit, "exclusions": excl}

def _last_before(g, date_col, t0, days=365):
	d=(g[date_col] - t0).dt.days
	ok=(d<=0) & (d>=-days)
	return (g[ok].loc[d[ok].idxmax()], int(d[ok].max())) if ok.any() else (None, None)

def landmark_features_adni(P, raw_dir):
	"""Strictly pre-landmark features per ADNI participant: CDR = latest visit within 365 d on or before the landmark, MRI = latest
	ADSP-PHC FreeSurfer scan within 365 d on or before it (log hippocampal and lateral-ventricle fractions of supratentorial volume),
	APOE e4 count, age, sex, landmark PET summaries. Missing values stay NaN."""
	rids={p["RID"] for p in P}
	ucb=pd.read_csv(os.path.join(raw_dir, "UCBERKELEY_TAU_6MM.csv.gz"), usecols=["RID", "SCANDATE", "TRACER", "qc_flag"], parse_dates=["SCANDATE"])
	t0=ucb[(ucb.TRACER=="FTP") & (ucb.qc_flag>=1) & ucb.RID.isin(rids)].sort_values("SCANDATE").drop_duplicates("RID").set_index("RID").SCANDATE
	cdr=pd.read_csv(os.path.join(raw_dir, "CDR.csv.gz"), parse_dates=["VISDATE"]).dropna(subset=["VISDATE", "CDGLOBAL"])
	dem=pd.read_csv(os.path.join(raw_dir, "PTDEMOG.csv.gz")).dropna(subset=["PTDOBYY"]).groupby("RID").first()
	ap=pd.read_csv(os.path.join(raw_dir, "APOERES.csv.gz")).dropna(subset=["GENOTYPE"]).groupby("RID").GENOTYPE.first()
	mri=pd.read_csv(os.path.join(raw_dir, "ADSP_PHC_T1_FS.csv.gz"), parse_dates=["PHC_SCANDATE"],
		usecols=["RID", "PHC_SCANDATE", "Left_Hippocampus_combat", "Right_Hippocampus_combat", "Left_Lateral_Ventricle_combat",
			"Right_Lateral_Ventricle_combat", "SupraTentorialVolNotVent_combat"]).dropna()
	rows=[]
	for p in P:
		r=p["RID"]
		x=dict(RID=r, age=t0[r].year - pd.to_datetime(dem.PTDOBYY[r]).year if r in dem.index else np.nan,
			female=(float(dem.PTGENDER[r] in (2, "Female")) if pd.notna(dem.PTGENDER[r]) else np.nan) if r in dem.index else np.nan,
			apoe4=float(str(ap[r]).count("4")) if r in ap.index else np.nan, meta_temporal=p["meta_temporal"], centiloid=p["centiloid"])
		c, gap=_last_before(cdr[cdr.RID==r], "VISDATE", t0[r])
		x.update(cdr_global=c.CDGLOBAL if c is not None else np.nan, cdr_gap_days=gap,
			**{f"cdr_box{i}": (c[b] if c is not None else np.nan) for i, b in enumerate(BOX)})
		x["cdr_sb"]=np.nansum([x[f"cdr_box{i}"] for i in range(6)]) if c is not None else np.nan
		m, gap=_last_before(mri[mri.RID==r], "PHC_SCANDATE", t0[r])
		if(m is not None):
			st=m.SupraTentorialVolNotVent_combat
			x.update(log_hippo=np.log((m.Left_Hippocampus_combat + m.Right_Hippocampus_combat) / st),
				log_vent=np.log((m.Left_Lateral_Ventricle_combat + m.Right_Lateral_Ventricle_combat) / st), mri_gap_days=gap)
		rows.append(x)
	return pd.DataFrame(rows).reindex(columns=["RID"] + FEATURE_COLS)

def landmark_features_nacc(P, nacc_dir):
	"""Strictly pre-landmark features per NACC participant (UDS visits, SCAN MRI), same definitions as landmark_features_adni."""
	ids={p["NACCID"] for p in P}
	tq=pd.read_csv(os.path.join(nacc_dir, "investigator_scan_clariti_pet_csv_nacc75", "investigator_scan_clariti_taupetnpdka_nacc75.csv"), usecols=["NACCID", "SCANDATE", "TRACER", "QCSTATUS"])
	mp=os.path.join(nacc_dir, "investigator_scan_pet_mp_csv_nacc75", "investigator_scan_mp_taupetnpdka_nacc75.csv")
	if(os.path.exists(mp)):
		m2=pd.read_csv(mp)
		m2.columns=[c.upper().replace("_", "") for c in m2.columns]
		m2["QCSTATUS"]=1
		tq=pd.concat([tq, m2[["NACCID", "SCANDATE", "TRACER", "QCSTATUS"]]])
	tq["SCANDATE"]=pd.to_datetime(tq.SCANDATE)
	t0=tq[(tq.TRACER==6) & (tq.QCSTATUS==1) & tq.NACCID.isin(ids)].sort_values("SCANDATE").drop_duplicates("NACCID").set_index("NACCID").SCANDATE
	U=pd.read_csv(os.path.join(nacc_dir, "investigator_nacc75.csv"), usecols=["NACCID", "VISITDATE", "NACCAGE", "NACCSEX", "CDRGLOB", "CDRSUM", "NACCNE4S"] + BOX_NACC)
	U=U[U.NACCID.isin(ids)].copy()
	U["VISITDATE"]=pd.to_datetime(U.VISITDATE, errors="coerce")
	M=pd.read_csv(os.path.join(nacc_dir, "investigator_scan_clariti_mri_csv_nacc75", "investigator_scan_clariti_mrisbm_nacc75.csv"))
	M.columns=[c.upper() for c in M.columns]
	M["SCANDT"]=pd.to_datetime(M.SCANDT, errors="coerce")
	M=M[M.NACCID.isin(ids)]
	e4=U[U.NACCNE4S.isin([0, 1, 2])].groupby("NACCID").NACCNE4S.first()
	rows=[]
	for p in P:
		i=p["NACCID"]
		x=dict(NACCID=i, apoe4=float(e4[i]) if i in e4.index else np.nan, meta_temporal=p["meta_temporal"], centiloid=p["centiloid"])
		c, gap=_last_before(U[U.NACCID==i], "VISITDATE", t0[i])
		if(c is not None):
			box=[c[b] if c[b] in (0, 0.5, 1, 2, 3) else np.nan for b in BOX_NACC]
			x.update(age=c.NACCAGE if 0<c.NACCAGE<120 else np.nan, female=float(c.NACCSEX==2), cdr_gap_days=gap,
				cdr_global=c.CDRGLOB if c.CDRGLOB in (0, 0.5, 1, 2, 3) else np.nan, cdr_sb=c.CDRSUM if 0<=c.CDRSUM<=18 else np.nan,
				**{f"cdr_box{k}": v for k, v in enumerate(box)})
		else:#no CDR visit before the landmark: sex from the first visit
			g=U[U.NACCID==i]
			if(len(g)):
				x.update(age=np.nan, female=float(g.NACCSEX.iloc[0]==2))
		m, gap=_last_before(M[M.NACCID==i], "SCANDT", t0[i])
		if(m is not None and m.SUPRATENTORIALNOTVENT>0):
			x.update(log_hippo=np.log(m.HIPPOCAMPUS / m.SUPRATENTORIALNOTVENT), log_vent=np.log((m.LEFTLATERALVENTRICLE + m.RIGHTLATERALVENTRICLE) / m.SUPRATENTORIALNOTVENT), mri_gap_days=gap)
		rows.append(x)
	return pd.DataFrame(rows).reindex(columns=["NACCID"] + FEATURE_COLS)

def pick_landmark_images(I, lm):
	"""I: image index (PTID, acq_date, family, iid); lm: PTID -> landmark date. Tau image within 30 d of the landmark, amyloid image
	nearest within 365 d."""
	I=I[I.PTID.isin(lm)].copy()
	I["gap"]=(pd.to_datetime(I.acq_date) - I.PTID.map(lm)).dt.days.abs()
	tau=I[(I.family=="tau") & (I.gap<=30)].sort_values("gap").drop_duplicates("PTID")
	amy=I[(I.family=="amyloid") & (I.gap<=365)].sort_values("gap").drop_duplicates("PTID")
	return tau, amy

def adni_landmark_tau_images(rids, ucb_tau_csv, image_index_csv):
	"""RID -> image id of the landmark tau PET (first QC-passing flortaucipir in the UCB table, matched within 30 d in the image index)."""
	ucb=pd.read_csv(ucb_tau_csv, usecols=["PTID", "RID", "SCANDATE", "TRACER", "qc_flag"], parse_dates=["SCANDATE"])
	ucb=ucb[(ucb.TRACER=="FTP") & (ucb.qc_flag>=1) & ucb.RID.isin(rids)].sort_values("SCANDATE").drop_duplicates("RID")
	tau, _=pick_landmark_images(pd.read_csv(image_index_csv), dict(zip(ucb.PTID, ucb.SCANDATE)))
	p2r=dict(zip(ucb.PTID, ucb.RID))
	return {int(p2r[p]): i for p, i in zip(tau.PTID, tau.iid)}

def nacc_landmark_tau_images(ids, image_index_csv):
	"""NACCID -> image id of the first tau image in the NACC image index."""
	N=pd.read_csv(image_index_csv)
	first=N[(N.family=="tau") & N.PTID.isin(ids)].sort_values("acq_date").drop_duplicates("PTID")
	return dict(zip(first.PTID, first.iid))
