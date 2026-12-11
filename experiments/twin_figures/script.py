import sys

sys.path.append("../../")

import os

import glob

import json

import numpy as np

import pandas as pd

import torch

import warnings
warnings.filterwarnings("ignore")

from scipy.stats import spearmanr

import autocurve.survival.ode as ode

import brainmaps as bm

import profiles as pp

import spread as sp

import argparse

parser=argparse.ArgumentParser(prog='TwinFigures', description='This script exports the data of the brain-map figures of the rate-map ODE (rm_pet): hazard weight maps and tau vs amyloid contributions of the all-ADNI fit on NACC, regional forecast skill of the ADNI cross-validation, fast vs slow converter profiles and group spread maps. Per figure it writes the drawn regional values (npz), the layout (json) and a reference pdf, plus the display atlas and aggregate side tables; no participant-level values', epilog='If you have more questions please email david.calhas@tecnico.ulisboa.pt')

parser.add_argument('-c', '--cohort', type=str, required=True, help='folder with regional_adni.pt and regional_nacc.pt', action='store')
parser.add_argument('-cv', '--cv', type=str, required=True, help='output folder of experiments/twin_cv (s*_f*/rm_pet_model.pt, <arm>_forecast.npz)', action='store')
parser.add_argument('-n', '--nacc', type=str, required=True, help='output folder of experiments/twin_nacc (rm_pet_s1_model.pt)', action='store')
parser.add_argument('-A', '--atlas', type=str, required=True, help='MNI152 2 mm DKT atlas npz (dkt, brain)', action='store')
parser.add_argument('-pc', '--profile_cohorts', type=str, default="ADNI", help='comma separated cohorts drawn in the progressor profile figure', action='store')
parser.add_argument('-SP', '--save_path', type=str, default="./", action='store')

options=parser.parse_args()

out=options.save_path
os.makedirs(out, exist_ok=True)

DA=torch.load(os.path.join(options.cohort, "regional_adni.pt"), weights_only=False)
PA=DA["patients"]
PN_all=torch.load(os.path.join(options.cohort, "regional_nacc.pt"), weights_only=False)["patients"]
R=len(DA["nodes"])
At=bm.atlas(options.atlas, DA["nodes"])
bm.save_atlas(At, out)

#all-ADNI fit, NACC participants (external) on its state scale
m, ck=ode.load_model(os.path.join(options.nacc, "rm_pet_s1_model.pt"), DA["W"], DA["nodes"])
r_c, r_a=ck["ref"]
PN=[p for p in PN_all if p["stage"] in (0.0, 0.5)]
PnN=ode.transform(PN, r_c, r_a)
Q=m.Q.numpy()
s=m.s.detach().numpy()
xs=m.x_scale.numpy()

#Fig 5: hazard weight maps Q s_m (weights on x_m / sigma_m), one colour scale
maps=[(r"$\mathbf{s}_c^\top \cdot Q^\top$", Q @ s[0]), (r"$\mathbf{s}_a^\top \cdot Q^\top$", Q @ s[1]), (r"$\mathbf{s}_u^\top \cdot Q^\top$", Q @ s[2])]
lim=float(max(np.nanmax(np.abs(v)) for _, v in maps)) or 1.
fig, axes, caxes=bm.map_grid(At, len(maps), 1, (15, None), bm.FS_LARGE, head=0.3)
for r, (t, v) in enumerate(maps):
	bm.draw_map(axes[r][0], caxes[r][0], v, "RdBu_r", -lim, lim, t, row_label=t)
bm.save(fig, "fig5_influence_maps", out)

#Fig 5b: mean contribution to log h(0) over NACC landmark CDR 0.5, (Q s_c)_r c_r(0) / sigma_c and (Q s_a)_r a_r(0) / sigma_a
idx=[i for i, p in enumerate(PN) if p["stage"]==0.5]
Ct=np.stack([(Q @ s[0]) * PnN[i]["tau0"] / xs[0] for i in idx])
Ca=np.stack([(Q @ s[1]) * PnN[i]["amy0"] / xs[1] for i in idx])
mt, ma=Ct.mean(0), Ca.mean(0)
lim=float(max(np.abs(mt).max(), np.abs(ma).max()))
fig, axes, caxes=bm.map_grid(At, 2, 1, (15, None), bm.FS_LARGE, head=0.3)
for r, (lab, v) in enumerate([("tau", mt), ("amyloid", ma)]):
	bm.draw_map(axes[r][0], caxes[r][0], v, "RdBu_r", -lim, lim, "mean contribution\nto log h(0)", row_label=lab)
bm.save(fig, "fig5b_tau_vs_amyloid_maps", out)
tt, ta=Ct.sum(1), Ca.sum(1)
meta=dict(n=len(idx) if len(idx)>=11 else "<11", mean_total_tau=round(float(tt.mean()), 3), mean_total_amyloid=round(float(ta.mean()), 3),
	sd_total_tau=round(float(tt.std()), 3), sd_total_amyloid=round(float(ta.std()), 3), spearman_tau_vs_amyloid=round(float(spearmanr(tt, ta).correlation), 3),
	share_of_spread_tau=round(float(tt.var() / (tt.var() + ta.var())), 3), regional_max_abs_tau=round(float(np.abs(mt).max()), 4), regional_max_abs_amyloid=round(float(np.abs(ma).max()), 4))
json.dump(meta, open(os.path.join(out, "fig5bc_meta.json"), "w"), indent=1)
print(meta)

#regional forecast skill of the ADNI cross-validation (skill = 1 - MAE model / MAE baseline, horizons pooled, bins with n >= 11)
runs=[]
for f in sorted(glob.glob(os.path.join(options.cv, "s*_f*", "rm_pet_forecast.npz"))):
	F=np.load(f, allow_pickle=True)
	if(np.isfinite(F["model"]).all()):
		runs.append({k: F[k] for k in ["rid", "mod", "t", "obs", "model", "persistence", "pop_slope"]})
agg=bm.regional_table(runs)
rows=[]
fig, axes, caxes=bm.map_grid(At, 3, 2, (24, None), bm.FS, head=0.8)
for r, mod in enumerate(["tau", "amy", "vol"]):
	allbins=[agg[(mod, b)] for b in range(len(bm.BINS)) if (mod, b) in agg and agg[(mod, b)]["n"]>=11]
	if(not allbins):
		continue
	n=sum(g["n"] for g in allbins)
	mo=sum(g["model_abs"] * g["n"] for g in allbins) / n
	pe=sum(g["persistence_abs"] * g["n"] for g in allbins) / n
	po=sum(g["pop_slope_abs"] * g["n"] for g in allbins) / n
	lab={"tau": "tau", "amy": "amyloid", "vol": "volume"}[mod]
	caxes[r][0].axis("off")
	bm.draw_map(axes[r][0], None, 1 - mo / pe, "PiYG", -0.3, 0.3, "skill", header="vs no change" if r==0 else None, row_label=lab)
	bm.draw_map(axes[r][1], caxes[r][1], 1 - mo / po, "PiYG", -0.3, 0.3, "skill", header="vs population trend" if r==0 else None)
	rows.append(dict(arm="rm_pet", mod=mod, regions_better_than_persistence=int(np.nansum(mo<pe)), regions_better_than_pop=int(np.nansum(mo<po)),
		mean_mae_model=float(np.nanmean(mo)), mean_mae_persistence=float(np.nanmean(pe)), mean_mae_pop=float(np.nanmean(po))))
bm.save(fig, "fig_residual_rm_pet", out)
pd.DataFrame(rows).to_csv(os.path.join(out, "fig_residual_rm_pet.csv"), index=False)

#progressor profiles (landmark CDR 0.5): group maps and, in json, matched pairs and simulated 4-year change of the all-ADNI fit
A=[p for p in PA if p["stage"]==0.5]
XA=np.stack([np.r_[p["tau0"], p["amy0"]] for p in A])
mu, sd=XA.mean(0), XA.std(0) + 1e-8
res, pmaps={}, {}
for cohort, P in [("ADNI", PA), ("NACC", PN_all)]:
	P=[p for p in P if p["stage"]==0.5]
	G=pp.groups(P)
	if(min(len(G["fast converters"]), len(G["slow converters"]))<11):#fast + slow = all events: mask both if either is small
		G={k: (v if k=="non-converters" else np.array([], int)) for k, v in G.items()}
	prof=pp.profile(P, G)
	Zs=(np.stack([np.r_[p["tau0"], p["amy0"]] for p in P]) - mu) / sd
	mp=pp.matched(P, G, Zs)
	if(mp):
		Pn=ode.transform(P, r_c, r_a)
		E=np.zeros((len(P), ck.get("d_e", 0)), np.float32)
		sim={}
		for g in ["fast converters", "slow converters"]:
			with torch.no_grad():
				Y=ode.simulate(m, Pn, list(G[g]), E, np.array([0., 4.]), method="rk4").numpy()
			sim[g]=dict(tau_4y_change_median=round(float(np.median((Y[1, :, :R] - Y[0, :, :R]).mean(1))), 4),
				volume_4y_pct_median=round(float(np.median(100 * (np.exp(Y[1, :, 2 * R:3 * R]) - 1).mean(1))), 2), predicted_5y_free_median=None)
		mp["simulated"]=sim if all(len(G[g])>=11 for g in sim) else "masked (group < 11)"
	res[cohort]=dict(T_SPLIT_years=pp.T_SPLIT, groups={g: {k: v for k, v in d.items() if not k.startswith("_")} for g, d in prof.items()},
		same_initial_state={k: v for k, v in (mp or {}).items() if not k.startswith("_")})
	pmaps[cohort]=prof
json.dump(res, open(os.path.join(out, "progressor_profiles.json"), "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str)[:4000])
show=options.profile_cohorts.split(",")
rowspec=[(coh, key, lab, cm, lo, hi) for coh in ["ADNI", "NACC"] for key, lab, cm, lo, hi in [("_tau_map", "landmark tau\n(SUVR - 1)", "inferno", 0, 1.2),
	("_amy_map", "landmark amyloid\n(SUVR - 1, FBP eq.)", "viridis", 0, 0.8), ("_dtau_map", "tau change\n(SUVR / year)", "RdBu_r", -0.08, 0.08),
	("_dvol_map", "volume change\n(% / year)", "RdBu", -3, 3)] if coh in show]
cols=["fast converters", "slow converters"]#non-converters only in the json
units={"_tau_map": "SUVR - 1", "_amy_map": "SUVR - 1", "_dtau_map": "SUVR / year", "_dvol_map": "% / year"}
fig, axes, caxes=bm.map_grid(At, len(rowspec), 2, (22, None), bm.FS, head=0.8)
for r, (coh, key, lab, cm, lo, hi) in enumerate(rowspec):
	for j, g in enumerate(cols):
		v=pmaps[coh][g][key]
		axs=axes[r][j]
		if(v is None):
			for ax in axs:
				ax.axis("off")
			axs[1].text(0.5, 0.5, "too few\nparticipants", ha="center", va="center", fontsize=bm.FS["row"], transform=axs[1].transAxes)
			caxes[r][j].axis("off")
			continue
		small=(key=="_dtau_map" and pmaps[coh][g].get("_dtau_small")) or (key=="_dvol_map" and pmaps[coh][g].get("_dvol_small"))
		if(j==0):
			caxes[r][j].axis("off")
		#no group n in the header: group n - follow-up n (fig_spread_groups) would be a small cell
		bm.draw_map(axs, caxes[r][j] if j==len(cols) - 1 else None, v, cm, lo, hi, units[key], header=g if r==0 else None,
			row_label=((f"{coh}\n" if len(show)>1 else "") + lab) if j==0 else None)
		if(small):
			axs[1].text(0.5, -0.04, "n < 11", ha="center", va="top", fontsize=bm.FS["tick"], transform=axs[1].transAxes)
bm.save(fig, "fig_progressor_profiles", out)

#regional forecast skill vs no change by converter group (ADNI cross-validation)
G=sp.groups(PA)
skill, fsk={}, {}
cols=["fast converters", "slow converters", "non-converters"]
for arm in ["rm_pet", "rm_feat_nocdr"]:
	F=sp.adni_forecasts(options.cv, arm)
	for gname in ["all"] + cols:
		sk=sp.regional_skill(F, None if gname=="all" else [k for k, v in G.items() if v==gname])
		skill[f"{arm}|{gname}"]={md: (None if v is None else dict(n=pp.mask(v["n"]), median_skill_vs_persistence=round(float(np.nanmedian(v["vs_pers"])), 3),
			median_skill_vs_pop=round(float(np.nanmedian(v["vs_pop"])), 3), regions_better_than_persistence=int(np.nansum(v["vs_pers"]>0)))) for md, v in sk.items()}
		fsk[(arm, gname)]=sk
fs=dict(header=30, row=28, cbar=26, tick=23)
for arm in ["rm_pet", "rm_feat_nocdr"]:
	fig, axes, caxes=bm.map_grid(At, 2, len(cols), (27, None), fs, head=1.0, gap=0.4)
	for r, (mod, lab) in enumerate([("tau", "tau"), ("vol", "volume")]):
		for c, gname in enumerate(cols):
			sk=fsk[(arm, gname)][mod]
			axs=axes[r][c]
			if(sk is None):
				for ax in axs:
					ax.axis("off")
				axs[1].text(0.5, 0.5, "n < 11", ha="center", va="center", transform=axs[1].transAxes, fontsize=fs["row"])
				caxes[r][c].axis("off")
				continue
			if(c<len(cols) - 1):
				caxes[r][c].axis("off")
			bm.draw_map(axs, caxes[r][c] if c==len(cols) - 1 else None, sk["vs_pers"], "PiYG", -0.3, 0.3, "skill vs\nno change",
				header=f"{gname} (n = {pp.mask(sk['n'])})" if r==0 else None, row_label=lab if c==0 else None)
	bm.save(fig, f"fig_spread_skill_{arm}", out, tight=dict(w_pad=0.3, h_pad=0.8))
json.dump(skill, open(os.path.join(out, "spread_skill.json"), "w"), indent=1)

#group spread maps (ADNI, landmark CDR 0.5): landmark PET, observed annual change and out-of-fold simulated 4-year change (seed-1 fold models)
sim={}
for k, (tr, te) in enumerate(ode.folds(PA, 1)):
	mk, ckk=ode.load_model(os.path.join(options.cv, f"s1_f{k}", "rm_pet_model.pt"), DA["W"], DA["nodes"])
	Pn=ode.transform(PA, *ckk["ref"])
	ix=[i for i in te if PA[i]["RID"] in G]
	if(not ix):
		continue
	with torch.no_grad():
		Y=ode.simulate(mk, Pn, ix, np.zeros((len(PA), 0), np.float32), np.array([0., 4.]), method="rk4").numpy()
	for j, i in enumerate(ix):
		sim[PA[i]["RID"]]=dict(dtau=Y[1, j, :R] - Y[0, j, :R], damy=Y[1, j, R:2 * R] - Y[0, j, R:2 * R], dvol=100 * (np.exp(Y[1, j, 2 * R:3 * R]) - 1))
rows, gmaps={}, {}
for gname in cols:
	ids=[p for p in PA if G.get(p["RID"])==gname]
	rows[gname]=dict(n="not reported (complement rule)")#group n - follow-up n would be a small cell
	if(len(ids)<11):
		continue
	ot=[np.nanmean(sp.annual(p, "t_tau", "tau", p["tau0"]), 0) for p in ids if sp.annual(p, "t_tau", "tau", p["tau0"])]
	ov=[100 * (np.exp(np.nanmean(sp.annual(p, "t_tau", "vol", 0.), 0)) - 1) for p in ids if sp.annual(p, "t_tau", "vol", 0.)]
	gmaps[gname]=dict(tau0=np.nanmean([p["tau0"] for p in ids], 0), amy0=np.nanmean([p["amy0"] for p in ids], 0),
		obs_dtau=np.nanmean(ot, 0) if len(ot)>=11 else None, obs_dvol=np.nanmean(ov, 0) if len(ov)>=11 else None,
		sim_dtau=np.nanmean([sim[p["RID"]]["dtau"] for p in ids if p["RID"] in sim], 0), sim_damy=np.nanmean([sim[p["RID"]]["damy"] for p in ids if p["RID"] in sim], 0),
		sim_dvol=np.nanmean([sim[p["RID"]]["dvol"] for p in ids if p["RID"] in sim], 0))
	rows[gname].update(n_obs_tau_followup=pp.mask(len(ot)), n_obs_vol_followup=pp.mask(len(ov)), mean_landmark_tau=round(float(np.mean(gmaps[gname]["tau0"])), 3),
		mean_sim_dtau_4y=round(float(np.mean(gmaps[gname]["sim_dtau"])), 4), mean_sim_dvol_4y_pct=round(float(np.mean(gmaps[gname]["sim_dvol"])), 2))
spec=[("tau0", "tau\nlandmark", "inferno", 0, 1.2, "SUVR - 1"), ("amy0", "amyloid\nlandmark", "viridis", 0, 0.8, "SUVR - 1"),
	("obs_dtau", "$\\Delta$tau / y\nobserved", "RdBu_r", -0.08, 0.08, "SUVR / y"), ("sim_dtau", "$\\Delta$tau, 4 y\nsimulated", "RdBu_r", -0.12, 0.12, "SUVR"),
	("sim_damy", "$\\Delta$amyloid, 4 y\nsimulated", "RdBu_r", -0.12, 0.12, "SUVR"), ("obs_dvol", "$\\Delta$volume / y\nobserved", "RdBu", -3, 3, "% / y"),
	("sim_dvol", "$\\Delta$volume, 4 y\nsimulated", "RdBu", -6, 6, "%")]
gcols=[g for g in cols if g in gmaps]
fig, axes, caxes=bm.map_grid(At, len(spec), len(gcols), (27, None), dict(header=30, row=26, cbar=24, tick=21), head=1.0, gap=0.4)
for r, (key, lab, cm, lo, hi, unit) in enumerate(spec):
	for c, gname in enumerate(gcols):
		v=gmaps[gname][key]
		axs=axes[r][c]
		if(c<len(gcols) - 1):
			caxes[r][c].axis("off")
		if(v is None):
			for ax in axs:
				ax.axis("off")
			continue
		#header with the follow-up n only
		bm.draw_map(axs, caxes[r][c] if c==len(gcols) - 1 else None, v, cm, lo, hi, unit, header=f"{gname} (n = {rows[gname]['n_obs_tau_followup']})" if r==0 else None,
			row_label=lab if c==0 else None)
bm.save(fig, "fig_spread_groups", out, tight=dict(w_pad=0.3, h_pad=0.9))
json.dump(rows, open(os.path.join(out, "spread_groups.json"), "w"), indent=1)
print(json.dumps(rows, indent=1))
