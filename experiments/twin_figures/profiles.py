"""Fast vs slow converters to dementia and non-converters from the landmark tau PET (landmark CDR 0.5): group profiles, observed annual
changes and nearest-neighbour matching in standardised landmark PET space. Counts < 11 are masked."""
import numpy as np

T_SPLIT=2.0

def mask(k):
	return int(k) if k>=11 else "<11"

def groups(P):
	"""fast converter = event with R <= T_SPLIT, slow converter = event with R > T_SPLIT, non-converter = censored with L >= 3 y."""
	ev=np.array([p["event"] for p in P])
	R=np.array([p["R"] for p in P])
	L=np.array([p["L"] for p in P])
	return {"fast converters": np.where(ev & (R<=T_SPLIT))[0], "slow converters": np.where(ev & (R>T_SPLIT))[0], "non-converters": np.where(~ev & (L>=3))[0]}

def annual_change(p, key_t, key_v, base):
	if(not len(p[key_t])):
		return None
	v=len(p[key_t]) - 1
	t=p[key_t][v]
	return (np.asarray(p[key_v][v], float) - base) / t if t>0.25 else None

def profile(P, G):
	"""Per group: amyloid positivity (Centiloid >= 24), median Centiloid and meta-temporal SUVR, median annual changes (last follow-up vs
	landmark) and group mean maps (landmark tau / amyloid; tau and % volume change per year, drawn for n >= 3 with counts masked)."""
	out={}
	for g, idx in G.items():
		cl=np.array([P[i]["centiloid"] for i in idx])
		mt=np.array([P[i]["meta_temporal"] for i in idx])
		tc=[annual_change(P[i], "t_tau", "tau", P[i]["tau0"]) for i in idx]
		tc=[x for x in tc if x is not None]
		vk="t_vol" if "t_vol" in P[0] else "t_tau"
		vc=[annual_change(P[i], vk, "vol", 0.) for i in idx]
		vc=[x for x in vc if x is not None]
		ac=[annual_change(P[i], "t_amy", "amy", P[i]["amy0"]) for i in idx]
		ac=[x for x in ac if x is not None]
		npos, nneg=int((cl>=24).sum()), int((cl<24).sum())
		ok_a=min(npos, nneg)>=11#both A+ and A- must be >= 11 (complement)
		out[g]=dict(n=mask(len(idx)), amyloid_positive=npos if ok_a else "masked (A+ or A- < 11)",
			amyloid_positive_pct=round(100 * float((cl>=24).mean()), 0) if ok_a else ("> 50 %, exact masked" if npos>nneg else "< 50 %, exact masked"),
			centiloid_median=round(float(np.median(cl)), 1) if len(idx)>=11 else "masked",
			meta_temporal_median=round(float(np.median(mt)), 3) if len(idx)>=11 else "masked",
			n_with_tau_followup=mask(len(tc)), tau_change_per_year_median=round(float(np.median([np.nanmean(x) for x in tc])), 4) if len(tc)>=11 else "masked",
			n_with_volume_followup=mask(len(vc)), volume_logratio_per_year_median=round(float(np.median([np.nanmean(x) for x in vc])), 4) if len(vc)>=11 else "masked",
			n_with_amyloid_followup=mask(len(ac)), amyloid_change_per_year_median=round(float(np.median([np.nanmean(x) for x in ac])), 4) if len(ac)>=11 else "masked",
			_tau_map=np.nanmean([P[i]["tau0"] for i in idx], 0) if len(idx) else None, _amy_map=np.nanmean([P[i]["amy0"] for i in idx], 0) if len(idx) else None,
			_dtau_map=np.nanmean(tc, 0) if len(tc)>=3 else None, _dtau_small=len(tc)<11,
			_dvol_map=100 * (np.exp(np.nanmean(vc, 0)) - 1) if len(vc)>=3 else None, _dvol_small=len(vc)<11,
			_idx=list(idx))
	return out

def matched(P, G, Zs):
	"""Each slow converter matched to its nearest fast converter in Zs; match distance vs random fast-slow pairs."""
	f, s=G["fast converters"], G["slow converters"]
	if(len(f)<3 or len(s)<3):
		return None
	D=np.linalg.norm(Zs[s][:, None] - Zs[f][None], axis=2)
	nn=D.argmin(1)
	rng=np.random.default_rng(0)
	rand=np.array([np.linalg.norm(Zs[rng.choice(s)] - Zs[rng.choice(f)]) for _ in range(2000)])
	pairs=[(int(s[k]), int(f[nn[k]]), float(D[k, nn[k]])) for k in range(len(s))]
	within=np.median([d for _, _, d in pairs])
	return dict(n_pairs=mask(len(pairs)), median_match_distance=round(float(within), 3), median_random_pair_distance=round(float(np.median(rand)), 3),
		match_distance_pct_of_random=round(100 * float(within / np.median(rand)), 1), _pairs=pairs)
