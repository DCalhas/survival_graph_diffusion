import numpy as np

from bisect import bisect_right

def lnds_indices(y):
	y = np.asarray(y)
	tails = []
	tails_idx = []
	prev = np.full(len(y), -1, dtype=int)

	for i, val in enumerate(y):
		j = bisect_right(tails, val)
		if j == len(tails):
			tails.append(val)
			tails_idx.append(i)
		else:
			tails[j] = val
			tails_idx[j] = i

		prev[i] = tails_idx[j-1] if j > 0 else -1

	k = tails_idx[-1] if tails_idx else -1
	keep = []
	while k != -1:
		keep.append(k)
		k = prev[k]
	keep.reverse()
	return np.array(keep, dtype=int)

def preprocess_step_curve(y,t=None, values=(0., 0.5, 1., 2., 3.), snap=False, eps_frac=1e-6,):
	y = np.asarray(y, dtype=float)

	vals = np.asarray(values, dtype=float)
	vals = np.unique(vals)
	vals.sort()

	keep = lnds_indices(y)

	if t is None:
		t = np.arange(len(y), dtype=float)
	else:
		t = np.asarray(t, dtype=float)
	
	if snap:
		idx = np.abs(y[:, None] - vals[None, :]).argmin(axis=1)
		y = vals[idx]

	t_hat=t[keep]
	y_hat=y[keep]

	return np.array(y_hat), np.array(t_hat)


def nearest_interp_dates(query_dates, known_dates, known_values, fill_value=101):
	qd = np.asarray(query_dates).astype("datetime64[ns]")
	kd = np.asarray(known_dates).astype("datetime64[ns]")
	y  = np.asarray(known_values)

	valid = ~np.isnat(kd)
	kd, y = kd[valid], y[valid]

	if kd.size == 0 or y.size == 0:
		return np.full(qd.shape, fill_value, dtype=y.dtype if y.size else float)

	order = np.argsort(kd)
	kd, y = kd[order], y[order]

	out = np.full(qd.shape, fill_value, dtype=y.dtype)

	q_valid = ~np.isnat(qd)
	if not q_valid.any():
		return out

	x  = kd.astype(np.int64)
	xi = qd[q_valid].astype(np.int64)

	idx = np.searchsorted(x, xi, side="left")
	left  = np.clip(idx - 1, 0, len(x) - 1)
	right = np.clip(idx,	 0, len(x) - 1)

	choose_left = np.abs(xi - x[left]) <= np.abs(x[right] - xi)
	nearest = np.where(choose_left, left, right)

	out[q_valid] = y[nearest]
	return out


class classproperty(property):
	def __get__(self, obj, cls):
		return super().__get__(cls, cls)

class _Dataset:

	@classproperty
	def get_dataset(cls):
		raise NotImplementedError

	@classproperty
	def state(cls):
		raise NotImplementedError

	@classproperty
	def curve(cls):
		raise NotImplementedError

	@classproperty
	def transition(cls):
		raise NotImplementedError

	@classproperty
	def get_transitions(cls):
		raise NotImplementedError

class _GetTransitions():

	def __init__(self, transition_class, state_class, curves_fn):
		self.transition_class=transition_class
		self.state_class=state_class
		self.curves_fn=curves_fn

	def __call__(self, dataset_dir="/ceph/hpc/data/s25r10-02-users/calhasd/adni", state="ON"):
		pat_curves = self.curves_fn(dataset_dir=dataset_dir, state=state)

		pat_transitions = {pat: [] for pat in pat_curves}

		for pat in pat_curves:
			progression = np.asarray(pat_curves[pat].progression, dtype=float)
			progression[np.where(progression==-1.)]=0.
			tt  = np.asarray(pat_curves[pat].t, dtype=float)

			dates =np.asarray(pat_curves[pat].date)

			gender=pat_curves[pat].gender

			n = len(tt)
			progression = progression[:n]
			tt  = tt[:n]

			dates  = dates[:n]
			age_weeks  = age_weeks[:n]

			cond_measures=pat_curves[pat].cond_measures[:n,:]

			if n == 0:
				continue

			if np.all(np.diff(progression) == 0):
				final_time = int(tt[-1])
				s = self.state_class(progression[0])
				pat_transitions[pat].append(self.transition_class(pat, final_time, start_age, gender, s, s, final_time, dates[0], 101*np.ones((1,self.transition_class.n_features), dtype=np.int32)))

				continue

			changes=np.argwhere(np.diff(progression) > 0.)[:, 0]
			for c in range(len(changes)):
				idx=changes[c]
				
				date=dates[idx]
				next_date=dates[idx+1]
				time = int(tt[idx + 1])

				if(c==0):
					measures=101*np.ones((1,self.transition_class.n_features), dtype=np.int32)
				else:
					measures=cond_measures[:idx,:]

				orig = self.state_class(progression[idx])
				dest = self.state_class(progression[idx + 1])

				if len(pat_transitions[pat]) > 0:
					prev = pat_transitions[pat][-1]
					duration = int(tt[idx + 1] - prev.t)

					if orig.x == prev.orig and dest.x == prev.dest:
						pat_transitions[pat][-1] = self.transition_class(pat,prev.duration + duration,start_age,gender,orig,dest,time, date, measures)
						continue
				else:
					duration = int(tt[idx + 1])

				pat_transitions[pat].append(self.transition_class(pat, duration, start_age, gender, orig, dest, time, date, measures))

			if len(pat_transitions[pat]) > 0:
				last_time = int(pat_transitions[pat][-1].t)
				final_time = int(tt[-1])
				final_date = next_date
				measures=cond_measures[:idx,:]
				if final_time > last_time:
					last_state = self.state_class(self.state_class.values[pat_transitions[pat][-1].dest])
					pat_transitions[pat].append(self.transition_class(pat, final_time - last_time, next_age, gender, last_state, last_state, final_time, final_date, measures))
			else:
				final_time = int(tt[-1])
				final_date = dates[-1]
				final_age=age_weeks[0]
				s = self.state_class(progression[0])
				pat_transitions[pat].append(self.transition_class(pat, final_time, final_age, gender, s, s, final_time, final_date, 101*np.ones((1,self.transition_class.n_features), dtype=np.int32)))


		return pat_transitions