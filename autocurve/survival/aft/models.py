import torch

import numpy as np

import pandas as pd

from autocurve.survival.aft.losses import ExponentialLoss, WeibullLoss, GeneralizedGammaLoss

from autocurve.survival.aft import ExponentialSurvivalEvaluator, WeibullSurvivalEvaluator, GeneralizedGammaSurvivalEvaluator

from autocurve.survival import _BatchRepSurv

class WeibullSurv(_BatchRepSurv):
	
	def __init__(self, net, loss=None, optimizer=None, device=None, gamma=0, window=2, scale=10, scale_target=0.2, temporal_norm=100):
		if(loss is None): loss=WeibullLoss(gamma=gamma, window=window, scale=scale, scale_target=scale_target)
		super(WeibullSurv, self).__init__(net, loss, optimizer, device)
		
		self.scale=scale
		self.scale_target=scale_target
		self.window=window
		self.temporal_norm=temporal_norm
	
	def compute_loss(self, batch):
		durations=batch.durations.to(device=self.device)
		censoring=batch.censoring.to(device=self.device)
		
		return self.loss(self.net(batch), durations, censoring, norm=self.temporal_norm, log_mean=self.log_mean, log_std=self.log_std)
		
	def predict_surv(self, dataloader, batch_size=8224, numpy=None, eval_=True, to_cpu=False, num_workers=0, temporal_norm=100, device="cuda:0"):
		
		all_lam, all_k, all_times, all_events = [], [], [], []
		self.net.eval()
		with torch.no_grad():
			for batch in dataloader:
				durations = batch.durations.to(device)
				event = batch.censoring.to(device)  # <-- already 1=event, 0=censored

				theta = self.net(batch)			 # <-- now model outputs lambda
				lam = ((torch.exp(self.scale*theta[:,0])))#change this to optional
				k = torch.exp(theta[:,1])+1e-6

				all_lam.append(lam.cpu())
				all_k.append(k.cpu())
				all_times.append(durations.cpu())
				all_events.append(event.cpu())

		self.lam = torch.cat(all_lam).numpy()
		self.k = torch.cat(all_k).numpy()
		self.time = torch.cat(all_times).numpy()
		self.event = torch.cat(all_events).numpy().astype(int)
		
		valid = self.time >= 0
		lam = self.lam[valid,]
		k = self.k[valid,]
		time = self.time[valid]
		event = self.event[valid]

		t_min = max(0.0, float(time.min()))
		t_max = float(time.max())
		times = np.linspace(t_min, t_max, 1000)

		norm_times=self.scale*(np.log(times)-self.log_mean)/self.log_std#normalize times, the probability is the same because we are innormalized space.

		return np.exp(- np.exp(k[None, :] * (norm_times[:, None] - np.log(lam[None, :])))), times
	
	def compute_val_metrics(self, dataloader, temporal_norm=100):
		"""Return the ibs"""
		val_evaluator=WeibullSurvivalEvaluator(self.net, dataloader, log_mean=self.log_mean, log_std=self.log_std, scale=self.scale, scale_target=self.scale_target)
		return val_evaluator(verbose=True, return_weighted=True, norm=temporal_norm)[:,1].sum().item()
	
	def compute_baseline_hazard(self, temporal_norm=100):
		
		#compute times
		times=torch.linspace(0.36,800,1000).to(device=self.device)
		
		with torch.no_grad():
			#norm_times=times/temporal_norm

			log_times=(times).log()
			norm_times=self.scale*(log_times-self.log_mean)/self.log_std
			
			k=self.net.w
			lam=self.net.head.bias

			return times.cpu().numpy(), ((k-lam)+(k.exp()-1)*(norm_times-lam)).exp().cpu().numpy()#((k/lam) * (norm_times/lam)**(k-1)).cpu().numpy()
	
class ExponentialSurv(WeibullSurv):
	
	def __init__(self, net, loss=None, optimizer=None, device=None, gamma=0, window=2, scale=10, scale_target=0.2, temporal_norm=100):
		if(loss is None): loss=ExponentialLoss(gamma=gamma, window=window, scale=scale, scale_target=scale_target)
		super(ExponentialSurv, self).__init__(net, loss=loss, device=device, gamma=gamma, optimizer=optimizer, )
		
		self.scale=scale
		self.scale_target=scale_target
		self.window=window

		self.temporal_norm=temporal_norm
		
	def predict_surv(self, dataloader, batch_size=8224, numpy=None, eval_=True, to_cpu=False, num_workers=0, temporal_norm=100, device="cuda:0"):
		
		all_lam, all_k, all_times, all_events = [], [], [], []
		self.net.eval()
		with torch.no_grad():
			for batch in dataloader:
				durations = batch.durations.to(device)
				event = batch.censoring.to(device)  # <-- already 1=event, 0=censored
				
				theta = self.net(batch)			 # <-- now model outputs lambda
				lam = ((torch.exp(self.scale*theta[:,0])))#change this to optional
				k = torch.ones_like(lam)

				all_lam.append(lam.cpu())
				all_k.append(k.cpu())
				all_times.append(durations.cpu())
				all_events.append(event.cpu())

		self.lam = torch.cat(all_lam).numpy()
		self.k = torch.cat(all_k).numpy()
		self.time = torch.cat(all_times).numpy()
		self.event = torch.cat(all_events).numpy().astype(int)
		
		valid = self.time >= 0
		lam = self.lam[valid,]
		k = self.k[valid,]
		time = self.time[valid]
		event = self.event[valid]

		t_min = max(0.0, float(time.min()))
		t_max = float(time.max())
		times = np.linspace(t_min, t_max, 1000)
		norm_times=self.scale_target*self.scale*(np.log(times+1e-3)-self.log_mean)/self.log_std#normalize times, the probability is the same because we are innormalized space.

		return np.exp(- np.exp(k[None, :]*(norm_times[:, None] - np.log(lam[None, :])))), times
		#return np.exp(- ((times[:, None] )/ lam[None, :]) ** k[None, :]), times
	
	def compute_val_metrics(self, dataloader, temporal_norm=100):
		"""Return the ibs"""
		val_evaluator=ExponentialSurvivalEvaluator(self.net, dataloader, log_mean=self.log_mean, log_std=self.log_std, scale=self.scale, scale_target=self.scale_target)
		return val_evaluator(verbose=True, return_weighted=True, norm=temporal_norm)[:,1].sum().item()
	
	def compute_baseline_hazard(self, temporal_norm=100):
		
		#compute times
		times=torch.linspace(0.36,800,1000).to(device=self.device)
		
		with torch.no_grad():

			lam=torch.exp(self.net.head.bias)
		
			return times.cpu().numpy(), (lam).repeat(times.shape[0]).cpu().numpy()

class GeneralizedGammaSurv(_BatchRepSurv):
	
	def __init__(self, net, loss=None, optimizer=None, device=None, gamma=0, window=2, scale=10, scale_target=0.2, temporal_norm=100):
		if(loss is None): loss=GeneralizedGammaLoss(gamma=gamma, window=window, scale=scale, scale_target=scale_target)
		super(GeneralizedGammaSurv, self).__init__(net, loss, optimizer, device)
		
		self.scale=scale
		self.scale_target=scale_target
		self.window=window

		self.temporal_norm=temporal_norm
	
	def compute_loss(self, batch):
		durations=batch.durations.to(device=self.device)
		censoring=batch.censoring.to(device=self.device)
		
		return self.loss(self.net(batch), durations, censoring, norm=self.temporal_norm, log_mean=self.log_mean, log_std=self.log_std)
	
	def predict_surv(self, dataloader, batch_size=8224, numpy=None, eval_=True, to_cpu=False, num_workers=0, temporal_norm=100, device="cuda:0"):
		all_a, all_d, all_p, all_times, all_events = [], [], [], [], []

		self.net.eval()
		with torch.no_grad():
			for batch in dataloader:
				durations = batch.durations.to(device)
				event = batch.censoring.to(device)  # <-- already 1=event, 0=censored

				theta = self.net(batch)			 # <-- now model outputs lambda
				a = ((torch.exp(self.scale*theta[:,0])))#change this to optional
				d = torch.exp(theta[:,1])+1e-6
				p = torch.exp(theta[:,2])+1e-6

				all_a.append(a.cpu())
				all_d.append(d.cpu())
				all_p.append(p.cpu())
				all_times.append(durations.cpu())
				all_events.append(event.cpu())

		self.a = torch.cat(all_a).numpy()
		self.d = torch.cat(all_d).numpy()
		self.p = torch.cat(all_p).numpy()
		self.time = torch.cat(all_times).numpy()
		self.event = torch.cat(all_events).numpy().astype(int)

		self.surv_dfs = []

		valid = self.time >= 0
		a = self.a[valid,]
		d = self.d[valid,]
		p = self.p[valid,]
		time = self.time[valid]
		event = self.event[valid]

		t_min = max(0.0, float(time.min()))
		t_max = float(time.max())
		times = np.linspace(t_min, t_max, 1000)

		norm_times=self.scale_target*self.scale*(np.log(times)-self.log_mean)/self.log_std#normalize times, the probability is the same because we are innormalized space.

		# Generalized Gamma survival: S(t|x) = exp(-(t/lam)^k)
		with torch.no_grad(): surv = gammaincc(torch.tensor(d[None,:]/p[None,:]), torch.tensor(((np.exp(norm_times[:, None]) )/ a[None, :]) ** p[None, :])).numpy()

		return surv, times
	
	def compute_val_metrics(self, dataloader, temporal_norm=100):
		"""Return the ibs"""
		val_evaluator=GeneralizedGammaSurvivalEvaluator(self.net, dataloader, log_mean=self.log_mean, log_std=self.log_std, scale=self.scale, scale_target=self.scale_target)
		return val_evaluator(verbose=True, return_weighted=True, norm=temporal_norm)[:,1].sum().item()
	
	def compute_baseline_hazard(self, temporal_norm=100):
		
		#compute times
		times=torch.linspace(0.36,800,1000).to(device=self.device)
		
		with torch.no_grad():
			#norm_times=times/temporal_norm

			log_times=(times).log()
			norm_times=self.scale_target*self.scale*(log_times-self.log_mean)/self.log_std
			
			d=self.net.w[0]
			p=self.net.w[1]
			a=self.net.head.bias
			
			s=d-p
			z=p*(norm_times-a)
			
			num=(p + norm_times*(d-1) + (-z)).exp()
			
			den=gammaincc(s.exp(),z.exp()) * torch.special.gammaln(s.exp()).exp() * a.exp()**d.exp()
			
			return times.cpu().numpy(), (num/den).cpu().numpy()