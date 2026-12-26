"""Minimal re-implementation of TURTLE (Gadetsky et al., ICML 2024, arXiv 2406.07236).

Searches for the labelling that is most linearly separable in several representation spaces:
  task encoder  tau(x) = mean_k softmax(theta_k . phi_k(x))
  inner problem w_k = few Adam steps of a linear classifier fitting tau on phi_k
  outer problem min_theta  sum_k CE(w_k . phi_k, tau)  -  gamma * sum_k H(mean softmax(theta_k phi_k))
`prior` optionally replaces the entropy term by KL(mean prediction || prior) (PET-TURTLE style).
"""
import torch
import torch.nn.functional as F


def turtle(spaces, K, steps=3000, inner=10, lr_outer=1e-3, lr_inner=1e-3, gamma=10.0,
           prior=None, seed=0, device="cuda", warm=True, return_probs=False):
    torch.manual_seed(seed)
    X = [F.normalize(torch.as_tensor(s, dtype=torch.float32, device=device), dim=1) for s in spaces]
    theta = [torch.nn.utils.parametrizations.weight_norm(torch.nn.Linear(x.shape[1], K)).to(device) for x in X]
    heads = [torch.nn.Linear(x.shape[1], K).to(device) for x in X]
    opt_theta = torch.optim.Adam([p for t in theta for p in t.parameters()], lr=lr_outer)
    opt_w = torch.optim.Adam([p for h in heads for p in h.parameters()], lr=lr_inner)
    prior_t = None if prior is None else torch.as_tensor(prior, dtype=torch.float32, device=device)
    for _ in range(steps):
        per_space = [F.softmax(t(x), dim=1) for t, x in zip(theta, X)]
        tau = torch.stack(per_space).mean(0)
        # inner: fit linear classifiers to the current (detached) labelling
        if not warm:
            for h in heads:
                h.reset_parameters()
        target = tau.detach()
        for _ in range(inner):
            loss_w = sum(-(target * F.log_softmax(h(x), dim=1)).sum(1).mean() for h, x in zip(heads, X))
            opt_w.zero_grad()
            loss_w.backward()
            opt_w.step()
        # outer: change the labelling so that the fitted classifiers explain it better
        outer = 0.0
        for h, x in zip(heads, X):
            with torch.no_grad():
                logp = F.log_softmax(h(x), dim=1)
            outer = outer - (tau * logp).sum(1).mean()
        reg = 0.0
        for p in per_space:
            m = p.mean(0).clamp_min(1e-8)
            if prior_t is None:
                reg = reg - (m * m.log()).sum()          # entropy (to be maximised)
            else:
                reg = reg - (m * (m / prior_t).log()).sum()  # negative KL to prior
        opt_theta.zero_grad()
        (outer - gamma * reg).backward()
        opt_theta.step()
    with torch.no_grad():
        tau = torch.stack([F.softmax(t(x), dim=1) for t, x in zip(theta, X)]).mean(0)
    return tau.cpu().numpy() if return_probs else tau.argmax(1).cpu().numpy()
