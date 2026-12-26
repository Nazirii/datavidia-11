"""Self-supervised location embedding: a small projection trained with InfoNCE where the positive of a
pre image is its own post image (same site, different date and perturbation). No labels involved.

Quality is measured objectively on held-out pairs: rank of a pre image's own post among ALL posts.
"""
import numpy as np
import torch
import torch.nn.functional as F


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def base_features(d):
    """(pre, post) matrices from a dino_*.npz: concatenated normalised CLS and mean-patch tokens, centred."""
    pre = np.concatenate([l2(d["cls_pre"]), l2(d["mean_pre"])], 1)
    post = np.concatenate([l2(d["cls_post"]), l2(d["mean_post"])], 1)
    mu = np.concatenate([pre, post]).mean(0)
    return (pre - mu).astype(np.float32), (post - mu).astype(np.float32)


def retrieval(zpre, zpost, idx):
    s = zpre[idx] @ zpost.T
    d = s[torch.arange(len(idx)), idx]
    rank = (s > d[:, None]).sum(1)
    return (rank == 0).float().mean().item(), (rank < 5).float().mean().item(), (rank < 50).float().mean().item()


class Proj(torch.nn.Module):
    def __init__(self, dim_in, dim=256, hidden=1024, p=0.3):
        super().__init__()
        self.lin = torch.nn.Linear(dim_in, dim)
        self.mlp = torch.nn.Sequential(torch.nn.Dropout(p), torch.nn.Linear(dim_in, hidden), torch.nn.GELU(),
                                       torch.nn.Dropout(p), torch.nn.Linear(hidden, dim))
        torch.nn.init.zeros_(self.mlp[-1].weight)
        torch.nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x):
        return F.normalize(self.lin(x) + self.mlp(x), dim=1)


def train(pre, post, tr, epochs=60, tau=0.07, lr=3e-4, batch=512, seed=0, device="cuda", verbose=None):
    torch.manual_seed(seed)
    pre_t = torch.from_numpy(pre).to(device)
    post_t = torch.from_numpy(post).to(device)
    tr = torch.as_tensor(tr, device=device)
    net = Proj(pre.shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        net.train()
        perm = tr[torch.randperm(len(tr), device=device)]
        for s in range(0, len(perm), batch):
            i = perm[s:s + batch]
            # feature-space jitter as light augmentation
            a = net(pre_t[i] + 0.01 * torch.randn_like(pre_t[i]))
            b = net(post_t[i] + 0.01 * torch.randn_like(post_t[i]))
            logits = a @ b.T / tau
            y = torch.arange(len(i), device=device)
            loss = (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if verbose is not None and (ep + 1) % verbose == 0:
            net.eval()
            with torch.no_grad():
                za, zb = net(pre_t), net(post_t)
            yield ep + 1, net, za, zb
    net.eval()
    with torch.no_grad():
        za, zb = net(pre_t), net(post_t)
    yield epochs, net, za, zb


def evaluate(path, seed=0):
    """Held-out retrieval before/after the projection; returns embeddings from a model trained on all pairs."""
    d = np.load(path)
    pre, post = base_features(d)
    n = len(pre)
    perm = np.random.default_rng(seed).permutation(n)
    te, tr = perm[: n // 5], perm[n // 5:]
    te_t = torch.as_tensor(te, device="cuda")
    base = retrieval(F.normalize(torch.from_numpy(pre).cuda(), dim=1), F.normalize(torch.from_numpy(post).cuda(), dim=1), te_t)
    print("frozen features   held-out R@1/5/50 =", np.round(base, 3))
    for ep, net, za, zb in train(pre, post, tr, verbose=15, seed=seed):
        print(f"projection ep {ep:3d} held-out R@1/5/50 =", np.round(retrieval(za, zb, te_t), 3))


def embeddings(path, epochs, seeds=(0, 1, 2)):
    """Average-of-seeds embedding of every pair (pre and post), trained on all pairs (unsupervised)."""
    d = np.load(path)
    pre, post = base_features(d)
    out = []
    for seed in seeds:
        *_, (_, net, za, zb) = train(pre, post, np.arange(len(pre)), epochs=epochs, seed=seed)
        out.append((za + zb).cpu().numpy())
    return l2(np.concatenate(out, 1))


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import ART
    evaluate(ART / f"dino_{sys.argv[1] if len(sys.argv) > 1 else 'lvd'}.npz")
