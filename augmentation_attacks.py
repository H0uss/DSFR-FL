import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader, ConcatDataset
 
 
def _loader_to_tensors(loader):
    """Return (X: FloatTensor, y: LongTensor) from any DataLoader."""
    Xs, ys = [], []
    for batch in loader:
        x_batch, y_batch = batch[0], batch[1]
        Xs.append(x_batch.float())
        ys.append(y_batch.long())
    return torch.cat(Xs, dim=0), torch.cat(ys, dim=0)
 
 
def _tensors_to_loader(X, y, batch_size=24, shuffle=True):
    """Wrap (X, y) tensors back into a DataLoader."""
    dataset = TensorDataset(X, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


# ─────────────────────────────────────────────────────────────────────────────
# Attack 1 – Feature-Space Gaussian Perturbation
# ─────────────────────────────────────────────────────────────────────────────
 
def augment_gaussian_perturbation(loader, noise_scale=0.05, n_copies=1,
                                   batch_size=24):
    """
    Attack 1: Feature-Space Perturbation.
 
    For each existing sample x, generate n_copies perturbed versions:
        x̃ = x + ε · N(0, σ²_j)
    where σ²_j is estimated per feature from the dataset.
 
    The noise_scale ε is tuned to stay below the cosine similarity
    threshold τ used by honest clients (Eq. 3 in the paper), so synthetic
    samples appear distinct enough to inflate dataset size without real
    data acquisition.
 
    Args:
        loader      : current DataLoader of the free-rider client.
        noise_scale : ε — scaling factor applied to per-feature std.
        n_copies    : number of augmented copies per original sample.
        batch_size  : batch size for the returned DataLoader.
 
    Returns:
        DataLoader containing original + augmented samples.
    """
    X, y = _loader_to_tensors(loader)
 
    # Per-feature standard deviation (shape: [n_features])
    feat_std = X.std(dim=0).clamp(min=1e-6)
 
    augmented_X = []
    augmented_y = []
 
    for _ in range(n_copies):
        noise = torch.randn_like(X) * feat_std.unsqueeze(0) * noise_scale
        augmented_X.append(X + noise)
        augmented_y.append(y.clone())
 
    X_new = torch.cat(augmented_X, dim=0)
    y_new = torch.cat(augmented_y, dim=0)
 
    return _tensors_to_loader(X_new, y_new, batch_size=batch_size)
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Attack 2 – SMOTE-Based Oversampling
# ─────────────────────────────────────────────────────────────────────────────
 
def augment_smote(loader, k_neighbors=5, n_synthetic=None, batch_size=24):
    """
    Attack 2: SMOTE-Based Oversampling.
 
    Interpolates between an existing sample and one of its k nearest
    neighbours (within the same class):
        x̃ = x_i + λ · (x_nn - x_i),  λ ~ U(0, 1)
 
    Synthetic samples lie on the data manifold, making them harder to
    distinguish from genuine traffic captures.  Unlike Gaussian noise,
    SMOTE respects the local geometry of the feature space.
 
    Args:
        loader      : current DataLoader of the free-rider client.
        k_neighbors : number of nearest neighbours to sample from.
        n_synthetic : total synthetic samples to generate (default: same
                      as original dataset size, i.e. one copy).
        batch_size  : batch size for the returned DataLoader.
 
    Returns:
        DataLoader containing original + SMOTE-synthesised samples.
    """
    X, y = _loader_to_tensors(loader)
    n = X.shape[0]
 
    if n_synthetic is None:
        n_synthetic = n
 
    syn_X_list, syn_y_list = [], []
 
    classes = y.unique()
    for cls in classes:
        mask = (y == cls)
        X_cls = X[mask]
        n_cls = X_cls.shape[0]
 
        if n_cls < 2:
            # Cannot interpolate with a single sample — fall back to copy
            syn_X_list.append(X_cls)
            syn_y_list.append(y[mask])
            continue
 
        k = min(k_neighbors, n_cls - 1)
 
        # Pairwise squared distances (n_cls × n_cls)
        diff = X_cls.unsqueeze(1) - X_cls.unsqueeze(0)           # (n,n,d)
        dist2 = (diff ** 2).sum(dim=-1)                           # (n,n)
        # Exclude self (set diagonal to inf)
        dist2.fill_diagonal_(float('inf'))
        knn_idx = dist2.topk(k, largest=False, dim=1).indices     # (n,k)
 
        # Number of synthetic samples to generate for this class
        n_syn_cls = max(1, int(n_synthetic * n_cls / n))
 
        # Random source indices
        src = torch.randint(0, n_cls, (n_syn_cls,))
        # Random neighbour index (0..k-1) per source
        nbr_pos = torch.randint(0, k, (n_syn_cls,))
        nbr = knn_idx[src, nbr_pos]
 
        lam = torch.rand(n_syn_cls, 1)
        X_syn = X_cls[src] + lam * (X_cls[nbr] - X_cls[src])
        y_syn = torch.full((n_syn_cls,), cls.item(), dtype=y.dtype)
 
        syn_X_list.append(X_syn)
        syn_y_list.append(y_syn)
 
    X_syn_all = torch.cat(syn_X_list, dim=0)
    y_syn_all = torch.cat(syn_y_list, dim=0)
 
    X_new = torch.cat([X, X_syn_all], dim=0)
    y_new = torch.cat([y, y_syn_all], dim=0)
 
    return _tensors_to_loader(X_syn_all, y_syn_all, batch_size=batch_size)
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Attack 3 – Mixup Augmentation
# ─────────────────────────────────────────────────────────────────────────────
 
def augment_mixup(loader, alpha=0.4, n_synthetic=None, batch_size=24):
    """
    Attack 3: Mixup Augmentation.
 
    Convex combinations of random pairs of samples:
        x̃ = α·x_i + (1-α)·x_j,   α ~ Beta(alpha, alpha)
 
    Labels are also mixed (soft targets).  For IDS the mixed label is
    rounded to the majority class, so training remains tractable with a
    standard cross-entropy loss.
 
    The slight label distribution shift mimics genuine distributional
    drift in network traffic, making gradient-based detection harder
    because the local loss landscape genuinely shifts each round.
 
    Args:
        loader      : current DataLoader of the free-rider client.
        alpha       : Beta distribution concentration parameter.
        n_synthetic : total mixup samples to generate (default: same as
                      original dataset size).
        batch_size  : batch size for the returned DataLoader.
 
    Returns:
        DataLoader containing original + mixup samples.
    """
    X, y = _loader_to_tensors(loader)
    n = X.shape[0]
 
    if n_synthetic is None:
        n_synthetic = n
 
    # Sample λ from Beta(alpha, alpha) — shape: (n_synthetic,)
    beta_dist = torch.distributions.Beta(
        torch.tensor(alpha), torch.tensor(alpha)
    )
    lam = beta_dist.sample((n_synthetic,)).unsqueeze(1)   # (n_syn, 1)
 
    idx_i = torch.randint(0, n, (n_synthetic,))
    idx_j = torch.randint(0, n, (n_synthetic,))
 
    X_mix = lam * X[idx_i] + (1.0 - lam) * X[idx_j]
 
    # Hard label: majority class (deterministic, avoids fractional targets)
    lam_squeezed = lam.squeeze(1)
    y_mix = torch.where(lam_squeezed >= 0.5, y[idx_i], y[idx_j])
 
    X_new = torch.cat([X, X_mix], dim=0)
    y_new = torch.cat([y, y_mix], dim=0)
 
    return _tensors_to_loader(X_mix, y_mix, batch_size=batch_size)

