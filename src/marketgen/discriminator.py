"""Matched one-step discrimination from real histories and candidate next events."""

import numpy as np
import torch
from torch import nn


def roc_curve(positive_scores, negative_scores):
    """ROC for the supplied class scores, grouping all equal scores before integration."""
    positive_scores = np.asarray(positive_scores, dtype=float).ravel()
    negative_scores = np.asarray(negative_scores, dtype=float).ravel()
    if not len(positive_scores) or not len(negative_scores):
        raise ValueError("Both event classes must be nonempty")
    scores = np.concatenate([positive_scores, negative_scores])
    if not np.all(np.isfinite(scores)):
        raise ValueError("Classifier returned non-finite scores")
    order = np.argsort(-scores)
    terminal = np.r_[scores[order][:-1] != scores[order][1:], True]
    pos = order < len(positive_scores)
    tpr = np.r_[0.0, np.cumsum(pos)[terminal] / len(positive_scores)]
    fpr = np.r_[0.0, np.cumsum(~pos)[terminal] / len(negative_scores)]
    auc = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)
    return fpr, tpr, float(auc)


class ConditionalDiscriminator(nn.Module):
    """Read recent history once and score two candidates against that context."""

    def __init__(self, history_features, candidate_features, width=32):
        super().__init__()
        self.history = nn.GRU(history_features, width, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(width + history_features + candidate_features, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x, candidates):
        _, state = self.history(x)
        # The latest quote receives a direct connection so that instantaneous
        # state constraints remain visible even if the GRU forgets them.
        h = torch.cat([state[-1], x[:, -1]], dim=-1)
        h = h[:, None].expand(-1, candidates.shape[1], -1)
        return self.classifier(torch.cat([h, candidates], dim=-1)).squeeze(-1)


def _paired_inputs(history, generated, observed):
    history, generated, observed = [
        np.asarray(x, dtype=np.float32) for x in (history, generated, observed)
    ]
    if history.ndim != 3 or not all(history.shape):
        raise ValueError("Expected nonempty history [N, W, F]")
    if generated.shape != observed.shape or generated.ndim != 2 or len(generated) != len(history):
        raise ValueError("Need matching real and generated candidate arrays [N, D]")
    if not all(np.all(np.isfinite(x)) for x in (history, generated, observed)):
        raise ValueError("Supply finite real and generated pairs from valid histories")
    return history, np.stack([generated, observed], axis=1)


def _standardize(train, test, device):
    if train.shape[1:] != test.shape[1:]:
        raise ValueError("Discriminator train and test arrays must have matching features")
    flat = train.reshape(-1, train.shape[-1])
    mean = flat.mean(0, dtype=np.float64).astype(np.float32)
    std = flat.std(0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1
    return [torch.as_tensor((x - mean) / std, device=device) for x in (train, test)]


def fit_discriminator(
    train_history,
    train_generated,
    train_observed,
    test_history,
    test_generated,
    test_observed,
    *,
    seed=17,
    device="cpu",
    epochs=8,
    batch_size=256,
):
    """Return a conditional two-sample test on disjoint real-event origins.

    Prepare time-disjoint blocks *before* making the windows, or purge overlap.
    The first candidate in each pair is generated (positive), the second one
    observed. Both must share the same real history.
    The supplied history need only be the discriminator's recent window.
    AUC here measures detectability by this specific trained classifier.
    """
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    train_x, train_y = _paired_inputs(train_history, train_generated, train_observed)
    test_x, test_y = _paired_inputs(test_history, test_generated, test_observed)
    x_train, x_test = _standardize(train_x, test_x, device)
    y_train, y_test = _standardize(train_y, test_y, device)
    # Fixed updates and threshold, without selecting a model on evaluation AUC.
    with torch.inference_mode(False), torch.enable_grad(), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = ConditionalDiscriminator(train_x.shape[-1], train_y.shape[-1]).to(device)
        target = torch.tensor([1.0, 0.0], device=device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.001)
        for _ in range(epochs):
            for indices in torch.randperm(len(x_train)).split(batch_size):
                indices = indices.to(device)
                logits = net(x_train[indices], y_train[indices])
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, target.expand_as(logits)
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
        net.eval()
        with torch.no_grad():
            logits = torch.cat(
                [
                    net(h, y).cpu()
                    for h, y in zip(x_test.split(batch_size), y_test.split(batch_size))
                ]
            ).numpy()
    fpr, tpr, auc = roc_curve(logits[:, 0], logits[:, 1])
    accuracy = ((logits[:, 0] >= 0).sum() + (logits[:, 1] < 0).sum()) / logits.size
    # Keep complete resolution for the metric, coarsen the plotted line only.
    sample = np.linspace(0, len(fpr) - 1, min(len(fpr), 513), dtype=int)
    return dict(
        auc=auc,
        accuracy=float(accuracy),
        n_train=len(train_x),
        n_test=len(test_x),
        history=int(train_x.shape[1]),
        epochs=epochs,
        seed=seed,
        fpr=fpr[sample].tolist(),
        tpr=tpr[sample].tolist(),
    )
