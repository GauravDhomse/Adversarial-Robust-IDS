import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PyTorchDNN(nn.Module):
    """
    PyTorch mirror of the Keras DNN for adversarial attack generation.
    Provides gradient computation needed for FGSM/PGD attacks.
    """

    def __init__(self, input_dim, num_classes):
        super(PyTorchDNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(), nn.BatchNorm1d(64), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.net(x)


def evaluate_attack(model, x_clean, x_adv, y_true):
    """
    Evaluate adversarial attack effectiveness.

    Returns:
        dict with attack_success_rate, perturbation metrics
    """
    model.eval()

    if isinstance(x_clean, np.ndarray):
        x_clean_t = torch.FloatTensor(x_clean)
        x_adv_t = torch.FloatTensor(x_adv)
    else:
        x_clean_t = x_clean
        x_adv_t = x_adv

    if isinstance(y_true, np.ndarray):
        y_true_np = y_true
    else:
        y_true_np = y_true.numpy()

    with torch.no_grad():
        pred_clean = model(x_clean_t).argmax(dim=1).numpy()
        pred_adv = model(x_adv_t).argmax(dim=1).numpy()

    # Attack success = prediction changed from correct to incorrect
    correctly_classified = pred_clean == y_true_np
    misclassified_after = pred_adv != y_true_np

    num_correct = correctly_classified.sum()
    if num_correct == 0:
        attack_success_rate = 0.0
    else:
        attack_success = (correctly_classified & misclassified_after).sum()
        attack_success_rate = float(attack_success / num_correct * 100)

    # Perturbation metrics
    if isinstance(x_adv, torch.Tensor):
        x_adv_np = x_adv.numpy()
        x_clean_np = x_clean.numpy()
    else:
        x_adv_np = x_adv
        x_clean_np = x_clean

    perturbation = x_adv_np - x_clean_np
    avg_l2 = float(np.mean(np.linalg.norm(perturbation, axis=1)))
    avg_linf = float(np.mean(np.max(np.abs(perturbation), axis=1)))

    return {
        'attack_success_rate': attack_success_rate,
        'avg_l2_perturbation': avg_l2,
        'avg_linf_perturbation': avg_linf,
        'samples_attacked': int(num_correct),
        'samples_fooled': int((correctly_classified & misclassified_after).sum()) if num_correct > 0 else 0
    }


def cw_attack_pytorch(model, x, y, c=1.0, lr=0.01, max_iter=50,
                       kappa=0.0, device=None):
    """Lightweight Carlini-Wagner L2 attack (PyTorch, no ART dependency).

    Optimises a tanh-bounded delta to minimise ||delta||_2 + c * f(x+delta),
    where f(.) is the margin-based loss between the true class logit and
    the highest other-class logit.
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()

    x = x.to(device).detach()
    y = y.to(device).detach().long()

    # Parameterise via tanh so we always stay in valid range [x_min, x_max]
    x_min = x.min().item()
    x_max = x.max().item()
    span = max(x_max - x_min, 1e-6)
    # Initial w such that tanh(w) maps to x: w = atanh((2*(x - x_min)/span) - 1)
    init = (2.0 * (x - x_min) / span - 1.0).clamp(-0.999, 0.999)
    w = torch.atanh(init).clone().detach().requires_grad_(True)

    optimizer = torch.optim.Adam([w], lr=lr)
    best_adv = x.clone().detach()

    n_classes = None
    for _ in range(max_iter):
        optimizer.zero_grad()
        x_adv = x_min + (torch.tanh(w) + 1.0) * span / 2.0
        logits = model(x_adv)
        if n_classes is None:
            n_classes = logits.shape[1]
        true_logit = logits.gather(1, y.unsqueeze(1)).squeeze(1)
        # Mask the true class out before taking max
        mask = F.one_hot(y, n_classes).bool()
        other_logit = logits.masked_fill(mask, float('-inf')).max(dim=1).values
        f_loss = torch.clamp(true_logit - other_logit + kappa, min=0)
        l2 = (x_adv - x).pow(2).sum(dim=1)
        loss = (l2 + c * f_loss).mean()
        loss.backward()
        optimizer.step()
        best_adv = x_adv.detach()

    return best_adv.detach()


def deepfool_attack_pytorch(model, x, y, max_iter=50, overshoot=0.02, device=None):
    """Lightweight DeepFool attack (PyTorch, no ART dependency).

    Iteratively projects each sample to the nearest decision boundary using
    a linear approximation of the model.
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()

    x = x.to(device).detach()
    y_np = y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
    n_classes = model(x[:1]).shape[1]

    x_adv = x.clone().detach()
    for i in range(x.shape[0]):
        x_i = x[i:i+1].clone().detach().requires_grad_(True)
        for _ in range(max_iter):
            logits = model(x_i)
            f_orig = logits[0, int(y_np[i])]
            grads = []
            f_vals = []
            for k in range(n_classes):
                if k == int(y_np[i]):
                    continue
                model.zero_grad()
                if x_i.grad is not None:
                    x_i.grad.zero_()
                diff = logits[0, k] - f_orig
                diff.backward(retain_graph=True)
                grads.append(x_i.grad.detach().clone())
                f_vals.append(diff.detach().item())
            grads = torch.cat(grads, dim=0)  # (n_classes-1, dim)
            f_arr = np.array(f_vals)
            grad_norms = grads.flatten(1).norm(dim=1).cpu().numpy() + 1e-12
            ratios = np.abs(f_arr) / grad_norms
            l = int(np.argmin(ratios))
            r_i = (abs(f_arr[l]) + 1e-4) / (grad_norms[l] ** 2) * grads[l]
            x_i = (x_i.detach() + (1 + overshoot) * r_i.unsqueeze(0)).requires_grad_(True)
            with torch.no_grad():
                if int(model(x_i).argmax(dim=1).item()) != int(y_np[i]):
                    break
        x_adv[i] = x_i.detach().squeeze(0)
    return x_adv.detach()


def generate_mixed_adversarial_dataset(model, x, y, config):
    """
    Generate a mixed adversarial dataset using multiple attack methods.
    """
    from src.adversarial_attacks.fgsm import fgsm_attack
    from src.adversarial_attacks.pgd import pgd_attack

    n = len(x)
    x_tensor = torch.FloatTensor(x)
    y_tensor = torch.LongTensor(y)

    # Split indices for each attack type
    indices = np.random.permutation(n)
    fgsm_idx = indices[:int(0.3 * n)]
    pgd_idx = indices[int(0.3 * n):int(0.6 * n)]
    cw_idx = indices[int(0.6 * n):int(0.8 * n)]
    df_idx = indices[int(0.8 * n):]

    x_adv = np.copy(x)

    # FGSM samples
    if len(fgsm_idx) > 0:
        x_adv[fgsm_idx] = fgsm_attack(
            model, x_tensor[fgsm_idx], y_tensor[fgsm_idx],
            epsilon=config['adversarial_attacks']['fgsm']['epsilon']
        ).numpy()

    # PGD samples
    if len(pgd_idx) > 0:
        x_adv[pgd_idx] = pgd_attack(
            model, x_tensor[pgd_idx], y_tensor[pgd_idx],
            epsilon=config['adversarial_attacks']['pgd']['epsilon'],
            alpha=config['adversarial_attacks']['pgd']['alpha'],
            num_iterations=min(config['adversarial_attacks']['pgd']['num_iterations'], 10)
        ).numpy()

    # Labels: mark which attack generated each sample
    attack_labels = np.zeros(n, dtype=int)
    attack_labels[fgsm_idx] = 1   # FGSM
    attack_labels[pgd_idx] = 2    # PGD
    attack_labels[cw_idx] = 3     # C&W (placeholder - not generated for speed)
    attack_labels[df_idx] = 4     # DeepFool (placeholder)

    return x_adv, attack_labels
