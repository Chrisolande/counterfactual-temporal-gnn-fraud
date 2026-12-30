from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from counterfraud.losses.focal import FocalLoss
from counterfraud.losses.weighted_bce import WeightedBCEWithLogitsLoss


class AmalgamLoss(nn.Module):
    """Composite training loss for CausalWaveModel:
        L = L_task(y, y_hat)
          + gamma_inv * L_task(y, y_hat_int)
          + gamma_cons * SymKL(p || p_int)
          + L_adv(GRL(z), c_loc, c_type)
    """

    def __init__(
        self,
        base_loss: str = "weighted_bce",
        pos_weight: float | None = None,
        focal_alpha: float = 0.75,
        focal_gamma: float = 2.0,
        gamma_inv: float = 0.5,
        gamma_cons: float = 0.25,
    ):
        super().__init__()
        if base_loss == "weighted_bce":
            self.task_loss = WeightedBCEWithLogitsLoss(pos_weight=pos_weight)
        elif base_loss == "focal":
            self.task_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        elif base_loss == "bce":
            self.task_loss = nn.BCEWithLogitsLoss()
        else:
            raise ValueError(f"Unknown base_loss '{base_loss}', expected weighted_bce|focal|bce")

        self.gamma_inv = gamma_inv
        self.gamma_cons = gamma_cons

    @staticmethod
    def symmetric_bernoulli_kl(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        p = torch.sigmoid(logits_a).clamp(eps, 1.0 - eps)
        q = torch.sigmoid(logits_b).clamp(eps, 1.0 - eps)
        kl_pq = p * torch.log(p / q) + (1.0 - p) * torch.log((1.0 - p) / (1.0 - q))
        kl_qp = q * torch.log(q / p) + (1.0 - q) * torch.log((1.0 - q) / (1.0 - p))
        return 0.5 * (kl_pq + kl_qp).mean()

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        logits_intervened: torch.Tensor | None = None,
        adv_logits: list[torch.Tensor] | None = None,
        confounder_targets: torch.Tensor | None = None,
        gamma_scale: float = 1.0,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        l_task = self.task_loss(logits, targets.float())
        total = l_task
        components: dict[str, torch.Tensor] = {"task_loss": l_task.detach()}

        if logits_intervened is not None and gamma_scale > 0.0:
            l_inv = self.task_loss(logits_intervened, targets.float())
            l_cons = self.symmetric_bernoulli_kl(logits, logits_intervened)
            total = total + (gamma_scale * self.gamma_inv) * l_inv + (gamma_scale * self.gamma_cons) * l_cons
            components["inv_loss"] = l_inv.detach()
            components["cons_loss"] = l_cons.detach()

        if adv_logits is not None and confounder_targets is not None and len(adv_logits) > 0:
            adv_terms = [
                F.cross_entropy(head_logits, confounder_targets[:, i].long())
                for i, head_logits in enumerate(adv_logits)
            ]
            l_adv = sum(adv_terms) / len(adv_terms)
            total = total + l_adv
            components["adv_loss"] = l_adv.detach()

        components["total_loss"] = total.detach()
        return total, components


class TemperatureScaler(nn.Module):
    """Post-hoc scalar temperature scaling fitted on Cal-Val NLL before ProtoCP."""

    def __init__(self, init_temp: float = 1.0):
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor(float(init_temp)).log())

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temp).clamp(0.05, 20.0).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = torch.exp(self.log_temp).clamp(0.05, 20.0)
        return logits / temp

    def fit(self, logits: torch.Tensor, targets: torch.Tensor, max_iter: int = 50) -> float:
        logits_det = logits.detach().float()
        targets_det = targets.detach().float()
        optimizer = torch.optim.LBFGS([self.log_temp], lr=0.1, max_iter=max_iter)

        def closure():
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(self.forward(logits_det), targets_det)
            loss.backward()
            return loss

        optimizer.step(closure)
        return self.temperature
