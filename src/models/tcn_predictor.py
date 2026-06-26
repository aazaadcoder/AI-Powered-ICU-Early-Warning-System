"""
Temporal Convolutional Network (TCN) for Vital Sign Forecasting.

Implements:
  - Dilated causal convolutions with residual connections
  - Multi-horizon prediction (15, 30, 60 minutes ahead)
  - Prediction error (calibrated) as anomaly signal
  - Channel-specific and cross-channel fusion variants
  - Uncertainty quantification via Monte Carlo Dropout

Architecture Reference:
  Bai et al. (2018). "An Empirical Evaluation of Generic Convolutional and
  Recurrent Networks for Sequence Modeling." arXiv:1803.01271.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Dilated Causal Conv Block
# ---------------------------------------------------------------------------

class CausalConv1d(nn.Module):
    """
    1D causal convolution: pads left only to preserve temporal causality.
    Ensures that the output at time t depends only on inputs at time <= t.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            dilation=dilation,
            padding=0,  # we handle padding manually
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, C, T) — PyTorch Conv1d convention
        x_padded = F.pad(x, (self.padding, 0))
        return self.conv(x_padded)


class DilatedResidualBlock(nn.Module):
    """
    Residual block with two dilated causal convolutions + weight norm.

    Receptive field per block = 2 * (kernel_size - 1) * dilation + 1
    Total receptive field after L blocks = sum over dilations
    """

    def __init__(
        self,
        n_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.conv1 = nn.utils.weight_norm(
            CausalConv1d(n_channels, n_channels, kernel_size, dilation)
        )
        self.conv2 = nn.utils.weight_norm(
            CausalConv1d(n_channels, n_channels, kernel_size, dilation)
        )
        self.norm1 = nn.GroupNorm(num_groups=min(8, n_channels), num_channels=n_channels)
        self.norm2 = nn.GroupNorm(num_groups=min(8, n_channels), num_channels=n_channels)
        self.dropout = nn.Dropout(dropout)
        self.residual_conv = (
            nn.Conv1d(n_channels, n_channels, 1)
            if False  # channels are same, no projection needed
            else nn.Identity()
        )
        self.activation = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, C_hidden, T)
        h = self.activation(self.norm1(self.conv1(x)))
        h = self.dropout(h)
        h = self.activation(self.norm2(self.conv2(h)))
        h = self.dropout(h)
        return h + x  # residual connection (channels are same size)


class TCNBackbone(nn.Module):
    """
    Stack of dilated residual blocks with exponentially growing dilation.

    Dilation pattern: 1, 2, 4, 8, 16, ... (repeating if n_blocks > n_levels)
    Total receptive field: ~2^n_levels * kernel_size timesteps
    For n_levels=8, kernel_size=3: RF ≈ 768 time steps (at 1-min resolution: 12.8h)
    """

    def __init__(
        self,
        n_hidden: int,
        kernel_size: int = 3,
        n_levels: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList()
        for i in range(n_levels):
            dilation = 2 ** i
            self.blocks.append(
                DilatedResidualBlock(n_hidden, kernel_size, dilation, dropout)
            )

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, n_hidden, T)
        for block in self.blocks:
            x = block(x)
        return x

    @property
    def receptive_field(self) -> int:
        """Compute total receptive field in time steps."""
        kernel_size = 3  # default
        rf = 1
        for i in range(len(self.blocks)):
            dilation = 2 ** i
            rf += 2 * (kernel_size - 1) * dilation
        return rf


# ---------------------------------------------------------------------------
# Multi-Horizon Prediction Head
# ---------------------------------------------------------------------------

class MultiHorizonHead(nn.Module):
    """
    Predicts vital sign values at multiple future time horizons.

    For each horizon h in {15, 30, 60} minutes, produces:
      - Mean prediction: (B, C)
      - Log-variance:    (B, C) — for calibrated uncertainty
    """

    def __init__(
        self,
        n_hidden: int,
        output_dim: int,
        horizons: List[int],
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.horizons = horizons
        self.output_dim = output_dim

        # Separate head for each horizon
        self.heads = nn.ModuleDict({
            f"h{h}": nn.Sequential(
                nn.Linear(n_hidden, n_hidden // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(n_hidden // 2, output_dim * 2),  # mean + log_var
            )
            for h in horizons
        })

    def forward(self, h: Tensor) -> Dict[str, Tensor]:
        """
        Args:
            h: (B, n_hidden) — representation at the last time step

        Returns dict mapping horizon → {'mean': (B, C), 'log_var': (B, C)}
        """
        results = {}
        for horizon in self.horizons:
            out = self.heads[f"h{horizon}"](h)  # (B, C*2)
            mean, log_var = out.chunk(2, dim=-1)
            results[f"h{horizon}"] = {"mean": mean, "log_var": log_var}
        return results


# ---------------------------------------------------------------------------
# Main TCN Predictor
# ---------------------------------------------------------------------------

class TCNPredictor(nn.Module):
    """
    Temporal Convolutional Network for multi-horizon vital sign forecasting.

    The prediction error (observed vs. predicted at each horizon) serves as
    a complementary anomaly signal. Sudden large prediction errors indicate
    unexpected physiological shifts.

    Args:
        input_dim:     Number of physiological channels.
        n_hidden:      Number of hidden channels in TCN.
        kernel_size:   Convolution kernel size (3 or 5 recommended).
        n_levels:      Number of dilated blocks (receptive field grows as 2^n_levels).
        horizons:      Prediction horizons in minutes (e.g., [15, 30, 60]).
        dropout:       Dropout probability.
        channel_names: List of channel names for interpretability.
    """

    def __init__(
        self,
        input_dim: int = 8,
        n_hidden: int = 128,
        kernel_size: int = 3,
        n_levels: int = 8,
        horizons: Optional[List[int]] = None,
        dropout: float = 0.1,
        channel_names: Optional[List[str]] = None,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.n_hidden = n_hidden
        self.horizons = horizons or [15, 30, 60]
        self.channel_names = channel_names or [f"ch{i}" for i in range(input_dim)]

        # Input projection: C → n_hidden
        self.input_proj = nn.Conv1d(input_dim, n_hidden, kernel_size=1)

        # TCN backbone
        self.backbone = TCNBackbone(n_hidden, kernel_size, n_levels, dropout)

        # Multi-horizon prediction heads
        self.prediction_head = MultiHorizonHead(
            n_hidden, input_dim, self.horizons, dropout
        )

        # Anomaly scoring head: detect anomalous patterns in the hidden space
        self.anomaly_head = nn.Sequential(
            nn.Linear(n_hidden, n_hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(n_hidden // 2, input_dim),  # per-channel anomaly score
        )

        # Cross-channel fusion: learn interactions between channels
        self.cross_channel_fusion = nn.Sequential(
            nn.Linear(n_hidden, n_hidden),
            nn.GELU(),
            nn.Linear(n_hidden, n_hidden),
        )
        self.fusion_gate = nn.Sequential(
            nn.Linear(n_hidden * 2, n_hidden),
            nn.Sigmoid(),
        )

    def forward(
        self,
        x: Tensor,
        return_all_timesteps: bool = False,
    ) -> Dict[str, Tensor]:
        """
        Args:
            x:                   (B, T, C) input vital sign sequence
            return_all_timesteps: If True, return predictions for all time steps

        Returns dict:
            'predictions':       {f'h{horizon}': {'mean': (B,C), 'log_var': (B,C)}}
            'hidden':            (B, T, n_hidden) or (B, n_hidden) if last step only
            'channel_anomaly':   (B, C) per-channel anomaly scores
            'anomaly_score':     (B,) scalar anomaly score
        """
        B, T, C = x.shape

        # Convert to (B, C, T) for Conv1d
        x_t = x.permute(0, 2, 1)

        # Input projection
        h = self.input_proj(x_t)  # (B, n_hidden, T)

        # TCN backbone
        h = self.backbone(h)  # (B, n_hidden, T)

        # Cross-channel fusion at each time step
        h_time_major = h.permute(0, 2, 1)  # (B, T, n_hidden)
        h_fused = self.cross_channel_fusion(h_time_major)
        gate = self.fusion_gate(torch.cat([h_time_major, h_fused], dim=-1))
        h_combined = gate * h_fused + (1 - gate) * h_time_major  # (B, T, n_hidden)

        # Use last time step for prediction (causal: only past info)
        h_last = h_combined[:, -1, :]  # (B, n_hidden)

        # Multi-horizon predictions
        predictions = self.prediction_head(h_last)

        # Per-channel anomaly score from hidden representation
        channel_anomaly = torch.sigmoid(self.anomaly_head(h_last))  # (B, C)
        anomaly_score = channel_anomaly.mean(dim=-1)  # (B,)

        result = {
            "predictions": predictions,
            "hidden": h_combined if return_all_timesteps else h_last,
            "channel_anomaly": channel_anomaly,
            "anomaly_score": anomaly_score,
        }
        return result

    def compute_forecast_loss(
        self,
        outputs: Dict[str, Tensor],
        targets: Dict[str, Tensor],
        loss_type: str = "nll",
    ) -> Dict[str, Tensor]:
        """
        Compute forecasting loss across all horizons.

        Args:
            outputs: Forward pass output dict
            targets: Dict mapping f'h{horizon}' → (B, C) ground truth values
            loss_type: 'mse', 'mae', or 'nll' (negative log likelihood, uses log_var)

        Returns:
            losses: Dict with per-horizon losses and 'total'
        """
        losses = {}
        for horizon in self.horizons:
            key = f"h{horizon}"
            if key not in targets:
                continue

            pred = outputs["predictions"][key]
            y = targets[key]

            if loss_type == "nll":
                # Gaussian NLL: -log p(y | mu, sigma^2)
                mu = pred["mean"]
                log_var = pred["log_var"].clamp(-6, 6)
                nll = 0.5 * (log_var + (y - mu).pow(2) / log_var.exp())
                losses[key] = nll.mean()
            elif loss_type == "mae":
                losses[key] = F.l1_loss(pred["mean"], y)
            else:  # mse
                losses[key] = F.mse_loss(pred["mean"], y)

        losses["total"] = sum(losses.values())
        return losses

    def compute_prediction_error(
        self,
        predictions: Dict[str, Tensor],
        observations: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        """
        Compute normalised prediction errors for anomaly scoring.

        Large prediction errors = unexpected vital sign changes = potential anomaly.

        Args:
            predictions: {f'h{horizon}': {'mean': (B,C), 'log_var': (B,C)}}
            observations: {f'h{horizon}': (B,C)}

        Returns:
            errors: {f'h{horizon}': {'mae': (B,C), 'z_score': (B,C), 'anomaly_prob': (B,C)}}
        """
        errors = {}
        for horizon in self.horizons:
            key = f"h{horizon}"
            if key not in observations:
                continue
            mu = predictions[key]["mean"]
            log_var = predictions[key]["log_var"].clamp(-6, 6)
            std = torch.exp(0.5 * log_var).clamp(min=1e-3)
            y = observations[key]

            mae = (y - mu).abs()
            z_score = (y - mu).abs() / std
            # Anomaly probability under Gaussian model: P(|y - mu| > threshold)
            anomaly_prob = 2 * (1 - torch.distributions.Normal(0, 1).cdf(z_score.clamp(max=10)))

            errors[key] = {
                "mae": mae,
                "z_score": z_score,
                "anomaly_prob": anomaly_prob,
                "std": std,
            }
        return errors

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        x: Tensor,
        mc_samples: int = 30,
    ) -> Dict[str, Tensor]:
        """
        MC Dropout uncertainty estimation for predictions.

        Args:
            x:          (B, T, C)
            mc_samples: Number of MC forward passes

        Returns:
            For each horizon: mean, std, and 90% prediction interval
        """
        # Enable dropout at inference
        def enable_mc_dropout(m):
            if isinstance(m, nn.Dropout):
                m.train()

        self.eval()
        self.apply(enable_mc_dropout)

        all_preds = {f"h{h}": [] for h in self.horizons}

        for _ in range(mc_samples):
            out = self.forward(x)
            for h in self.horizons:
                all_preds[f"h{h}"].append(out["predictions"][f"h{h}"]["mean"])

        results = {}
        for h in self.horizons:
            preds = torch.stack(all_preds[f"h{h}"], dim=0)  # (MC, B, C)
            results[f"h{h}"] = {
                "mean": preds.mean(dim=0),
                "std": preds.std(dim=0),
                "lower_90": preds.quantile(0.05, dim=0),
                "upper_90": preds.quantile(0.95, dim=0),
            }

        self.eval()  # disable dropout again
        return results

    def get_channel_receptive_field(self) -> Dict[str, int]:
        """Return receptive field information per channel."""
        rf = self.backbone.receptive_field
        return {
            "receptive_field_steps": rf,
            "receptive_field_minutes": rf,  # assumes 1-min resolution
            "receptive_field_hours": rf / 60,
        }


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def build_tcn_predictor(config: dict) -> TCNPredictor:
    """Build TCNPredictor from config dict."""
    return TCNPredictor(
        input_dim=config.get("input_dim", 8),
        n_hidden=config.get("n_hidden", 128),
        kernel_size=config.get("kernel_size", 3),
        n_levels=config.get("n_levels", 8),
        horizons=config.get("horizons", [15, 30, 60]),
        dropout=config.get("dropout", 0.1),
        channel_names=config.get("channel_names", None),
    )


if __name__ == "__main__":
    torch.manual_seed(42)
    model = TCNPredictor(
        input_dim=8, n_hidden=128, kernel_size=3,
        n_levels=8, horizons=[15, 30, 60]
    )

    rf_info = model.get_channel_receptive_field()
    print(f"Receptive field: {rf_info['receptive_field_hours']:.1f} hours")

    x = torch.randn(4, 60, 8)
    out = model(x)
    print(f"Anomaly score:    {out['anomaly_score'].shape}")      # (4,)
    print(f"Channel anomaly:  {out['channel_anomaly'].shape}")    # (4, 8)
    print(f"H15 pred shape:   {out['predictions']['h15']['mean'].shape}")  # (4, 8)

    # Compute forecast loss with dummy targets
    targets = {
        "h15": x[:, -1, :] + torch.randn(4, 8) * 0.1,
        "h30": x[:, -1, :] + torch.randn(4, 8) * 0.2,
        "h60": x[:, -1, :] + torch.randn(4, 8) * 0.3,
    }
    losses = model.compute_forecast_loss(out, targets, loss_type="nll")
    print(f"Forecast loss:    {losses['total'].item():.4f}")

    # MC uncertainty
    mc_out = model.predict_with_uncertainty(x[:1], mc_samples=5)
    print(f"MC mean shape:    {mc_out['h15']['mean'].shape}")
    print(f"MC 90% CI width:  {(mc_out['h15']['upper_90'] - mc_out['h15']['lower_90']).mean().item():.4f}")
    print("TCN predictor smoke test passed.")
