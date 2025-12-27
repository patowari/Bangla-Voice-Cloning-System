"""
Loss Functions for VITS Training.

VITS uses multiple loss components:
1. Reconstruction Loss (Mel spectrogram)
2. KL Divergence Loss (VAE)
3. Duration Loss
4. Adversarial Loss (Discriminator)
5. Feature Matching Loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VITSLoss(nn.Module):
    """
    Combined loss function for VITS training.
    
    Loss = mel_weight * L_mel + kl_weight * L_kl + duration_weight * L_dur + 
           feature_matching_weight * L_fm + L_adv
    """

    def __init__(
        self,
        mel_weight: float = 45.0,
        kl_weight: float = 1.0,
        duration_weight: float = 1.0,
        feature_matching_weight: float = 2.0
    ):
        super().__init__()
        self.mel_weight = mel_weight
        self.kl_weight = kl_weight
        self.duration_weight = duration_weight
        self.feature_matching_weight = feature_matching_weight

    def forward(
        self,
        outputs: dict,
        targets: dict
    ) -> torch.Tensor:
        """
        Compute total loss.
        
        Args:
            outputs: Model outputs containing:
                - mel_pred: Predicted mel spectrogram
                - z_p: Prior latent
                - m_p: Prior mean
                - logs_p: Prior log variance
                - z_q: Posterior latent
                - m_q: Posterior mean
                - logs_q: Posterior log variance
                - duration_pred: Predicted durations
                - disc_real_outputs: Discriminator outputs for real
                - disc_fake_outputs: Discriminator outputs for fake
                - fmap_real: Feature maps for real
                - fmap_fake: Feature maps for fake
            targets: Target values containing:
                - mel: Ground truth mel spectrogram
                - durations: Ground truth durations
                
        Returns:
            Total weighted loss
        """
        losses = {}
        
        # Mel reconstruction loss
        if "mel_pred" in outputs and "mel" in targets:
            losses["mel"] = self.mel_loss(
                outputs["mel_pred"],
                targets["mel"],
                targets.get("mel_lengths")
            )
        
        # KL divergence loss
        if all(k in outputs for k in ["m_p", "logs_p", "m_q", "logs_q"]):
            losses["kl"] = self.kl_loss(
                outputs["m_p"],
                outputs["logs_p"],
                outputs["m_q"],
                outputs["logs_q"],
                targets.get("mel_lengths")
            )
        
        # Duration loss
        if "duration_pred" in outputs and "durations" in targets:
            losses["duration"] = self.duration_loss(
                outputs["duration_pred"],
                targets["durations"],
                targets.get("phoneme_lengths")
            )
        
        # Feature matching loss
        if "fmap_real" in outputs and "fmap_fake" in outputs:
            losses["feature_matching"] = self.feature_matching_loss(
                outputs["fmap_real"],
                outputs["fmap_fake"]
            )
        
        # Adversarial loss (generator)
        if "disc_fake_outputs" in outputs:
            losses["adversarial"] = self.generator_adversarial_loss(
                outputs["disc_fake_outputs"]
            )
        
        # Combine losses with weights
        total_loss = torch.tensor(0.0, device=next(iter(losses.values())).device)
        
        if "mel" in losses:
            total_loss += self.mel_weight * losses["mel"]
        if "kl" in losses:
            total_loss += self.kl_weight * losses["kl"]
        if "duration" in losses:
            total_loss += self.duration_weight * losses["duration"]
        if "feature_matching" in losses:
            total_loss += self.feature_matching_weight * losses["feature_matching"]
        if "adversarial" in losses:
            total_loss += losses["adversarial"]
        
        return total_loss

    def mel_loss(
        self,
        mel_pred: torch.Tensor,
        mel_target: torch.Tensor,
        lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        """L1 loss on mel spectrogram."""
        if lengths is not None:
            # Masked loss
            mask = self._get_mask(mel_pred, lengths)
            loss = F.l1_loss(mel_pred * mask, mel_target * mask, reduction="sum")
            loss = loss / mask.sum()
        else:
            loss = F.l1_loss(mel_pred, mel_target)
        
        return loss

    def kl_loss(
        self,
        m_p: torch.Tensor,
        logs_p: torch.Tensor,
        m_q: torch.Tensor,
        logs_q: torch.Tensor,
        lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        KL divergence between posterior and prior.
        
        KL(q||p) = 0.5 * (log(σ_p²/σ_q²) + (σ_q² + (μ_q - μ_p)²)/σ_p² - 1)
        """
        kl = logs_p - logs_q - 0.5
        kl += 0.5 * (torch.exp(2 * logs_q) + (m_q - m_p) ** 2) * torch.exp(-2 * logs_p)
        
        if lengths is not None:
            mask = self._get_mask(kl, lengths)
            kl = (kl * mask).sum() / mask.sum()
        else:
            kl = kl.mean()
        
        return kl

    def duration_loss(
        self,
        duration_pred: torch.Tensor,
        duration_target: torch.Tensor,
        lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        """MSE loss on log durations."""
        # Durations are typically in log space
        duration_target = torch.log(duration_target.float() + 1)
        
        if lengths is not None:
            mask = self._get_mask_1d(duration_pred, lengths)
            loss = F.mse_loss(duration_pred * mask, duration_target * mask, reduction="sum")
            loss = loss / mask.sum()
        else:
            loss = F.mse_loss(duration_pred, duration_target)
        
        return loss

    def feature_matching_loss(
        self,
        fmap_real: list[torch.Tensor],
        fmap_fake: list[torch.Tensor]
    ) -> torch.Tensor:
        """Feature matching loss for GAN training."""
        loss = 0.0
        for fr, ff in zip(fmap_real, fmap_fake):
            for r, f in zip(fr, ff):
                loss += F.l1_loss(f, r.detach())
        return loss

    def generator_adversarial_loss(
        self,
        disc_outputs: list[torch.Tensor]
    ) -> torch.Tensor:
        """Generator adversarial loss (hinge loss)."""
        loss = 0.0
        for dg in disc_outputs:
            loss += torch.mean((1 - dg) ** 2)
        return loss

    def discriminator_loss(
        self,
        disc_real_outputs: list[torch.Tensor],
        disc_fake_outputs: list[torch.Tensor]
    ) -> torch.Tensor:
        """Discriminator loss."""
        loss = 0.0
        for dr, df in zip(disc_real_outputs, disc_fake_outputs):
            loss += torch.mean((1 - dr) ** 2) + torch.mean(df ** 2)
        return loss

    def _get_mask(
        self,
        tensor: torch.Tensor,
        lengths: torch.Tensor
    ) -> torch.Tensor:
        """Create mask for variable length sequences (2D)."""
        batch_size, _, max_len = tensor.shape
        mask = torch.arange(max_len, device=tensor.device)[None, :] < lengths[:, None]
        return mask.unsqueeze(1).float()

    def _get_mask_1d(
        self,
        tensor: torch.Tensor,
        lengths: torch.Tensor
    ) -> torch.Tensor:
        """Create mask for variable length sequences (1D)."""
        batch_size, max_len = tensor.shape
        mask = torch.arange(max_len, device=tensor.device)[None, :] < lengths[:, None]
        return mask.float()


class SpectrogramLoss(nn.Module):
    """
    Multi-resolution spectrogram loss.
    
    Computes L1 + L2 loss on spectrograms at multiple resolutions.
    """

    def __init__(
        self,
        fft_sizes: list[int] = [512, 1024, 2048],
        hop_sizes: list[int] = [50, 120, 240],
        win_lengths: list[int] = [240, 600, 1200],
        sample_rate: int = 22050
    ):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths
        self.sample_rate = sample_rate

    def forward(
        self,
        y_pred: torch.Tensor,
        y_target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute multi-resolution spectrogram loss.
        
        Args:
            y_pred: Predicted waveform
            y_target: Target waveform
            
        Returns:
            Combined loss
        """
        loss = 0.0
        
        for fft_size, hop_size, win_length in zip(
            self.fft_sizes, self.hop_sizes, self.win_lengths
        ):
            # Compute spectrograms
            spec_pred = self._compute_spectrogram(y_pred, fft_size, hop_size, win_length)
            spec_target = self._compute_spectrogram(y_target, fft_size, hop_size, win_length)
            
            # L1 loss
            loss += F.l1_loss(spec_pred, spec_target)
            
            # L2 loss (log magnitude)
            log_spec_pred = torch.log(spec_pred + 1e-7)
            log_spec_target = torch.log(spec_target + 1e-7)
            loss += F.mse_loss(log_spec_pred, log_spec_target)
        
        return loss / len(self.fft_sizes)

    def _compute_spectrogram(
        self,
        y: torch.Tensor,
        fft_size: int,
        hop_size: int,
        win_length: int
    ) -> torch.Tensor:
        """Compute magnitude spectrogram."""
        window = torch.hann_window(win_length, device=y.device)
        
        # Ensure proper dimensions
        if y.dim() == 3:
            y = y.squeeze(1)
        
        spec = torch.stft(
            y,
            n_fft=fft_size,
            hop_length=hop_size,
            win_length=win_length,
            window=window,
            return_complex=True
        )
        
        return torch.abs(spec)
