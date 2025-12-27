"""
VITS Training Pipeline for Bangla TTS.

Training Strategy:
1. Start from pretrained multilingual VITS (or English VITS)
2. Replace/extend phoneme vocabulary for Bangla
3. Fine-tune on Bangla dataset
4. Optionally adapt to specific speakers
"""

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .losses import VITSLoss
from .schedulers import WarmupScheduler


@dataclass
class TrainingConfig:
    """Training configuration."""
    # Paths
    output_dir: Path = Path("checkpoints/vits")
    log_dir: Path = Path("logs/vits")
    
    # Training
    batch_size: int = 16
    max_epochs: int = 1000
    learning_rate: float = 2e-4
    betas: tuple = (0.8, 0.99)
    weight_decay: float = 0.01
    eps: float = 1e-9
    
    # Scheduler
    warmup_steps: int = 4000
    lr_decay: float = 0.999875
    
    # Gradient
    gradient_clip: float = 5.0
    gradient_accumulation_steps: int = 1
    
    # Mixed precision
    use_amp: bool = True
    
    # Checkpointing
    save_every_n_epochs: int = 10
    eval_every_n_steps: int = 1000
    keep_last_n_checkpoints: int = 5
    
    # Logging
    log_every_n_steps: int = 100
    
    # Data
    num_workers: int = 4
    
    # Loss weights
    mel_weight: float = 45.0
    kl_weight: float = 1.0
    duration_weight: float = 1.0
    feature_matching_weight: float = 2.0


class VITSTrainer:
    """
    Trainer for VITS model on Bangla TTS.
    
    Training workflow:
    1. Prepare dataset using DataPipeline
    2. Initialize trainer with model and data
    3. Call train() to start training
    4. Monitor with TensorBoard
    
    Example:
        >>> from src.models.vits_model import VITSModel
        >>> from src.preprocessing.data_pipeline import DataPipeline
        >>> 
        >>> # Prepare data
        >>> pipeline = DataPipeline()
        >>> train_loader = pipeline.get_dataloader("train", "data/processed", batch_size=16)
        >>> val_loader = pipeline.get_dataloader("val", "data/processed", batch_size=8)
        >>> 
        >>> # Initialize trainer
        >>> model = VITSModel()
        >>> trainer = VITSTrainer(model, train_loader, val_loader)
        >>> 
        >>> # Train
        >>> trainer.train()
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        config: TrainingConfig | None = None,
        device: str | None = None,
        resume_from: str | Path | None = None
    ):
        """
        Initialize trainer.
        
        Args:
            model: VITS model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            config: Training configuration
            device: Device to use
            resume_from: Path to checkpoint to resume from
        """
        self.config = config or TrainingConfig()
        
        # Determine device
        if device:
            self.device = device
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
        
        # Setup model
        self.model = model.to(self.device)
        
        # Data loaders
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Setup directories
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self.config.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize training components
        self._setup_optimizer()
        self._setup_scheduler()
        self._setup_loss()
        self._setup_amp()
        self._setup_logging()
        
        # Training state
        self.global_step = 0
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        
        # Resume if specified
        if resume_from:
            self.load_checkpoint(resume_from)
        
        logger.info(f"VITSTrainer initialized on {self.device}")

    def _setup_optimizer(self) -> None:
        """Setup optimizer."""
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            betas=self.config.betas,
            weight_decay=self.config.weight_decay,
            eps=self.config.eps
        )

    def _setup_scheduler(self) -> None:
        """Setup learning rate scheduler."""
        self.scheduler = WarmupScheduler(
            self.optimizer,
            warmup_steps=self.config.warmup_steps,
            init_lr=self.config.learning_rate / 100,
            max_lr=self.config.learning_rate,
            decay_rate=self.config.lr_decay
        )

    def _setup_loss(self) -> None:
        """Setup loss function."""
        self.loss_fn = VITSLoss(
            mel_weight=self.config.mel_weight,
            kl_weight=self.config.kl_weight,
            duration_weight=self.config.duration_weight,
            feature_matching_weight=self.config.feature_matching_weight
        )

    def _setup_amp(self) -> None:
        """Setup automatic mixed precision."""
        self.scaler = GradScaler() if self.config.use_amp else None

    def _setup_logging(self) -> None:
        """Setup TensorBoard logging."""
        self.writer = SummaryWriter(self.config.log_dir)

    def train(self) -> None:
        """Main training loop."""
        logger.info("Starting training...")
        
        try:
            for epoch in range(self.current_epoch, self.config.max_epochs):
                self.current_epoch = epoch
                
                # Training epoch
                train_loss = self._train_epoch()
                
                # Validation
                if self.val_loader is not None:
                    val_loss = self._validate()
                    
                    # Save best model
                    if val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        self.save_checkpoint("best_model.pt")
                        logger.info(f"New best model saved (val_loss: {val_loss:.4f})")
                
                # Regular checkpointing
                if (epoch + 1) % self.config.save_every_n_epochs == 0:
                    self.save_checkpoint(f"epoch_{epoch + 1}.pt")
                
                logger.info(
                    f"Epoch {epoch + 1}/{self.config.max_epochs} - "
                    f"Train Loss: {train_loss:.4f}"
                )
        
        except KeyboardInterrupt:
            logger.info("Training interrupted")
            self.save_checkpoint("interrupted.pt")
        
        finally:
            self.writer.close()
            logger.info("Training finished")

    def _train_epoch(self) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        for batch_idx, batch in enumerate(pbar):
            loss = self._train_step(batch)
            
            total_loss += loss
            num_batches += 1
            
            # Logging
            if self.global_step % self.config.log_every_n_steps == 0:
                self._log_training_step(loss)
            
            pbar.set_postfix({"loss": f"{loss:.4f}", "lr": f"{self.scheduler.get_lr():.2e}"})
        
        return total_loss / num_batches

    def _train_step(self, batch: dict) -> float:
        """Single training step."""
        # Move batch to device
        batch = self._to_device(batch)
        
        # Forward pass with AMP
        if self.config.use_amp:
            with autocast():
                outputs = self.model(batch)
                loss = self.loss_fn(outputs, batch)
        else:
            outputs = self.model(batch)
            loss = self.loss_fn(outputs, batch)
        
        # Scale loss for gradient accumulation
        loss = loss / self.config.gradient_accumulation_steps
        
        # Backward pass
        if self.config.use_amp:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
        
        # Optimizer step (with gradient accumulation)
        if (self.global_step + 1) % self.config.gradient_accumulation_steps == 0:
            if self.config.use_amp:
                self.scaler.unscale_(self.optimizer)
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.gradient_clip
            )
            
            if self.config.use_amp:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            
            self.optimizer.zero_grad()
            self.scheduler.step()
        
        self.global_step += 1
        
        return loss.item() * self.config.gradient_accumulation_steps

    def _validate(self) -> float:
        """Validation loop."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                batch = self._to_device(batch)
                outputs = self.model(batch)
                loss = self.loss_fn(outputs, batch)
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        self.writer.add_scalar("val/loss", avg_loss, self.global_step)
        
        return avg_loss

    def _to_device(self, batch: dict) -> dict:
        """Move batch tensors to device."""
        return {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

    def _log_training_step(self, loss: float) -> None:
        """Log training metrics."""
        self.writer.add_scalar("train/loss", loss, self.global_step)
        self.writer.add_scalar("train/lr", self.scheduler.get_lr(), self.global_step)

    def save_checkpoint(self, filename: str) -> Path:
        """Save training checkpoint."""
        checkpoint_path = self.config.output_dir / filename
        
        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.config.__dict__,
        }
        
        if self.scaler is not None:
            checkpoint["scaler"] = self.scaler.state_dict()
        
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Checkpoint saved: {checkpoint_path}")
        
        # Cleanup old checkpoints
        self._cleanup_checkpoints()
        
        return checkpoint_path

    def load_checkpoint(self, path: str | Path) -> None:
        """Load training checkpoint."""
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        
        checkpoint = torch.load(path, map_location=self.device)
        
        self.current_epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint.get("best_val_loss", float('inf'))
        
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        
        if self.scaler is not None and "scaler" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler"])
        
        logger.info(f"Resumed from {path} (epoch {self.current_epoch}, step {self.global_step})")

    def _cleanup_checkpoints(self) -> None:
        """Remove old checkpoints, keeping only the last N."""
        checkpoints = sorted(
            self.config.output_dir.glob("epoch_*.pt"),
            key=lambda p: int(p.stem.split("_")[1])
        )
        
        while len(checkpoints) > self.config.keep_last_n_checkpoints:
            oldest = checkpoints.pop(0)
            oldest.unlink()
            logger.debug(f"Removed old checkpoint: {oldest}")


class DistributedVITSTrainer(VITSTrainer):
    """
    Distributed training wrapper for multi-GPU training.
    
    Uses PyTorch DistributedDataParallel.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        config: TrainingConfig | None = None,
        local_rank: int = 0,
        world_size: int = 1
    ):
        """Initialize distributed trainer."""
        self.local_rank = local_rank
        self.world_size = world_size
        
        # Set device based on local rank
        device = f"cuda:{local_rank}"
        
        super().__init__(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config,
            device=device
        )
        
        # Wrap model with DDP
        if world_size > 1:
            self.model = torch.nn.parallel.DistributedDataParallel(
                self.model,
                device_ids=[local_rank],
                output_device=local_rank
            )
        
        logger.info(f"Distributed trainer initialized (rank {local_rank}/{world_size})")

    def _setup_logging(self) -> None:
        """Setup logging only on rank 0."""
        if self.local_rank == 0:
            super()._setup_logging()
        else:
            self.writer = None

    def _log_training_step(self, loss: float) -> None:
        """Log only on rank 0."""
        if self.local_rank == 0:
            super()._log_training_step(loss)

    def save_checkpoint(self, filename: str) -> Path | None:
        """Save only on rank 0."""
        if self.local_rank == 0:
            return super().save_checkpoint(filename)
        return None


def setup_distributed():
    """Setup distributed training environment."""
    import torch.distributed as dist
    
    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        
        return local_rank, world_size
    
    return 0, 1
