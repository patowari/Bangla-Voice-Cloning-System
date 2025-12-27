"""
Learning Rate Schedulers for TTS Training.
"""

import math
from typing import Optional

import torch
from torch.optim.lr_scheduler import _LRScheduler


class WarmupScheduler(_LRScheduler):
    """
    Learning rate scheduler with warmup and exponential decay.
    
    LR schedule:
    1. Warmup phase: Linear increase from init_lr to max_lr
    2. Decay phase: Exponential decay from max_lr
    
    This is the standard scheduler for VITS training.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int = 4000,
        init_lr: float = 1e-6,
        max_lr: float = 2e-4,
        decay_rate: float = 0.999875,
        last_epoch: int = -1
    ):
        """
        Initialize scheduler.
        
        Args:
            optimizer: Optimizer to schedule
            warmup_steps: Number of warmup steps
            init_lr: Initial learning rate (start of warmup)
            max_lr: Maximum learning rate (end of warmup)
            decay_rate: Exponential decay rate per step
            last_epoch: Last epoch (for resuming)
        """
        self.warmup_steps = warmup_steps
        self.init_lr = init_lr
        self.max_lr = max_lr
        self.decay_rate = decay_rate
        
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> float:
        """Get current learning rate."""
        step = self.last_epoch + 1
        
        if step < self.warmup_steps:
            # Linear warmup
            lr = self.init_lr + (self.max_lr - self.init_lr) * (step / self.warmup_steps)
        else:
            # Exponential decay
            lr = self.max_lr * (self.decay_rate ** (step - self.warmup_steps))
        
        return lr

    def get_last_lr(self) -> list[float]:
        """Get last computed learning rate."""
        return [self.get_lr()]

    def step(self, epoch: int | None = None) -> None:
        """Update learning rate."""
        if epoch is None:
            self.last_epoch += 1
        else:
            self.last_epoch = epoch
        
        lr = self.get_lr()
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def state_dict(self) -> dict:
        """Return scheduler state."""
        return {
            "last_epoch": self.last_epoch,
            "warmup_steps": self.warmup_steps,
            "init_lr": self.init_lr,
            "max_lr": self.max_lr,
            "decay_rate": self.decay_rate,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        """Load scheduler state."""
        self.last_epoch = state_dict["last_epoch"]
        self.warmup_steps = state_dict["warmup_steps"]
        self.init_lr = state_dict["init_lr"]
        self.max_lr = state_dict["max_lr"]
        self.decay_rate = state_dict["decay_rate"]


class NoamScheduler(_LRScheduler):
    """
    Noam learning rate scheduler from "Attention Is All You Need".
    
    LR = d_model^(-0.5) * min(step^(-0.5), step * warmup_steps^(-1.5))
    
    Alternative scheduler that some find works well for transformers.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        d_model: int = 192,
        warmup_steps: int = 4000,
        factor: float = 1.0,
        last_epoch: int = -1
    ):
        """
        Initialize scheduler.
        
        Args:
            optimizer: Optimizer to schedule
            d_model: Model dimension (for scaling)
            warmup_steps: Number of warmup steps
            factor: Scaling factor
            last_epoch: Last epoch
        """
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.factor = factor
        
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> float:
        """Get current learning rate."""
        step = max(1, self.last_epoch + 1)
        
        scale = self.d_model ** (-0.5) * min(
            step ** (-0.5),
            step * self.warmup_steps ** (-1.5)
        )
        
        return self.factor * scale

    def get_last_lr(self) -> list[float]:
        """Get last computed learning rate."""
        return [self.get_lr()]

    def step(self, epoch: int | None = None) -> None:
        """Update learning rate."""
        if epoch is None:
            self.last_epoch += 1
        else:
            self.last_epoch = epoch
        
        lr = self.get_lr()
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr


class CosineAnnealingWarmup(_LRScheduler):
    """
    Cosine annealing with warmup.
    
    LR schedule:
    1. Warmup: Linear increase to max_lr
    2. Cosine decay to min_lr
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int = 4000,
        total_steps: int = 100000,
        min_lr: float = 1e-6,
        max_lr: float = 2e-4,
        last_epoch: int = -1
    ):
        """
        Initialize scheduler.
        
        Args:
            optimizer: Optimizer
            warmup_steps: Warmup steps
            total_steps: Total training steps
            min_lr: Minimum learning rate
            max_lr: Maximum learning rate
            last_epoch: Last epoch
        """
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.max_lr = max_lr
        
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> float:
        """Get current learning rate."""
        step = self.last_epoch + 1
        
        if step < self.warmup_steps:
            # Linear warmup
            return self.max_lr * (step / self.warmup_steps)
        else:
            # Cosine decay
            progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            progress = min(1.0, progress)
            
            return self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (
                1 + math.cos(math.pi * progress)
            )

    def get_last_lr(self) -> list[float]:
        """Get last computed learning rate."""
        return [self.get_lr()]

    def step(self, epoch: int | None = None) -> None:
        """Update learning rate."""
        if epoch is None:
            self.last_epoch += 1
        else:
            self.last_epoch = epoch
        
        lr = self.get_lr()
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr


def create_scheduler(
    scheduler_type: str,
    optimizer: torch.optim.Optimizer,
    **kwargs
) -> _LRScheduler:
    """
    Factory function to create scheduler.
    
    Args:
        scheduler_type: Type of scheduler ("warmup", "noam", "cosine")
        optimizer: Optimizer to schedule
        **kwargs: Scheduler-specific arguments
        
    Returns:
        LR scheduler instance
    """
    schedulers = {
        "warmup": WarmupScheduler,
        "exponential": WarmupScheduler,  # Alias
        "noam": NoamScheduler,
        "cosine": CosineAnnealingWarmup,
    }
    
    scheduler_class = schedulers.get(scheduler_type.lower())
    if scheduler_class is None:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")
    
    return scheduler_class(optimizer, **kwargs)
