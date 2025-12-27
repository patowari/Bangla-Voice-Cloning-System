"""
Speaker Fine-Tuning for Voice Cloning.

Fine-tuning Strategy:
1. Speaker Adaptation (Recommended):
   - Freeze most of the model
   - Only train speaker embedding layers
   - Fast: 50-100 epochs
   - Requires: 5-30 minutes of target speaker audio

2. Full Fine-Tuning:
   - Unfreeze all layers with lower learning rate
   - Better quality but requires more data
   - Slower: 500+ epochs
   - Requires: 1+ hours of target speaker audio
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from loguru import logger
from torch.utils.data import DataLoader
from tqdm import tqdm

from .trainer import VITSTrainer, TrainingConfig


@dataclass
class FineTuneConfig:
    """Fine-tuning configuration."""
    # Mode
    mode: str = "speaker_adaptation"  # speaker_adaptation, full_finetune
    
    # Training
    epochs: int = 50
    learning_rate: float = 1e-5
    batch_size: int = 8
    
    # Layer freezing (for speaker adaptation)
    freeze_encoder: bool = True
    freeze_decoder: bool = False
    freeze_flow: bool = False
    freeze_duration_predictor: bool = False
    unfreeze_last_n_decoder_layers: int = 2
    
    # Regularization
    speaker_embedding_reg: float = 0.01  # L2 regularization on speaker embedding
    
    # Early stopping
    early_stopping: bool = True
    patience: int = 10
    min_delta: float = 0.001
    
    # Data augmentation
    augmentation_enabled: bool = True
    speed_perturb: bool = True
    speed_perturb_range: tuple = (0.9, 1.1)
    
    # Paths
    output_dir: Path = Path("checkpoints/finetune")
    base_model_path: Path | None = None


class SpeakerFineTuner:
    """
    Fine-tune TTS model for a specific speaker.
    
    This enables high-quality voice cloning by adapting the model
    to a target speaker's voice.
    
    Example:
        >>> from src.models.vits_model import VITSModel
        >>> 
        >>> # Load base model
        >>> base_model = VITSModel(model_path="checkpoints/vits/best_model.pt")
        >>> 
        >>> # Prepare target speaker data
        >>> target_data = [
        ...     {"audio": "speaker_audio_1.wav", "text": "transcript 1"},
        ...     {"audio": "speaker_audio_2.wav", "text": "transcript 2"},
        ...     # ... 50-100 utterances recommended
        ... ]
        >>> 
        >>> # Fine-tune
        >>> finetuner = SpeakerFineTuner(base_model)
        >>> finetuner.finetune(target_data, speaker_id="user_001")
    """

    def __init__(
        self,
        model: nn.Module,
        config: FineTuneConfig | None = None,
        device: str | None = None
    ):
        """
        Initialize fine-tuner.
        
        Args:
            model: Base VITS model to fine-tune
            config: Fine-tuning configuration
            device: Device to use
        """
        self.config = config or FineTuneConfig()
        
        if device:
            self.device = device
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
        
        self.model = model.to(self.device)
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"SpeakerFineTuner initialized (mode: {self.config.mode})")

    def finetune(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        speaker_id: str = "target_speaker"
    ) -> nn.Module:
        """
        Fine-tune model for target speaker.
        
        Args:
            train_loader: DataLoader with target speaker data
            val_loader: Optional validation DataLoader
            speaker_id: Identifier for the target speaker
            
        Returns:
            Fine-tuned model
        """
        logger.info(f"Starting fine-tuning for speaker: {speaker_id}")
        
        # Apply layer freezing based on mode
        self._configure_freezing()
        
        # Setup optimizer (only for unfrozen parameters)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        logger.info(f"Trainable parameters: {sum(p.numel() for p in trainable_params):,}")
        
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.config.learning_rate,
            weight_decay=0.01
        )
        
        # Training loop
        best_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.config.epochs):
            # Training
            train_loss = self._train_epoch(train_loader, optimizer, epoch)
            
            # Validation
            val_loss = None
            if val_loader is not None:
                val_loss = self._validate(val_loader)
            
            # Logging
            log_msg = f"Epoch {epoch + 1}/{self.config.epochs} - Train Loss: {train_loss:.4f}"
            if val_loss is not None:
                log_msg += f" - Val Loss: {val_loss:.4f}"
            logger.info(log_msg)
            
            # Early stopping check
            current_loss = val_loss if val_loss is not None else train_loss
            if current_loss < best_loss - self.config.min_delta:
                best_loss = current_loss
                patience_counter = 0
                self._save_checkpoint(speaker_id, "best")
            else:
                patience_counter += 1
            
            if self.config.early_stopping and patience_counter >= self.config.patience:
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break
        
        # Save final checkpoint
        self._save_checkpoint(speaker_id, "final")
        
        # Load best model
        best_path = self.config.output_dir / f"{speaker_id}_best.pt"
        if best_path.exists():
            self.model.load_state_dict(torch.load(best_path, map_location=self.device))
        
        logger.info(f"Fine-tuning complete for speaker: {speaker_id}")
        return self.model

    def _configure_freezing(self) -> None:
        """Configure which layers to freeze based on mode."""
        if self.config.mode == "speaker_adaptation":
            # Freeze most layers, keep speaker-related ones trainable
            for name, param in self.model.named_parameters():
                should_freeze = True
                
                # Keep speaker embedding trainable
                if "speaker" in name.lower() or "spk" in name.lower():
                    should_freeze = False
                
                # Keep last decoder layers trainable
                if "decoder" in name.lower() and not self.config.freeze_decoder:
                    should_freeze = False
                
                # Keep duration predictor trainable if configured
                if "duration" in name.lower() and not self.config.freeze_duration_predictor:
                    should_freeze = False
                
                param.requires_grad = not should_freeze
        
        elif self.config.mode == "full_finetune":
            # All layers trainable (but with low learning rate)
            for param in self.model.parameters():
                param.requires_grad = True
        
        else:
            raise ValueError(f"Unknown fine-tuning mode: {self.config.mode}")
        
        # Count trainable vs frozen
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Trainable: {trainable:,} / {total:,} parameters ({100*trainable/total:.1f}%)")

    def _train_epoch(
        self,
        train_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        epoch: int
    ) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Fine-tune Epoch {epoch + 1}")
        
        for batch in pbar:
            # Move to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                     for k, v in batch.items()}
            
            # Forward pass
            optimizer.zero_grad()
            outputs = self.model(batch)
            
            # Compute loss (simplified - actual would use VITSLoss)
            loss = self._compute_loss(outputs, batch)
            
            # Add speaker embedding regularization
            if self.config.speaker_embedding_reg > 0:
                loss += self._speaker_embedding_regularization()
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        return total_loss / num_batches

    def _validate(self, val_loader: DataLoader) -> float:
        """Validation loop."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                         for k, v in batch.items()}
                
                outputs = self.model(batch)
                loss = self._compute_loss(outputs, batch)
                
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches

    def _compute_loss(self, outputs: dict, batch: dict) -> torch.Tensor:
        """Compute fine-tuning loss."""
        # Simplified loss - actual implementation would use full VITSLoss
        if "mel" in outputs and "mel" in batch:
            mel_loss = torch.nn.functional.l1_loss(
                outputs["mel"][:, :, :batch["mel"].size(2)],
                batch["mel"]
            )
            return mel_loss
        
        # Fallback
        return outputs.get("loss", torch.tensor(0.0, device=self.device))

    def _speaker_embedding_regularization(self) -> torch.Tensor:
        """L2 regularization on speaker embedding."""
        reg_loss = torch.tensor(0.0, device=self.device)
        
        for name, param in self.model.named_parameters():
            if "speaker" in name.lower() and param.requires_grad:
                reg_loss += torch.norm(param, p=2)
        
        return self.config.speaker_embedding_reg * reg_loss

    def _save_checkpoint(self, speaker_id: str, tag: str) -> Path:
        """Save fine-tuned checkpoint."""
        path = self.config.output_dir / f"{speaker_id}_{tag}.pt"
        torch.save(self.model.state_dict(), path)
        logger.debug(f"Saved checkpoint: {path}")
        return path


class QuickSpeakerAdapter:
    """
    Quick speaker adaptation without full fine-tuning.
    
    Uses a lightweight adapter network that can be trained quickly
    on just a few minutes of audio.
    """

    def __init__(
        self,
        base_model: nn.Module,
        speaker_encoder: nn.Module | None = None,
        device: str | None = None
    ):
        """
        Initialize quick adapter.
        
        Args:
            base_model: Base TTS model
            speaker_encoder: Speaker encoder for embeddings
            device: Device to use
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.base_model = base_model.to(self.device)
        
        # Use provided speaker encoder or create default
        if speaker_encoder:
            self.speaker_encoder = speaker_encoder
        else:
            from ..models.speaker_encoder import SpeakerEncoder
            self.speaker_encoder = SpeakerEncoder(device=self.device)
        
        logger.info("QuickSpeakerAdapter initialized")

    def adapt(
        self,
        audio_files: list[str | Path],
        speaker_id: str = "adapted_speaker"
    ) -> dict:
        """
        Quick speaker adaptation using speaker embeddings.
        
        This doesn't require training - just extracts speaker characteristics.
        
        Args:
            audio_files: List of audio file paths
            speaker_id: Identifier for the speaker
            
        Returns:
            Speaker adaptation data (embedding, metadata)
        """
        logger.info(f"Adapting to speaker: {speaker_id}")
        
        # Extract embeddings from all audio files
        embeddings = []
        for audio_path in audio_files:
            try:
                emb = self.speaker_encoder.encode_from_file(audio_path)
                embeddings.append(emb)
            except Exception as e:
                logger.warning(f"Failed to process {audio_path}: {e}")
        
        if not embeddings:
            raise ValueError("Could not extract embeddings from any audio files")
        
        # Aggregate embeddings
        aggregated = self.speaker_encoder.aggregate_embeddings(embeddings, method="mean")
        
        adaptation_data = {
            "speaker_id": speaker_id,
            "embedding": aggregated,
            "num_samples": len(embeddings),
            "embedding_dim": len(aggregated),
        }
        
        logger.info(f"Speaker adapted using {len(embeddings)} samples")
        return adaptation_data

    def synthesize_adapted(
        self,
        text: str,
        adaptation_data: dict
    ):
        """
        Synthesize with adapted speaker.
        
        Args:
            text: Text to synthesize
            adaptation_data: Data from adapt() method
            
        Returns:
            Synthesized audio
        """
        embedding = adaptation_data["embedding"]
        return self.base_model.synthesize(text, speaker_embedding=embedding)
