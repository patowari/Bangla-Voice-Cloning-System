"""
Training Script for Bangla Voice Cloning.

Usage:
    python -m scripts.train --config config/training_config.yaml
    python -m scripts.train --data-dir data/training --output-dir models/vits
"""

import argparse
from pathlib import Path

import torch
from loguru import logger

from src.training import VITSTrainer, DistributedVITSTrainer
from src.preprocessing import VoiceSampleProcessor
from src.utils import setup_logging


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train Bangla Voice Cloning models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data arguments
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data/training"),
        help="Directory containing training data"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("models/vits"),
        help="Directory for checkpoints and outputs"
    )
    parser.add_argument(
        "--config", type=Path, default=None,
        help="Path to training config YAML"
    )
    
    # Training arguments
    parser.add_argument(
        "--epochs", type=int, default=100,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size", type=int, default=16,
        help="Batch size per GPU"
    )
    parser.add_argument(
        "--learning-rate", type=float, default=2e-4,
        help="Initial learning rate"
    )
    parser.add_argument(
        "--warmup-steps", type=int, default=1000,
        help="Number of warmup steps"
    )
    
    # Model arguments
    parser.add_argument(
        "--hidden-dim", type=int, default=192,
        help="Hidden dimension size"
    )
    parser.add_argument(
        "--speaker-embed-dim", type=int, default=192,
        help="Speaker embedding dimension"
    )
    parser.add_argument(
        "--resume", type=Path, default=None,
        help="Resume from checkpoint"
    )
    
    # Hardware arguments
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to train on"
    )
    parser.add_argument(
        "--distributed", action="store_true",
        help="Enable distributed training"
    )
    parser.add_argument(
        "--amp", action="store_true", default=True,
        help="Enable automatic mixed precision"
    )
    parser.add_argument(
        "--compile", action="store_true",
        help="Enable torch.compile (PyTorch 2.0+)"
    )
    
    # Logging arguments
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )
    parser.add_argument(
        "--wandb", action="store_true",
        help="Enable Weights & Biases logging"
    )
    parser.add_argument(
        "--wandb-project", type=str, default="bangla-voice-clone",
        help="W&B project name"
    )
    
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()
    
    # Setup logging
    setup_logging(
        log_level=args.log_level,
        log_file=args.output_dir / "training.log"
    )
    
    logger.info("=" * 60)
    logger.info("Bangla Voice Cloning - Training")
    logger.info("=" * 60)
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Log configuration
    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Device: {args.device}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Learning rate: {args.learning_rate}")
    
    # Check data directory
    if not args.data_dir.exists():
        logger.error(f"Data directory not found: {args.data_dir}")
        logger.info("Please run data preprocessing first:")
        logger.info("  python -m scripts.preprocess --input-dir raw_data --output-dir data/training")
        return 1
    
    # Load config if provided
    config = {}
    if args.config and args.config.exists():
        import yaml
        with open(args.config) as f:
            config = yaml.safe_load(f)
        logger.info(f"Loaded config from {args.config}")
    
    # Merge command line args with config
    training_config = {
        "data_dir": str(args.data_dir),
        "output_dir": str(args.output_dir),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "warmup_steps": args.warmup_steps,
        "hidden_dim": args.hidden_dim,
        "speaker_embed_dim": args.speaker_embed_dim,
        "use_amp": args.amp,
        "compile": args.compile,
        **config
    }
    
    # Initialize trainer
    if args.distributed:
        logger.info("Initializing distributed training...")
        trainer = DistributedVITSTrainer(**training_config)
    else:
        trainer = VITSTrainer(device=args.device)
    
    # Resume from checkpoint if provided
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # Initialize W&B if enabled
    if args.wandb:
        try:
            import wandb
            wandb.init(
                project=args.wandb_project,
                config=training_config
            )
            logger.info(f"W&B initialized: {args.wandb_project}")
        except ImportError:
            logger.warning("wandb not installed, skipping")
    
    # Prepare data
    logger.info("Preparing training data...")
    processor = VoiceSampleProcessor()
    train_dataset = processor.load_dataset(args.data_dir / "train")
    val_dataset = processor.load_dataset(args.data_dir / "val")
    
    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Validation samples: {len(val_dataset)}")
    
    # Train
    logger.info("Starting training...")
    try:
        trainer.train(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            epochs=args.epochs
        )
        logger.info("Training completed successfully!")
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        trainer.save_checkpoint(args.output_dir / "interrupted.pt")
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise
    
    # Save final model
    final_path = args.output_dir / "final_model.pt"
    trainer.save_checkpoint(final_path)
    logger.info(f"Final model saved to {final_path}")
    
    return 0


if __name__ == "__main__":
    exit(main())
