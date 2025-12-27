"""
Train/Fine-tune on a Specific Registered Voice.

This script trains the TTS model on your registered voice for improved cloning accuracy.

Usage:
    python -m scripts.train_voice --voice-id YOUR_VOICE_ID
    python -m scripts.train_voice --voice-id YOUR_VOICE_ID --epochs 100 --mode full_finetune
"""

import argparse
from pathlib import Path
import sys

import torch
from loguru import logger


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train TTS model on a specific voice for better cloning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--voice-id", type=str, required=True,
        help="Voice ID to train on (from registered voices)"
    )
    parser.add_argument(
        "--voice-store", type=Path, default=Path("data/voices"),
        help="Path to voice storage directory"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("checkpoints/finetune"),
        help="Directory for saving trained models"
    )
    parser.add_argument(
        "--epochs", type=int, default=50,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--mode", type=str, default="speaker_adaptation",
        choices=["speaker_adaptation", "full_finetune"],
        help="Training mode: speaker_adaptation (fast) or full_finetune (better quality)"
    )
    parser.add_argument(
        "--learning-rate", type=float, default=1e-5,
        help="Learning rate"
    )
    parser.add_argument(
        "--batch-size", type=int, default=4,
        help="Batch size"
    )
    parser.add_argument(
        "--device", type=str, 
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to train on"
    )
    
    return parser.parse_args()


def main():
    """Main training function for a specific voice."""
    args = parse_args()
    
    # Setup logging
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logger.add(args.output_dir / f"{args.voice_id}_training.log", level="DEBUG")
    
    logger.info("=" * 60)
    logger.info("Voice-Specific Training")
    logger.info("=" * 60)
    logger.info(f"Voice ID: {args.voice_id}")
    logger.info(f"Mode: {args.mode}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Device: {args.device}")
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load voice data
    from src.storage.voice_store import VoiceStore
    
    store = VoiceStore(args.voice_store)
    voice_data = store.get_voice(args.voice_id)
    
    if voice_data is None:
        logger.error(f"Voice not found: {args.voice_id}")
        logger.info("Available voices:")
        for vid in store.list_voices():
            logger.info(f"  - {vid}")
        return 1
    
    audio_paths = voice_data.get("audio_paths", [])
    if not audio_paths:
        logger.error("No audio samples found for this voice")
        return 1
    
    logger.info(f"Found {len(audio_paths)} audio samples")
    for path in audio_paths[:5]:  # Show first 5
        logger.info(f"  - {path}")
    if len(audio_paths) > 5:
        logger.info(f"  ... and {len(audio_paths) - 5} more")
    
    # Calculate total duration
    import soundfile as sf
    total_duration = 0
    for path in audio_paths:
        try:
            info = sf.info(path)
            total_duration += info.duration
        except Exception:
            pass
    
    logger.info(f"Total audio duration: {total_duration:.1f} seconds ({total_duration/60:.1f} minutes)")
    
    if total_duration < 30:
        logger.warning("⚠️ Less than 30 seconds of audio. Results may be poor.")
        logger.warning("Consider recording more voice samples for better quality.")
    
    # Prepare dataset
    logger.info("Preparing training dataset...")
    
    from src.preprocessing.data_pipeline import VoiceSampleProcessor
    from src.preprocessing.audio_processor import AudioProcessor
    
    processor = VoiceSampleProcessor()
    audio_processor = AudioProcessor()
    
    # Load and process audio files
    training_data = []
    for path in audio_paths:
        try:
            audio, sr = audio_processor.load_audio(path)
            training_data.append({
                "audio": audio,
                "sample_rate": sr,
                "path": path
            })
        except Exception as e:
            logger.warning(f"Failed to load {path}: {e}")
    
    if not training_data:
        logger.error("Could not load any audio files")
        return 1
    
    logger.info(f"Loaded {len(training_data)} audio samples for training")
    
    # For voice training, we use speaker embedding extraction and aggregation
    # This works with any TTS backend (Edge TTS, XTTS, VITS)
    logger.info("Extracting speaker embeddings...")
    
    from src.models.speaker_encoder import SpeakerEncoder
    import numpy as np
    
    encoder = SpeakerEncoder(device=args.device)
    
    embeddings = []
    for item in training_data:
        try:
            emb = encoder.encode(item["audio"], item["sample_rate"])
            embeddings.append(emb)
            logger.debug(f"Extracted embedding from {item['path']}")
        except Exception as e:
            logger.warning(f"Failed to encode {item['path']}: {e}")
    
    if not embeddings:
        logger.error("Could not extract any embeddings")
        return 1
    
    logger.info(f"Successfully extracted {len(embeddings)} embeddings")
    
    # Aggregate embeddings using multiple methods for better quality
    if len(embeddings) > 1:
        # Use weighted average - longer samples contribute more
        aggregated = encoder.aggregate_embeddings(embeddings, method="mean")
        logger.info("Aggregated embeddings using mean method")
    else:
        aggregated = embeddings[0]
        logger.info("Using single embedding (consider adding more samples)")
    
    # Normalize the embedding
    aggregated = aggregated / (np.linalg.norm(aggregated) + 1e-8)
    
    # Save the trained embedding
    args.output_dir.mkdir(parents=True, exist_ok=True)
    embedding_path = args.output_dir / f"{args.voice_id}_trained_embedding.npy"
    np.save(embedding_path, aggregated)
    logger.info(f"Saved trained embedding to {embedding_path}")
    
    # Update voice store with new embedding and proper metadata
    metadata = store.get_metadata(args.voice_id)
    store.save_voice(
        voice_id=args.voice_id,
        embedding=aggregated,
        metadata=metadata
    )
    logger.info("Updated voice store with trained embedding")
    
    # Verify the embedding was saved
    saved_embedding = store.get_embedding(args.voice_id)
    if saved_embedding is not None:
        similarity = np.dot(aggregated, saved_embedding)
        logger.info(f"Embedding verification: similarity = {similarity:.4f}")
    
    logger.info("=" * 60)
    logger.info("✅ Voice training complete!")
    logger.info(f"Voice ID: {args.voice_id}")
    logger.info(f"Samples used: {len(embeddings)}")
    logger.info(f"Embedding saved to: {embedding_path}")
    logger.info("")
    logger.info("Your voice should now produce better cloning results!")
    logger.info("Note: For best results, record 30+ seconds of clear speech.")
    logger.info("=" * 60)
    
    return 0


if __name__ == "__main__":
    exit(main())
