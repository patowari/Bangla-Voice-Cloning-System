"""
Data Preprocessing Script for Bangla Voice Cloning.

Usage:
    python -m scripts.preprocess --input-dir raw_data --output-dir data/training
"""

import argparse
from pathlib import Path

from loguru import logger

from src.preprocessing import AudioProcessor, VoiceSampleProcessor, BanglaTextNormalizer
from src.utils import setup_logging


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Preprocess audio data for training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--input-dir", type=Path, required=True,
        help="Directory containing raw audio files"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/training"),
        help="Output directory for processed data"
    )
    parser.add_argument(
        "--transcript-file", type=Path, default=None,
        help="Path to transcription file (CSV or TSV)"
    )
    parser.add_argument(
        "--sample-rate", type=int, default=24000,
        help="Target sample rate"
    )
    parser.add_argument(
        "--max-duration", type=float, default=15.0,
        help="Maximum audio duration in seconds"
    )
    parser.add_argument(
        "--min-duration", type=float, default=1.0,
        help="Minimum audio duration in seconds"
    )
    parser.add_argument(
        "--denoise", action="store_true", default=True,
        help="Apply noise reduction"
    )
    parser.add_argument(
        "--normalize", action="store_true", default=True,
        help="Normalize audio loudness"
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="Number of worker processes"
    )
    parser.add_argument(
        "--train-split", type=float, default=0.9,
        help="Training data split ratio"
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        help="Logging level"
    )
    
    return parser.parse_args()


def process_file(
    audio_path: Path,
    output_dir: Path,
    processor: AudioProcessor,
    args
) -> dict | None:
    """Process a single audio file."""
    try:
        # Load and process audio
        audio, sr = processor.load_audio(audio_path)
        
        # Get duration
        duration = len(audio) / sr
        
        # Skip if too short or too long
        if duration < args.min_duration:
            logger.debug(f"Skipping {audio_path.name}: too short ({duration:.1f}s)")
            return None
        
        if duration > args.max_duration:
            # Chunk long audio
            chunks = processor.chunk_audio(audio, max_duration=args.max_duration)
            results = []
            for i, chunk in enumerate(chunks):
                output_path = output_dir / f"{audio_path.stem}_chunk{i:03d}.wav"
                processor.save_audio(chunk, output_path, sr)
                results.append({
                    "path": output_path,
                    "duration": len(chunk) / sr
                })
            return {"chunks": results}
        
        # Apply processing
        if args.denoise:
            audio = processor.denoise(audio, sr)
        
        audio = processor.trim_silence(audio, sr)
        
        if args.normalize:
            audio = processor.normalize_loudness(audio, sr)
        
        # Save processed audio
        output_path = output_dir / f"{audio_path.stem}.wav"
        processor.save_audio(audio, output_path, sr)
        
        return {
            "path": output_path,
            "duration": len(audio) / sr
        }
        
    except Exception as e:
        logger.warning(f"Failed to process {audio_path}: {e}")
        return None


def main():
    """Main preprocessing function."""
    args = parse_args()
    
    # Setup logging
    setup_logging(log_level=args.log_level)
    
    logger.info("=" * 60)
    logger.info("Bangla Voice Cloning - Data Preprocessing")
    logger.info("=" * 60)
    
    # Validate input directory
    if not args.input_dir.exists():
        logger.error(f"Input directory not found: {args.input_dir}")
        return 1
    
    # Create output directories
    train_dir = args.output_dir / "train"
    val_dir = args.output_dir / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize processor
    processor = AudioProcessor(
        sample_rate=args.sample_rate,
        normalize=args.normalize,
        denoise=args.denoise
    )
    
    # Find audio files
    audio_extensions = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
    audio_files = [
        f for f in args.input_dir.rglob("*")
        if f.suffix.lower() in audio_extensions
    ]
    
    logger.info(f"Found {len(audio_files)} audio files")
    
    if not audio_files:
        logger.error("No audio files found")
        return 1
    
    # Load transcriptions if provided
    transcriptions = {}
    if args.transcript_file and args.transcript_file.exists():
        import csv
        with open(args.transcript_file, "r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t" if args.transcript_file.suffix == ".tsv" else ",")
            for row in reader:
                if len(row) >= 2:
                    transcriptions[row[0]] = row[1]
        logger.info(f"Loaded {len(transcriptions)} transcriptions")
    
    # Process files
    processed = []
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from tqdm import tqdm
    
    # Split into train/val
    import random
    random.shuffle(audio_files)
    split_idx = int(len(audio_files) * args.train_split)
    train_files = audio_files[:split_idx]
    val_files = audio_files[split_idx:]
    
    logger.info(f"Train files: {len(train_files)}, Val files: {len(val_files)}")
    
    # Process training files
    logger.info("Processing training data...")
    for audio_path in tqdm(train_files, desc="Train"):
        result = process_file(audio_path, train_dir, processor, args)
        if result:
            processed.append(result)
    
    # Process validation files
    logger.info("Processing validation data...")
    for audio_path in tqdm(val_files, desc="Val"):
        result = process_file(audio_path, val_dir, processor, args)
        if result:
            processed.append(result)
    
    # Create metadata files
    normalizer = BanglaTextNormalizer()
    
    train_manifest = []
    val_manifest = []
    
    for audio_path in train_dir.glob("*.wav"):
        transcript = transcriptions.get(audio_path.stem, "")
        if transcript:
            transcript = normalizer.normalize(transcript)
        train_manifest.append({
            "audio_path": str(audio_path),
            "text": transcript
        })
    
    for audio_path in val_dir.glob("*.wav"):
        transcript = transcriptions.get(audio_path.stem, "")
        if transcript:
            transcript = normalizer.normalize(transcript)
        val_manifest.append({
            "audio_path": str(audio_path),
            "text": transcript
        })
    
    # Save manifests
    import json
    
    with open(args.output_dir / "train_manifest.json", "w", encoding="utf-8") as f:
        json.dump(train_manifest, f, ensure_ascii=False, indent=2)
    
    with open(args.output_dir / "val_manifest.json", "w", encoding="utf-8") as f:
        json.dump(val_manifest, f, ensure_ascii=False, indent=2)
    
    logger.info("=" * 60)
    logger.info("Preprocessing complete!")
    logger.info(f"Training samples: {len(train_manifest)}")
    logger.info(f"Validation samples: {len(val_manifest)}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info("=" * 60)
    
    return 0


if __name__ == "__main__":
    exit(main())
