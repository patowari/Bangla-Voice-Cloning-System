"""
Inference Script for Bangla Voice Cloning.

Usage:
    # Synthesize with registered voice
    python -m scripts.inference --text "আমি বাংলায় কথা বলি" --voice-id voice_123 --output output.wav
    
    # Quick clone from audio file
    python -m scripts.inference --text "আমি বাংলায় কথা বলি" --voice-sample sample.wav --output output.wav
    
    # Interactive mode
    python -m scripts.inference --interactive --voice-id voice_123
"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from loguru import logger

from src.inference import BanglaSynthesizer, VoiceCloner
from src.storage import VoiceStore
from src.utils import setup_logging


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Bangla Voice Cloning - Inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Input arguments
    parser.add_argument(
        "--text", "-t", type=str, default=None,
        help="Bangla text to synthesize"
    )
    parser.add_argument(
        "--text-file", type=Path, default=None,
        help="File containing text to synthesize (one sentence per line)"
    )
    
    # Voice arguments
    parser.add_argument(
        "--voice-id", "-v", type=str, default=None,
        help="ID of registered voice to use"
    )
    parser.add_argument(
        "--voice-sample", type=Path, nargs="+", default=None,
        help="Audio file(s) for one-shot voice cloning"
    )
    
    # Output arguments
    parser.add_argument(
        "--output", "-o", type=Path, default=Path("output.wav"),
        help="Output audio file path"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Output directory for batch processing"
    )
    
    # Synthesis arguments
    parser.add_argument(
        "--speed", type=float, default=1.0,
        help="Speech speed multiplier (0.5-2.0)"
    )
    parser.add_argument(
        "--no-watermark", action="store_true",
        help="Disable audio watermarking"
    )
    
    # Mode arguments
    parser.add_argument(
        "--interactive", "-i", action="store_true",
        help="Interactive mode (continuous synthesis)"
    )
    parser.add_argument(
        "--batch", action="store_true",
        help="Batch processing mode"
    )
    
    # Hardware arguments
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device to use (cuda/cpu)"
    )
    
    # Storage arguments
    parser.add_argument(
        "--voice-store", type=Path, default=Path("data/voices"),
        help="Path to voice storage directory"
    )
    
    # Logging
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        help="Logging level"
    )
    
    return parser.parse_args()


def interactive_mode(synthesizer, voice_id: str, voice_embedding: np.ndarray, args):
    """Run interactive synthesis mode."""
    logger.info("Interactive mode. Type 'quit' to exit.")
    logger.info("Enter Bangla text to synthesize:")
    
    output_count = 0
    
    while True:
        try:
            text = input("\n> ").strip()
            
            if text.lower() in ("quit", "exit", "q"):
                break
            
            if not text:
                continue
            
            # Synthesize
            logger.info("Synthesizing...")
            audio = synthesizer.synthesize(
                text=text,
                speaker_embedding=voice_embedding,
                speed=args.speed,
                add_watermark=not args.no_watermark
            )
            
            # Save output
            output_count += 1
            output_path = args.output.parent / f"{args.output.stem}_{output_count:03d}{args.output.suffix}"
            sf.write(str(output_path), audio, 24000)
            
            logger.info(f"Saved to: {output_path}")
            logger.info(f"Duration: {len(audio) / 24000:.2f}s")
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            logger.error(f"Error: {e}")
    
    logger.info("Interactive mode ended.")


def batch_mode(synthesizer, voice_embedding: np.ndarray, texts: list[str], args):
    """Process multiple texts in batch."""
    from src.inference import BatchProcessor, SynthesisRequest
    
    output_dir = args.output_dir or args.output.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create batch processor
    processor = BatchProcessor(synthesizer=synthesizer)
    
    # Create requests
    requests = [
        SynthesisRequest(
            request_id=f"batch_{i:04d}",
            text=text,
            speaker_embedding=voice_embedding
        )
        for i, text in enumerate(texts)
    ]
    
    logger.info(f"Processing {len(requests)} texts...")
    
    # Process with progress
    def progress_callback(completed, total):
        logger.info(f"Progress: {completed}/{total}")
    
    results = processor.process_batch(requests, progress_callback=progress_callback)
    
    # Save results
    successful = 0
    for i, result in enumerate(results):
        if result.success:
            output_path = output_dir / f"output_{i:04d}.wav"
            sf.write(str(output_path), result.audio, result.sample_rate)
            successful += 1
        else:
            logger.warning(f"Failed {i}: {result.error}")
    
    logger.info(f"Batch complete: {successful}/{len(results)} successful")
    logger.info(f"Output directory: {output_dir}")


def main():
    """Main inference function."""
    args = parse_args()
    
    # Setup logging
    setup_logging(log_level=args.log_level)
    
    logger.info("=" * 60)
    logger.info("Bangla Voice Cloning - Inference")
    logger.info("=" * 60)
    
    # Validate arguments
    if not args.text and not args.text_file and not args.interactive:
        logger.error("Please provide --text, --text-file, or use --interactive mode")
        return 1
    
    if not args.voice_id and not args.voice_sample:
        logger.error("Please provide --voice-id or --voice-sample")
        return 1
    
    # Initialize components
    logger.info(f"Initializing synthesizer on {args.device}...")
    synthesizer = BanglaSynthesizer(device=args.device)
    
    voice_embedding = None
    voice_id = args.voice_id
    
    # Get voice embedding
    if args.voice_sample:
        # One-shot cloning
        logger.info(f"Extracting voice from {len(args.voice_sample)} sample(s)...")
        cloner = VoiceCloner(device=args.device)
        
        # Extract embedding
        from src.models import SpeakerEncoder
        encoder = SpeakerEncoder(device=args.device)
        
        embeddings = []
        for sample_path in args.voice_sample:
            emb = encoder.encode_from_file(sample_path)
            embeddings.append(emb)
        
        voice_embedding = encoder.aggregate_embeddings(embeddings)
        logger.info("Voice embedding extracted")
        
    else:
        # Use registered voice
        voice_store = VoiceStore(args.voice_store)
        
        if not voice_store.exists(voice_id):
            logger.error(f"Voice not found: {voice_id}")
            logger.info("Available voices:")
            for vid in voice_store.list_voices():
                meta = voice_store.get_metadata(vid)
                logger.info(f"  - {vid}: {meta.name}")
            return 1
        
        voice_embedding = voice_store.get_embedding(voice_id)
        logger.info(f"Loaded voice: {voice_id}")
    
    # Interactive mode
    if args.interactive:
        interactive_mode(synthesizer, voice_id, voice_embedding, args)
        return 0
    
    # Get texts
    texts = []
    if args.text:
        texts = [args.text]
    elif args.text_file:
        with open(args.text_file, "r", encoding="utf-8") as f:
            texts = [line.strip() for line in f if line.strip()]
    
    if not texts:
        logger.error("No text to synthesize")
        return 1
    
    # Batch mode
    if args.batch or len(texts) > 1:
        batch_mode(synthesizer, voice_embedding, texts, args)
        return 0
    
    # Single synthesis
    text = texts[0]
    logger.info(f"Text: {text[:50]}..." if len(text) > 50 else f"Text: {text}")
    logger.info("Synthesizing...")
    
    audio = synthesizer.synthesize(
        text=text,
        speaker_embedding=voice_embedding,
        speed=args.speed,
        add_watermark=not args.no_watermark
    )
    
    # Save output
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.output), audio, 24000)
    
    logger.info(f"Output saved to: {args.output}")
    logger.info(f"Duration: {len(audio) / 24000:.2f} seconds")
    
    return 0


if __name__ == "__main__":
    exit(main())
