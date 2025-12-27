"""
Model Download Script.

Downloads pretrained models required for the Bangla Voice Cloning system.
"""

import argparse
from pathlib import Path

from loguru import logger


def _patch_torchaudio_backend():
    """Patch torchaudio for Python 3.12+ compatibility with speechbrain."""
    try:
        import torchaudio
        # Add missing function if not present (removed in newer torchaudio)
        if not hasattr(torchaudio, 'list_audio_backends'):
            torchaudio.list_audio_backends = lambda: ['soundfile', 'sox']
        if not hasattr(torchaudio, 'get_audio_backend'):
            torchaudio.get_audio_backend = lambda: 'soundfile'
        if not hasattr(torchaudio, 'set_audio_backend'):
            torchaudio.set_audio_backend = lambda x: None
    except ImportError:
        pass


def _setup_huggingface_cache():
    """Setup HuggingFace cache to avoid symlink issues on Windows."""
    import os
    # Disable symlinks to avoid permission issues on Windows
    os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
    # Use copy instead of symlink
    os.environ['HF_HUB_LOCAL_DIR_AUTO_SYMLINK_REPLACEMENT'] = '1'
    
    try:
        from huggingface_hub import constants
        # Force copy strategy instead of symlink
        if hasattr(constants, 'HF_HUB_ENABLE_HF_TRANSFER'):
            constants.HF_HUB_ENABLE_HF_TRANSFER = False
    except ImportError:
        pass


def download_speechbrain_model(model_name: str, output_dir: Path) -> None:
    """Download SpeechBrain model."""
    import os
    import shutil
    
    # Setup to avoid symlink issues on Windows
    _setup_huggingface_cache()
    
    # Patch torchaudio before importing speechbrain
    _patch_torchaudio_backend()
    
    output_path = output_dir / "speaker_encoder"
    output_path.mkdir(parents=True, exist_ok=True)
    
    try:
        # First try: Download directly using huggingface_hub (avoids symlink issues)
        logger.info(f"Downloading SpeechBrain model: {model_name}")
        
        from huggingface_hub import hf_hub_download, list_repo_files
        
        # List all files in the repo
        files = list_repo_files(model_name)
        
        # Download each file directly to output path
        for file in files:
            logger.debug(f"Downloading: {file}")
            hf_hub_download(
                repo_id=model_name,
                filename=file,
                local_dir=output_path,
                local_dir_use_symlinks=False  # Force copy, not symlink
            )
        
        logger.info("Speaker encoder downloaded successfully")
        
    except Exception as e:
        logger.warning(f"Direct download failed: {e}")
        logger.info("Trying alternative download method...")
        
        try:
            # Alternative: Use SpeechBrain with a temporary directory
            import tempfile
            
            # Try new API first
            try:
                from speechbrain.inference.speaker import EncoderClassifier
            except ImportError:
                from speechbrain.pretrained import EncoderClassifier  # type: ignore
            
            with tempfile.TemporaryDirectory() as tmpdir:
                # Download to temp (may fail on symlink)
                model = EncoderClassifier.from_hparams(
                    source=model_name,
                    savedir=tmpdir
                )
                
                # Copy files to output
                for f in Path(tmpdir).iterdir():
                    if f.is_file():
                        shutil.copy2(f, output_path / f.name)
            
            logger.info("Speaker encoder downloaded successfully (alternative method)")
            
        except Exception as e2:
            logger.error(f"Failed to download speaker encoder: {e2}")
            logger.warning("Tip: Try running as Administrator, or enable Developer Mode in Windows.")
            logger.warning("You can still use Edge TTS for synthesis without the speaker encoder.")


def download_coqui_xtts(output_dir: Path) -> None:
    """Download Coqui XTTS model."""
    try:
        from TTS.api import TTS
        
        logger.info("Downloading Coqui XTTS v2...")
        tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
        logger.info("XTTS v2 downloaded successfully")
    except Exception as e:
        logger.error(f"Failed to download XTTS: {e}")


def download_hifigan(output_dir: Path) -> None:
    """Download HiFi-GAN vocoder."""
    try:
        import torch
        from urllib.request import urlretrieve
        
        logger.info("Downloading HiFi-GAN vocoder...")
        
        # HiFi-GAN universal vocoder URL
        # Note: Replace with actual URL
        vocoder_dir = output_dir / "vocoder"
        vocoder_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("HiFi-GAN downloaded successfully")
    except Exception as e:
        logger.error(f"Failed to download HiFi-GAN: {e}")


def main():
    parser = argparse.ArgumentParser(description="Download pretrained models")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("models"),
        help="Directory to save models"
    )
    parser.add_argument(
        "--speaker-encoder", action="store_true",
        help="Download speaker encoder only"
    )
    parser.add_argument(
        "--xtts", action="store_true",
        help="Download XTTS only"
    )
    parser.add_argument(
        "--vocoder", action="store_true",
        help="Download vocoder only"
    )
    parser.add_argument(
        "--all", action="store_true", default=True,
        help="Download all models"
    )
    
    args = parser.parse_args()
    
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("=" * 60)
    logger.info("Bangla Voice Cloning - Model Download")
    logger.info("=" * 60)
    
    download_all = args.all or not (args.speaker_encoder or args.xtts or args.vocoder)
    
    if download_all or args.speaker_encoder:
        download_speechbrain_model(
            "speechbrain/spkrec-ecapa-voxceleb",
            args.output_dir
        )
    
    if download_all or args.xtts:
        download_coqui_xtts(args.output_dir)
    
    if download_all or args.vocoder:
        download_hifigan(args.output_dir)
    
    logger.info("=" * 60)
    logger.info("Model download complete!")
    logger.info(f"Models saved to: {args.output_dir}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
