"""
End-to-End Data Pipeline for Bangla TTS Training.

Orchestrates:
- Audio preprocessing
- Text normalization
- Phoneme conversion
- Dataset preparation
- Data augmentation
"""

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from loguru import logger
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from .audio_processor import AudioProcessor, AudioConfig
from .text_normalizer import BanglaTextNormalizer
from .bangla_g2p import BanglaG2P, BanglaPhonemeProcessor


@dataclass
class DataPipelineConfig:
    """Configuration for the data pipeline."""
    # Audio settings
    sample_rate: int = 22050
    speaker_encoder_sr: int = 16000
    
    # Text processing
    max_text_length: int = 500
    min_text_length: int = 5
    
    # Audio constraints
    min_audio_duration: float = 1.0
    max_audio_duration: float = 15.0
    
    # Dataset split
    val_ratio: float = 0.05
    test_ratio: float = 0.02
    random_seed: int = 42
    
    # Processing
    num_workers: int = 4
    
    # Augmentation
    augmentation_enabled: bool = False
    speed_perturb_range: tuple = (0.9, 1.1)
    pitch_shift_range: tuple = (-2, 2)


@dataclass
class TTSDataItem:
    """Single item in the TTS dataset."""
    audio_path: Path
    text: str
    speaker_id: str = "default"
    duration: float = 0.0
    
    # Processed data (filled by pipeline)
    phonemes: list[str] = field(default_factory=list)
    phoneme_ids: list[int] = field(default_factory=list)
    mel_path: Path | None = None


class DataPipeline:
    """
    Complete data pipeline for Bangla TTS training.
    
    Handles dataset preparation, preprocessing, and data loading.
    
    Example:
        >>> pipeline = DataPipeline()
        >>> pipeline.prepare_dataset("data/raw", "data/processed")
        >>> train_loader = pipeline.get_dataloader("train", batch_size=16)
    """

    def __init__(self, config: DataPipelineConfig | None = None):
        """Initialize the data pipeline."""
        self.config = config or DataPipelineConfig()
        
        # Initialize processors
        self.audio_processor = AudioProcessor(AudioConfig(
            target_sr=self.config.sample_rate,
            speaker_encoder_sr=self.config.speaker_encoder_sr,
        ))
        self.text_normalizer = BanglaTextNormalizer()
        self.g2p = BanglaG2P()
        self.phoneme_processor = BanglaPhonemeProcessor()
        
        logger.info("DataPipeline initialized")

    def prepare_dataset(
        self,
        raw_dir: str | Path,
        output_dir: str | Path,
        metadata_file: str = "metadata.csv"
    ) -> dict:
        """
        Prepare dataset from raw audio and transcripts.
        
        Expected input format:
        raw_dir/
            wavs/
                audio1.wav
                audio2.wav
            metadata.csv (format: filename|text|speaker_id)
        
        Args:
            raw_dir: Directory containing raw audio and metadata
            output_dir: Output directory for processed data
            metadata_file: Name of metadata file
            
        Returns:
            Statistics about processed dataset
        """
        raw_dir = Path(raw_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create output subdirectories
        (output_dir / "wavs").mkdir(exist_ok=True)
        (output_dir / "mels").mkdir(exist_ok=True)
        
        # Load metadata
        metadata_path = raw_dir / metadata_file
        items = self._load_metadata(metadata_path, raw_dir)
        
        logger.info(f"Processing {len(items)} audio files...")
        
        # Process items
        processed_items = []
        stats = {
            "total": len(items),
            "processed": 0,
            "skipped": 0,
            "total_duration": 0.0,
            "speakers": set(),
        }
        
        for item in tqdm(items, desc="Processing dataset"):
            try:
                processed = self._process_item(item, output_dir)
                if processed:
                    processed_items.append(processed)
                    stats["processed"] += 1
                    stats["total_duration"] += processed.duration
                    stats["speakers"].add(processed.speaker_id)
                else:
                    stats["skipped"] += 1
            except Exception as e:
                logger.warning(f"Failed to process {item.audio_path}: {e}")
                stats["skipped"] += 1
        
        stats["speakers"] = len(stats["speakers"])
        
        # Split dataset
        train_items, val_items, test_items = self._split_dataset(processed_items)
        
        # Save processed metadata
        self._save_metadata(train_items, output_dir / "train.json")
        self._save_metadata(val_items, output_dir / "val.json")
        self._save_metadata(test_items, output_dir / "test.json")
        
        # Save phoneme vocabulary
        vocab = self.g2p.get_phoneme_vocabulary()
        with open(output_dir / "phoneme_vocab.json", "w", encoding="utf-8") as f:
            json.dump(vocab, f, ensure_ascii=False, indent=2)
        
        stats["train_size"] = len(train_items)
        stats["val_size"] = len(val_items)
        stats["test_size"] = len(test_items)
        
        logger.info(f"Dataset prepared: {stats}")
        return stats

    def _load_metadata(
        self,
        metadata_path: Path,
        audio_dir: Path
    ) -> list[TTSDataItem]:
        """Load metadata from CSV file."""
        items = []
        
        with open(metadata_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                
                parts = line.split("|")
                if len(parts) < 2:
                    continue
                
                filename = parts[0].strip()
                text = parts[1].strip()
                speaker_id = parts[2].strip() if len(parts) > 2 else "default"
                
                # Find audio file
                audio_path = audio_dir / "wavs" / filename
                if not audio_path.suffix:
                    audio_path = audio_path.with_suffix(".wav")
                
                if audio_path.exists():
                    items.append(TTSDataItem(
                        audio_path=audio_path,
                        text=text,
                        speaker_id=speaker_id
                    ))
                else:
                    logger.warning(f"Audio file not found: {audio_path}")
        
        return items

    def _process_item(
        self,
        item: TTSDataItem,
        output_dir: Path
    ) -> TTSDataItem | None:
        """Process a single dataset item."""
        # Load and process audio
        try:
            audio, sr = self.audio_processor.process(item.audio_path)
        except Exception as e:
            logger.warning(f"Audio processing failed for {item.audio_path}: {e}")
            return None
        
        # Check duration
        duration = len(audio) / sr
        if duration < self.config.min_audio_duration:
            logger.debug(f"Audio too short ({duration:.1f}s): {item.audio_path}")
            return None
        if duration > self.config.max_audio_duration:
            logger.debug(f"Audio too long ({duration:.1f}s): {item.audio_path}")
            return None
        
        # Normalize and convert text
        normalized_text = self.text_normalizer.normalize_for_tts(item.text)
        
        # Check text length
        if len(normalized_text) < self.config.min_text_length:
            logger.debug(f"Text too short: {item.text}")
            return None
        if len(normalized_text) > self.config.max_text_length:
            logger.debug(f"Text too long: {item.text[:50]}...")
            return None
        
        # Convert to phonemes
        phonemes, phoneme_ids = self.phoneme_processor.process(normalized_text)
        
        # Save processed audio
        output_audio_path = output_dir / "wavs" / item.audio_path.name
        self.audio_processor.save_audio(audio, output_audio_path, sr)
        
        # Compute and save mel spectrogram
        mel = self.audio_processor.compute_mel_spectrogram(audio, sr)
        mel_path = output_dir / "mels" / (item.audio_path.stem + ".npy")
        np.save(mel_path, mel)
        
        return TTSDataItem(
            audio_path=output_audio_path,
            text=normalized_text,
            speaker_id=item.speaker_id,
            duration=duration,
            phonemes=phonemes,
            phoneme_ids=phoneme_ids,
            mel_path=mel_path
        )

    def _split_dataset(
        self,
        items: list[TTSDataItem]
    ) -> tuple[list, list, list]:
        """Split dataset into train/val/test sets."""
        random.seed(self.config.random_seed)
        random.shuffle(items)
        
        n = len(items)
        n_test = int(n * self.config.test_ratio)
        n_val = int(n * self.config.val_ratio)
        
        test_items = items[:n_test]
        val_items = items[n_test:n_test + n_val]
        train_items = items[n_test + n_val:]
        
        return train_items, val_items, test_items

    def _save_metadata(self, items: list[TTSDataItem], path: Path) -> None:
        """Save processed metadata to JSON."""
        data = []
        for item in items:
            data.append({
                "audio_path": str(item.audio_path),
                "text": item.text,
                "speaker_id": item.speaker_id,
                "duration": item.duration,
                "phonemes": item.phonemes,
                "phoneme_ids": item.phoneme_ids,
                "mel_path": str(item.mel_path) if item.mel_path else None
            })
        
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def get_dataloader(
        self,
        split: str,
        data_dir: str | Path,
        batch_size: int = 16,
        shuffle: bool = True,
        num_workers: int | None = None
    ) -> DataLoader:
        """
        Get DataLoader for a dataset split.
        
        Args:
            split: "train", "val", or "test"
            data_dir: Directory containing processed data
            batch_size: Batch size
            shuffle: Whether to shuffle data
            num_workers: Number of data loading workers
            
        Returns:
            PyTorch DataLoader
        """
        data_dir = Path(data_dir)
        metadata_path = data_dir / f"{split}.json"
        
        dataset = TTSDataset(
            metadata_path=metadata_path,
            sample_rate=self.config.sample_rate,
        )
        
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers or self.config.num_workers,
            collate_fn=self._collate_fn,
            pin_memory=True,
            drop_last=True
        )

    def _collate_fn(self, batch: list[dict]) -> dict:
        """Collate function for DataLoader."""
        # Get max lengths
        max_mel_len = max(item["mel"].shape[1] for item in batch)
        max_phoneme_len = max(len(item["phoneme_ids"]) for item in batch)
        
        # Pad and stack
        mels = []
        phoneme_ids = []
        mel_lengths = []
        phoneme_lengths = []
        speaker_ids = []
        
        for item in batch:
            # Pad mel
            mel = item["mel"]
            mel_len = mel.shape[1]
            if mel_len < max_mel_len:
                mel = np.pad(mel, ((0, 0), (0, max_mel_len - mel_len)), mode="constant")
            mels.append(mel)
            mel_lengths.append(mel_len)
            
            # Pad phonemes
            pids = item["phoneme_ids"]
            pid_len = len(pids)
            if pid_len < max_phoneme_len:
                pids = pids + [0] * (max_phoneme_len - pid_len)  # 0 = PAD
            phoneme_ids.append(pids)
            phoneme_lengths.append(pid_len)
            
            speaker_ids.append(item["speaker_id"])
        
        return {
            "mel": torch.FloatTensor(np.array(mels)),
            "phoneme_ids": torch.LongTensor(phoneme_ids),
            "mel_lengths": torch.LongTensor(mel_lengths),
            "phoneme_lengths": torch.LongTensor(phoneme_lengths),
            "speaker_ids": speaker_ids,
        }


class TTSDataset(Dataset):
    """PyTorch Dataset for TTS training."""

    def __init__(
        self,
        metadata_path: str | Path,
        sample_rate: int = 22050,
    ):
        """Initialize dataset."""
        self.sample_rate = sample_rate
        
        # Load metadata
        with open(metadata_path, "r", encoding="utf-8") as f:
            self.items = json.load(f)
        
        logger.info(f"Loaded dataset with {len(self.items)} items")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        
        # Load mel spectrogram
        mel = np.load(item["mel_path"])
        
        return {
            "mel": mel,
            "phoneme_ids": item["phoneme_ids"],
            "text": item["text"],
            "speaker_id": item["speaker_id"],
            "duration": item["duration"],
        }


class VoiceSampleProcessor:
    """
    Process user-uploaded voice samples for cloning.
    
    This is used during inference to prepare reference audio.
    """

    def __init__(self, config: DataPipelineConfig | None = None):
        """Initialize processor."""
        self.config = config or DataPipelineConfig()
        self.audio_processor = AudioProcessor(AudioConfig(
            target_sr=self.config.sample_rate,
            speaker_encoder_sr=self.config.speaker_encoder_sr,
        ))

    def process_voice_samples(
        self,
        audio_files: list[str | Path | bytes],
        min_duration: float = 5.0,
        max_duration: float = 60.0
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """
        Process multiple voice samples for speaker embedding.
        
        Args:
            audio_files: List of audio file paths or bytes
            min_duration: Minimum total duration required
            max_duration: Maximum duration to use
            
        Returns:
            Tuple of (concatenated audio, list of individual chunks)
        """
        all_chunks = []
        total_duration = 0.0
        
        for source in audio_files:
            try:
                audio, sr = self.audio_processor.process(
                    source,
                    target_sr=self.config.speaker_encoder_sr
                )
                
                duration = len(audio) / sr
                
                # Chunk if too long
                if duration > 30:
                    chunks = self.audio_processor.chunk_audio(audio, sr, max_duration=30)
                    all_chunks.extend(chunks)
                    total_duration += duration
                else:
                    all_chunks.append(audio)
                    total_duration += duration
                
                if total_duration >= max_duration:
                    break
                    
            except Exception as e:
                logger.warning(f"Failed to process voice sample: {e}")
                continue
        
        if total_duration < min_duration:
            raise ValueError(
                f"Insufficient voice samples: {total_duration:.1f}s "
                f"(minimum: {min_duration}s)"
            )
        
        # Concatenate for speaker encoder
        concatenated = np.concatenate(all_chunks)
        
        # Trim to max duration
        max_samples = int(max_duration * self.config.speaker_encoder_sr)
        if len(concatenated) > max_samples:
            concatenated = concatenated[:max_samples]
        
        logger.info(f"Processed {len(all_chunks)} voice chunks, "
                   f"total duration: {len(concatenated)/self.config.speaker_encoder_sr:.1f}s")
        
        return concatenated, all_chunks
