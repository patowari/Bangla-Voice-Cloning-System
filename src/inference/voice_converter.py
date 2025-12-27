"""
Voice Converter for Bangla Voice Cloning.

Converts synthesized speech to sound more like the target voice
using pitch shifting and formant manipulation.
"""

import io
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import soundfile as sf
from loguru import logger

try:
    import parselmouth
    from parselmouth.praat import call
    PARSELMOUTH_AVAILABLE = True
except ImportError:
    PARSELMOUTH_AVAILABLE = False
    logger.warning("parselmouth not available")

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False


class VoiceConverter:
    """
    Converts audio to match target voice characteristics.
    
    Uses pitch shifting and formant manipulation to make
    synthesized speech sound more like the target speaker.
    """
    
    def __init__(self):
        self.target_pitch: Optional[float] = None
        self.target_pitch_std: Optional[float] = None
        self.target_formants: Optional[list] = None
        self.source_audio: Optional[np.ndarray] = None
        self.sample_rate = 22050
        
    def analyze_voice(self, audio_path: str) -> dict:
        """
        Analyze voice characteristics from audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Dictionary with voice characteristics
        """
        if not PARSELMOUTH_AVAILABLE:
            logger.warning("parselmouth not available for voice analysis")
            return {}
        
        try:
            sound = parselmouth.Sound(audio_path)
            
            # Extract pitch
            pitch = call(sound, "To Pitch", 0.0, 75, 600)
            pitch_values = pitch.selected_array['frequency']
            pitch_values = pitch_values[pitch_values > 0]  # Remove unvoiced
            
            if len(pitch_values) > 0:
                mean_pitch = np.mean(pitch_values)
                std_pitch = np.std(pitch_values)
            else:
                mean_pitch = 150  # Default
                std_pitch = 30
            
            # Extract formants
            formant = call(sound, "To Formant (burg)", 0.0, 5, 5500, 0.025, 50)
            
            # Get average formants
            formants = []
            for i in range(1, 4):  # F1, F2, F3
                f_values = []
                for t in np.arange(0, sound.duration, 0.01):
                    try:
                        f = call(formant, "Get value at time", i, t, "Hertz", "Linear")
                        if not np.isnan(f):
                            f_values.append(f)
                    except:
                        pass
                if f_values:
                    formants.append(np.mean(f_values))
                else:
                    formants.append(0)
            
            self.target_pitch = mean_pitch
            self.target_pitch_std = std_pitch
            self.target_formants = formants
            
            # Load source audio for later use
            self.source_audio, self.sample_rate = librosa.load(audio_path, sr=self.sample_rate)
            
            logger.info(f"Voice analyzed: pitch={mean_pitch:.1f}Hz, formants={formants}")
            
            return {
                "pitch_mean": mean_pitch,
                "pitch_std": std_pitch,
                "formants": formants,
                "duration": sound.duration
            }
            
        except Exception as e:
            logger.error(f"Voice analysis failed: {e}")
            return {}
    
    def convert(
        self,
        audio: np.ndarray,
        sr: int,
        target_pitch: Optional[float] = None,
    ) -> np.ndarray:
        """
        Convert audio to match target voice.
        
        Args:
            audio: Input audio array
            sr: Sample rate
            target_pitch: Target pitch in Hz (uses analyzed pitch if None)
            
        Returns:
            Converted audio array
        """
        if not PARSELMOUTH_AVAILABLE or not LIBROSA_AVAILABLE:
            logger.warning("Required libraries not available for voice conversion")
            return audio
        
        target_pitch = target_pitch or self.target_pitch
        if target_pitch is None:
            logger.warning("No target pitch set, returning original audio")
            return audio
        
        try:
            # Save to temp file for parselmouth
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                sf.write(tmp.name, audio, sr)
                tmp_path = tmp.name
            
            sound = parselmouth.Sound(tmp_path)
            
            # Analyze source pitch
            source_pitch = call(sound, "To Pitch", 0.0, 75, 600)
            source_pitch_values = source_pitch.selected_array['frequency']
            source_pitch_values = source_pitch_values[source_pitch_values > 0]
            
            if len(source_pitch_values) > 0:
                source_mean_pitch = np.mean(source_pitch_values)
            else:
                source_mean_pitch = 200  # Default female
            
            # Calculate pitch shift ratio
            pitch_ratio = target_pitch / source_mean_pitch
            
            # Shift pitch using PSOLA
            manipulation = call(sound, "To Manipulation", 0.01, 75, 600)
            pitch_tier = call(manipulation, "Extract pitch tier")
            
            # Multiply all pitch points
            call(pitch_tier, "Multiply frequencies", 
                 sound.xmin, sound.xmax, pitch_ratio)
            
            call([manipulation, pitch_tier], "Replace pitch tier")
            converted_sound = call(manipulation, "Get resynthesis (overlap-add)")
            
            # Get the converted audio
            converted_audio = converted_sound.values[0]
            
            # Clean up
            Path(tmp_path).unlink(missing_ok=True)
            
            logger.info(f"Voice converted: {source_mean_pitch:.1f}Hz -> {target_pitch:.1f}Hz")
            
            return converted_audio.astype(np.float32)
            
        except Exception as e:
            logger.error(f"Voice conversion failed: {e}")
            return audio
    
    def convert_file(
        self,
        input_path: str,
        output_path: str,
        target_pitch: Optional[float] = None,
    ) -> str:
        """
        Convert audio file to match target voice.
        
        Args:
            input_path: Input audio file path
            output_path: Output audio file path
            target_pitch: Target pitch in Hz
            
        Returns:
            Path to converted audio file
        """
        audio, sr = librosa.load(input_path, sr=self.sample_rate)
        converted = self.convert(audio, sr, target_pitch)
        sf.write(output_path, converted, sr)
        return output_path


def analyze_voice_from_files(audio_files: list[str]) -> dict:
    """
    Analyze voice characteristics from multiple audio files.
    
    Args:
        audio_files: List of audio file paths
        
    Returns:
        Aggregated voice characteristics
    """
    converter = VoiceConverter()
    
    all_pitches = []
    all_formants = []
    
    for audio_file in audio_files:
        try:
            result = converter.analyze_voice(audio_file)
            if result:
                all_pitches.append(result.get("pitch_mean", 0))
                if result.get("formants"):
                    all_formants.append(result["formants"])
        except Exception as e:
            logger.error(f"Failed to analyze {audio_file}: {e}")
    
    if all_pitches:
        avg_pitch = np.mean([p for p in all_pitches if p > 0])
    else:
        avg_pitch = 150  # Default
    
    if all_formants:
        avg_formants = np.mean(all_formants, axis=0).tolist()
    else:
        avg_formants = []
    
    return {
        "pitch_mean": avg_pitch,
        "formants": avg_formants,
        "num_samples": len(audio_files)
    }


# Quick test
if __name__ == "__main__":
    print("VoiceConverter module loaded")
    print(f"Parselmouth available: {PARSELMOUTH_AVAILABLE}")
    print(f"Librosa available: {LIBROSA_AVAILABLE}")
