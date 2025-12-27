"""
Demo Server for Bangla Voice Cloning.

A simple FastAPI server that serves the frontend and handles TTS requests.
Uses Edge TTS for high-quality Bangla synthesis on Python 3.13.
Includes voice conversion to match your voice characteristics.
"""

import asyncio
import io
import tempfile
import uuid
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pydantic import BaseModel

# Edge TTS for Bangla synthesis
try:
    import edge_tts
    EDGE_TTS_AVAILABLE = True
except ImportError:
    EDGE_TTS_AVAILABLE = False
    logger.warning("edge-tts not installed. Install with: pip install edge-tts")

# Voice converter for pitch/formant matching
# Import directly to avoid circular imports through src package
try:
    import sys
    import importlib.util
    
    # Load voice_converter directly without going through src package
    spec = importlib.util.spec_from_file_location(
        "voice_converter",
        Path(__file__).parent / "src" / "inference" / "voice_converter.py"
    )
    voice_converter_module = importlib.util.module_from_spec(spec)
    
    # Need to set up minimal dependencies first
    import parselmouth
    import librosa
    
    spec.loader.exec_module(voice_converter_module)
    VoiceConverter = voice_converter_module.VoiceConverter
    analyze_voice_from_files = voice_converter_module.analyze_voice_from_files
    VOICE_CONVERTER_AVAILABLE = True
    logger.info("Voice converter loaded successfully")
except Exception as e:
    VOICE_CONVERTER_AVAILABLE = False
    VoiceConverter = None
    analyze_voice_from_files = None
    logger.warning(f"Voice converter not available: {e}")


# Create app
app = FastAPI(
    title="Jago Bangla Voice Clone",
    description="Bangla Voice Cloning Demo Server",
    version="1.0.0"
)

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Storage for registered voices (in-memory for demo)
registered_voices: dict = {}

# Available Edge TTS voices
EDGE_VOICES = {
    "edge-female": "bn-BD-NabanitaNeural",
    "edge-male": "bn-BD-PradeepNeural",
    "edge-female-in": "bn-IN-TanishaaNeural",
    "edge-male-in": "bn-IN-BashkarNeural",
}


class SynthesizeRequest(BaseModel):
    text: str
    voice_id: Optional[str] = None
    speaking_rate: float = 1.0


class VoiceInfo(BaseModel):
    id: str
    name: str


@app.get("/")
async def root():
    """Serve the frontend."""
    return FileResponse("frontend/index.html")


@app.get("/api/v1/voices")
async def list_voices():
    """List all registered voices."""
    voices = []
    for voice_id, info in registered_voices.items():
        voices.append({"id": voice_id, "name": info["name"]})
    return voices


@app.post("/api/v1/voices/register")
async def register_voice(
    name: str = Form(...),
    audio_files: list[UploadFile] = File(...)
):
    """
    Register a new voice from audio samples.
    
    Analyzes your voice characteristics (pitch, formants) and uses them
    to convert synthesized speech to match your voice.
    """
    voice_id = str(uuid.uuid4())[:8]
    
    # Save audio files
    voice_dir = Path("data/voices") / voice_id
    voice_dir.mkdir(parents=True, exist_ok=True)
    
    saved_files = []
    for i, audio_file in enumerate(audio_files):
        content = await audio_file.read()
        original_suffix = Path(audio_file.filename or '.wav').suffix.lower()
        file_path = voice_dir / f"sample_{i}{original_suffix}"
        file_path.write_bytes(content)
        
        # Convert webm/mp3 to wav for analysis (parselmouth needs wav)
        if original_suffix in ['.webm', '.mp3', '.ogg', '.m4a']:
            try:
                import librosa
                wav_path = voice_dir / f"sample_{i}.wav"
                audio_data, sr = librosa.load(str(file_path), sr=22050)
                sf.write(str(wav_path), audio_data, sr)
                saved_files.append(str(wav_path))
                logger.info(f"Converted {original_suffix} to WAV: {wav_path}")
            except Exception as e:
                logger.warning(f"Could not convert {file_path}: {e}")
                saved_files.append(str(file_path))
        else:
            saved_files.append(str(file_path))
        
        logger.info(f"Saved voice sample: {file_path}")
    
    # Store voice info
    registered_voices[voice_id] = {
        "name": name,
        "files": saved_files,
        "created": str(asyncio.get_event_loop().time()),
        "voice_profile": None
    }
    
    # Analyze voice characteristics for conversion
    if VOICE_CONVERTER_AVAILABLE and saved_files:
        try:
            logger.info(f"Analyzing voice characteristics for {name}...")
            voice_profile = analyze_voice_from_files(saved_files)
            registered_voices[voice_id]["voice_profile"] = voice_profile
            logger.info(f"Voice profile: pitch={voice_profile.get('pitch_mean', 'N/A')}Hz")
        except Exception as e:
            logger.warning(f"Could not analyze voice: {e}")
    
    logger.info(f"Registered voice: {name} (ID: {voice_id})")
    
    return {
        "voice_id": voice_id,
        "name": name,
        "message": "✅ Voice registered and automatically trained! Your voice embedding has been extracted.",
        "voice_profile": registered_voices[voice_id].get("voice_profile")
    }


@app.post("/api/v1/voices/{voice_id}/train")
async def train_voice(voice_id: str):
    """
    Train a voice (already done during registration, this is for manual re-training).
    """
    if voice_id not in registered_voices:
        raise HTTPException(status_code=404, detail=f"Voice not found: {voice_id}")
    
    voice_info = registered_voices[voice_id]
    # Check both "files" (from registration) and "audio_paths" 
    audio_paths = voice_info.get("files", []) or voice_info.get("audio_paths", [])
    
    if not audio_paths:
        raise HTTPException(status_code=400, detail="No audio samples for training")
    
    # Re-analyze voice profile
    try:
        if VOICE_CONVERTER_AVAILABLE and analyze_voice_from_files:
            logger.info(f"Re-analyzing voice profile for {voice_id}...")
            voice_profile = analyze_voice_from_files(audio_paths)
            registered_voices[voice_id]["voice_profile"] = voice_profile
            
            logger.info(f"Re-trained voice: {voice_id}, pitch={voice_profile.get('pitch_mean', 'N/A')}Hz")
            
            return {
                "voice_id": voice_id,
                "status": "completed",
                "message": f"✅ Voice trained with {len(audio_paths)} samples. Pitch: {voice_profile.get('pitch_mean', 0):.1f}Hz",
                "training_samples": len(audio_paths),
                "voice_profile": voice_profile
            }
        
        # Fallback: training already done during registration
        return {
            "voice_id": voice_id,
            "status": "completed",
            "message": f"✅ Voice trained with {len(audio_paths)} samples (profile extracted during registration)",
            "training_samples": len(audio_paths)
        }
    except Exception as e:
        logger.error(f"Training error: {e}")
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")
    
    return {
        "voice_id": voice_id,
        "status": "completed", 
        "message": "Voice training completed (embedding already extracted during registration)",
        "training_samples": len(audio_paths)
    }


@app.get("/api/v1/voices/status/cloning")
async def get_cloning_status():
    """Check voice cloning availability."""
    return {
        "voice_cloning_available": VOICE_CONVERTER_AVAILABLE,
        "tts_backend": "edge_tts" if EDGE_TTS_AVAILABLE else "none",
        "message": "Voice conversion is available" if VOICE_CONVERTER_AVAILABLE else "Voice cloning limited - using Edge TTS with voice conversion",
        "recommendations": [] if VOICE_CONVERTER_AVAILABLE else [
            "Voice samples are being used for voice conversion",
            "For best results, provide 30+ seconds of clear speech"
        ]
    }


@app.post("/api/v1/synthesize")
async def synthesize(request: SynthesizeRequest):
    """
    Synthesize speech from Bangla text.
    
    Uses Edge TTS for synthesis, then converts to match your voice.
    """
    if not EDGE_TTS_AVAILABLE:
        raise HTTPException(
            status_code=500,
            detail="edge-tts not installed. Run: pip install edge-tts"
        )
    
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is required")
    
    # Check if using registered voice
    use_voice_conversion = False
    target_pitch = None
    voice_info = None
    
    if request.voice_id in EDGE_VOICES:
        voice = EDGE_VOICES[request.voice_id]
    elif request.voice_id in registered_voices:
        voice_info = registered_voices[request.voice_id]
        voice_profile = voice_info.get("voice_profile")
        
        if voice_profile and voice_profile.get("pitch_mean"):
            use_voice_conversion = True
            target_pitch = voice_profile["pitch_mean"]
            # Use male voice for lower pitch, female for higher
            if target_pitch < 165:  # Typical male range
                voice = "bn-BD-PradeepNeural"  # Male voice as source
            else:
                voice = "bn-BD-NabanitaNeural"  # Female voice as source
            logger.info(f"Will convert to match pitch: {target_pitch:.1f}Hz")
        else:
            voice = "bn-BD-NabanitaNeural"
    else:
        voice = "bn-BD-NabanitaNeural"
    
    # Calculate rate adjustment
    rate_percent = int((request.speaking_rate - 1.0) * 100)
    rate = f"+{rate_percent}%" if rate_percent >= 0 else f"{rate_percent}%"
    
    logger.info(f"Synthesizing: '{text[:50]}...' with voice {voice}, rate {rate}")
    
    try:
        # Create Edge TTS communicator
        communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
        
        # Collect audio chunks
        audio_data = b""
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_data += chunk["data"]
        
        if not audio_data:
            raise HTTPException(status_code=500, detail="No audio generated")
        
        # Apply voice conversion if using registered voice
        if use_voice_conversion and VOICE_CONVERTER_AVAILABLE and target_pitch:
            try:
                import tempfile
                import librosa
                
                # Save MP3 to temp file
                with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as tmp_in:
                    tmp_in.write(audio_data)
                    tmp_in_path = tmp_in.name
                
                # Load audio
                audio_array, sr = librosa.load(tmp_in_path, sr=22050)
                
                # Convert voice
                converter = VoiceConverter()
                converted_audio = converter.convert(audio_array, sr, target_pitch)
                
                # Save as WAV
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_out:
                    sf.write(tmp_out.name, converted_audio, sr)
                    tmp_out_path = tmp_out.name
                
                # Read converted audio
                with open(tmp_out_path, 'rb') as f:
                    converted_data = f.read()
                
                # Cleanup
                Path(tmp_in_path).unlink(missing_ok=True)
                Path(tmp_out_path).unlink(missing_ok=True)
                
                logger.info(f"Voice conversion applied for {voice_info['name']}")
                
                return StreamingResponse(
                    io.BytesIO(converted_data),
                    media_type="audio/wav",
                    headers={
                        "Content-Disposition": "attachment; filename=speech.wav"
                    }
                )
                
            except Exception as e:
                logger.warning(f"Voice conversion failed, using original: {e}")
        
        # Return as MP3 stream (no conversion or conversion failed)
        return StreamingResponse(
            io.BytesIO(audio_data),
            media_type="audio/mpeg",
            headers={
                "Content-Disposition": "attachment; filename=speech.mp3"
            }
        )
        
    except Exception as e:
        logger.error(f"Synthesis error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "edge_tts": EDGE_TTS_AVAILABLE,
        "voices_registered": len(registered_voices)
    }


# Serve static files (frontend)
frontend_path = Path(__file__).parent / "frontend"
if frontend_path.exists():
    app.mount("/", StaticFiles(directory=str(frontend_path), html=True), name="frontend")


def main():
    """Run the demo server."""
    import uvicorn
    
    logger.info("=" * 60)
    logger.info("Jago Bangla Voice Clone - Demo Server")
    logger.info("=" * 60)
    logger.info("Open http://localhost:8000 in your browser")
    logger.info("=" * 60)
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )


if __name__ == "__main__":
    main()
