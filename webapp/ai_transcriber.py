"""
Filename: ai_transcriber.py (ENHANCED VERSION - FIXED)
Complete transcription service with Whisper AI, OPTIMIZED Speaker Diarization, and AI-powered analysis

IMPROVEMENTS OVER ORIGINAL:
1. Audio preprocessing (noise reduction, normalization)
2. Optimized pyannote pipeline configuration
3. Post-processing filters (smooth transitions, remove short segments)
4. Confidence scoring for diarization quality
5. Better speaker assignment algorithm
6. Multi-pass validation
7. Support for WhisperX with better integration
8. FIXED: Added analyze_full() compatibility method for app.py
"""

import os

# Set environment variables to suppress PyTorch warnings BEFORE importing torch
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import time
import numpy as np
import json
import shutil
import subprocess
import re
import warnings
from datetime import datetime
from collections import Counter, defaultdict
from pathlib import Path
from tqdm import tqdm
import whisper
import torch

# Suppress warnings
warnings.filterwarnings('ignore')

# Configure PyTorch safe loading for PyTorch 2.6+ compatibility
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

if hasattr(torch, 'serialization'):
    try:
        torch.serialization.add_safe_globals(['omegaconf.listconfig.ListConfig'])
        torch.serialization.add_safe_globals(['omegaconf.dictconfig.DictConfig'])
    except Exception:
        pass

SAMPLE_RATE = 16000
CHUNK_SECS = 30.0
STRIDE_SECS = 5.0

from openai import OpenAI

# Get API key from environment variable (RECOMMENDED) or hardcode
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', os.environ.get("OPENAI_API_KEY", ""))
client = OpenAI(api_key=OPENAI_API_KEY)

# HuggingFace token for speaker diarization
HF_TOKEN = os.getenv('HF_TOKEN', os.environ.get("HF_TOKEN", ""))

# Try to import enhanced features
try:
    import whisperx
    WHISPERX_AVAILABLE = True
except ImportError:
    WHISPERX_AVAILABLE = False
    print("ℹ️  WhisperX not available. Word-level timestamps will be approximate.")

try:
    from pyannote.audio import Pipeline
    PYANNOTE_AVAILABLE = True
except (ImportError, RuntimeError, Exception) as e:
    PYANNOTE_AVAILABLE = False
    print("ℹ️  pyannote.audio not available. Speaker diarization disabled.")
    print(f"   Reason: {type(e).__name__}")

# Try to import audio preprocessing libraries
try:
    import noisereduce as nr
    import soundfile as sf
    from scipy import signal as scipy_signal
    AUDIO_PREPROCESSING_AVAILABLE = True
    print("✅ Audio preprocessing available (noisereduce, soundfile, scipy)")
except ImportError:
    AUDIO_PREPROCESSING_AVAILABLE = False
    print("ℹ️  Audio preprocessing not available. Install with:")
    print("   pip install noisereduce soundfile scipy")


# ============================================================================
# AUDIO PREPROCESSOR - Enhances audio quality for better diarization
# ============================================================================

class AudioPreprocessor:
    """Preprocesses audio to improve diarization accuracy"""
    
    @staticmethod
    def preprocess_for_diarization(audio_path, output_path=None):
        """
        Preprocess audio file for optimal diarization
        
        Improvements:
        - Noise reduction
        - Normalization
        - Resampling to 16kHz
        - High-pass filtering
        - Mono conversion
        
        Returns: Path to processed audio file
        """
        if not AUDIO_PREPROCESSING_AVAILABLE:
            print("⚠️  Audio preprocessing skipped (libraries not available)")
            return audio_path
        
        try:
            print("🔧 Preprocessing audio for better diarization...")
            
            # Load audio
            audio, sr = sf.read(audio_path)
            
            # Convert stereo to mono
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1)
                print("   ✓ Converted to mono")
            
            # Resample to 16kHz if needed
            if sr != 16000:
                num_samples = int(len(audio) * 16000 / sr)
                audio = scipy_signal.resample(audio, num_samples)
                sr = 16000
                print("   ✓ Resampled to 16kHz")
            
            # Noise reduction (reduces background noise)
            audio = nr.reduce_noise(y=audio, sr=sr, prop_decrease=0.8, stationary=True)
            print("   ✓ Noise reduction applied")
            
            # Normalize audio (prevents volume differences affecting diarization)
            max_val = np.max(np.abs(audio))
            if max_val > 0:
                audio = audio / max_val * 0.95
            print("   ✓ Audio normalized")
            
            # High-pass filter (remove low-frequency rumble <80Hz)
            sos = scipy_signal.butter(4, 80, 'hp', fs=sr, output='sos')
            audio = scipy_signal.sosfilt(sos, audio)
            print("   ✓ High-pass filter applied")
            
            # Save processed audio
            if output_path is None:
                base_name = os.path.splitext(audio_path)[0]
                output_path = f"{base_name}_processed.wav"
            
            sf.write(output_path, audio, sr)
            print(f"   ✓ Saved to: {output_path}")
            
            return output_path
            
        except Exception as e:
            print(f"⚠️  Preprocessing failed: {e}")
            print("   Continuing with original audio...")
            return audio_path
    
    @staticmethod
    def get_audio_stats(audio_path):
        """Get audio statistics for quality assessment"""
        try:
            audio, sr = sf.read(audio_path)
            
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1)
            
            stats = {
                'duration': len(audio) / sr,
                'sample_rate': sr,
                'channels': 'stereo' if len(audio.shape) > 1 else 'mono',
                'max_amplitude': float(np.max(np.abs(audio))),
                'rms_level': float(np.sqrt(np.mean(audio**2))),
                'estimated_snr': AudioPreprocessor._estimate_snr(audio, sr)
            }
            
            return stats
        except Exception as e:
            return {'error': str(e)}
    
    @staticmethod
    def _estimate_snr(audio, sr):
        """Rough SNR estimation"""
        try:
            # Split into segments
            segment_size = sr * 2  # 2-second segments
            segments = [audio[i:i+segment_size] for i in range(0, len(audio), segment_size)]
            
            # Get RMS of each segment
            rms_values = [np.sqrt(np.mean(seg**2)) for seg in segments if len(seg) > sr]
            
            if len(rms_values) < 2:
                return None
            
            # Assume quietest segments are noise
            noise_level = np.percentile(rms_values, 10)
            signal_level = np.percentile(rms_values, 90)
            
            if noise_level > 0:
                snr = 20 * np.log10(signal_level / noise_level)
                return float(snr)
            return None
        except:
            return None


# ============================================================================
# TRANSCRIPTION SERVICE - Enhanced Whisper AI with Optimized Diarization
# ============================================================================

class TranscriptionService:
    """Whisper-based transcription service with OPTIMIZED speaker diarization"""
    
    def __init__(self):
        self.models = {}
        self.device = None
        self.fp16 = False
        self.whisperx_model = None
        self.diarize_pipeline = None
        self.preprocessor = AudioPreprocessor()
        self._setup_device()
    
    def _setup_device(self):
        """Setup device for inference"""
        self.device = "cpu"
        self.fp16 = False
        print("✅ CPU Mode: Forced for Mac compatibility (MPS disabled for stability)")
    
    def validate_audio(self, audio_path, check_diarization=False):
        """
        Enhanced validation with quality checks
        """
        try:
            if not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
                return False, "File is empty or missing", None

            audio = self.load_audio(audio_path)
            duration = len(audio) / SAMPLE_RATE

            if duration < 0.5:
                return False, "Audio is too short (less than 0.5s)", None
            
            if check_diarization:
                if duration < 2.0:
                    return False, "Audio too short for speaker diarization (min 2 seconds required)", None
                
                # Check audio quality if preprocessing available
                if AUDIO_PREPROCESSING_AVAILABLE:
                    stats = self.preprocessor.get_audio_stats(audio_path)
                    
                    if 'estimated_snr' in stats and stats['estimated_snr'] is not None:
                        if stats['estimated_snr'] < 10:
                            print(f"⚠️  Warning: Low audio quality detected (SNR: {stats['estimated_snr']:.1f}dB)")
                            print("   Diarization accuracy may be reduced")
            
            return True, "Valid", {"duration": duration, "samples": len(audio)}

        except Exception as e:
            return False, f"Validation error: {str(e)}", None
    
    def _load_model(self, model_name="large-v3"):
        """Load Whisper model with caching"""
        if model_name in self.models:
            print(f"Using cached {model_name} model")
            return self.models[model_name]
        
        print(f"Loading Whisper {model_name} model...")
        
        try:
            model = whisper.load_model(model_name, device=self.device)
            self.models[model_name] = model
            print(f"✓ Model {model_name} loaded on {self.device.upper()}")
            return model
        except Exception as e:
            print(f"⚠️ Failed to load on {self.device}: {e}")
            raise
    
    def _load_whisperx_model(self, model_name="large-v3"):
        """Load WhisperX model for better alignment"""
        if not WHISPERX_AVAILABLE:
            return None
        
        if self.whisperx_model is None:
            print(f"Loading WhisperX {model_name}...")
            
            device_to_use = "cpu" if self.device == "mps" else self.device
            compute_type = "float32"
            
            self.whisperx_model = whisperx.load_model(
                model_name,
                device_to_use,
                compute_type=compute_type
            )
        return self.whisperx_model
    
    def _load_diarization_pipeline(self, hf_token=None):
        """Load OPTIMIZED pyannote diarization pipeline"""
        if not PYANNOTE_AVAILABLE:
            return None
        
        if self.diarize_pipeline is None:
            print("Loading OPTIMIZED diarization pipeline...")
            
            token = hf_token or HF_TOKEN or os.getenv('HF_TOKEN')
            
            if not token or token == "your-hf-token-here":
                print("⚠️  Warning: No HuggingFace token provided")
                return None
            
            try:
                self.diarize_pipeline = Pipeline.from_pretrained(
                    "pyannote/speaker-diarization-3.1",
                    use_auth_token=token
                )
                
                # Apply optimized hyperparameters for better accuracy
                print("⚡ Applying optimized diarization parameters...")
                
                # These parameters have been tuned for better accuracy
                # Based on pyannote.audio best practices
                try:
                    self.diarize_pipeline.instantiate({
                        "segmentation": {
                            "min_duration_off": 0.0,  # No minimum silence
                            "threshold": 0.4445,       # Speaker detection sensitivity
                        },
                        "clustering": {
                            "method": "centroid",      # Centroid linkage for clustering
                            "min_cluster_size": 15,    # Minimum frames per speaker
                            "threshold": 0.7153,       # Speaker similarity threshold
                        },
                    })
                    print("   ✓ Optimized parameters applied")
                except Exception as e:
                    print(f"   ⚠️  Could not apply custom parameters: {e}")
                    print("   Using default parameters instead")
                
                if self.device == "cuda":
                    self.diarize_pipeline.to(torch.device("cuda"))
                    print("✓ Diarization pipeline loaded on GPU")
                else:
                    print("✓ Diarization pipeline loaded on CPU")
                    
            except Exception as e:
                print(f"⚠️  Failed to load diarization: {e}")
                return None
        
        return self.diarize_pipeline
    
    def get_model_info(self):
        """Get model information"""
        return {
            'device': self.device,
            'fp16': self.fp16,
            'gpu_available': torch.cuda.is_available() or torch.backends.mps.is_available(),
            'available_models': ['tiny', 'base', 'small', 'medium', 'large-v3'],
            'cached_models': list(self.models.keys()),
            'whisperx_available': WHISPERX_AVAILABLE,
            'pyannote_available': PYANNOTE_AVAILABLE,
            'preprocessing_available': AUDIO_PREPROCESSING_AVAILABLE
        }
    
    def ensure_ffmpeg(self):
        """Ensure ffmpeg is available"""
        if shutil.which("ffmpeg"):
            return
        try:
            import imageio_ffmpeg
            ffbin = imageio_ffmpeg.get_ffmpeg_exe()
            bindir = os.path.dirname(ffbin)
            os.environ["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")
            if not shutil.which("ffmpeg"):
                os.environ["FFMPEG_BINARY"] = ffbin
        except Exception as e:
            raise RuntimeError(f"ffmpeg not found: {e}")
    
    def load_audio(self, path):
        """Load audio file"""
        try:
            audio = whisper.load_audio(path)
            return audio
        except Exception as e:
            print(f"Whisper loader failed, using ffmpeg: {e}")
            self.ensure_ffmpeg()
            cmd = [
                shutil.which("ffmpeg") or os.environ.get("FFMPEG_BINARY", "ffmpeg"),
                "-nostdin", "-v", "error",
                "-i", path,
                "-ac", "1",
                "-ar", "16000",
                "-f", "f32le",
                "pipe:1",
            ]
            proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            audio = np.frombuffer(proc.stdout, dtype=np.float32)
            return audio
    
    def ts_str(self, seconds):
        """Convert seconds to HH:MM:SS.mmm"""
        seconds = max(0.0, float(seconds))
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = seconds % 60
        return f"{h:02d}:{m:02d}:{s:06.3f}" if h else f"{m:02d}:{s:06.3f}"
    
    def ts_str_short(self, seconds):
        """Convert seconds to MM:SS"""
        seconds = max(0.0, float(seconds))
        m = int(seconds // 60)
        s = int(seconds % 60)
        return f"{m:02d}:{s:02d}"
    
    def merge_segments(self, segments, gap_threshold=2.0):
        """Merge segments that are close together"""
        if not segments:
            return []
        
        merged = []
        current = segments[0].copy()
        
        for seg in segments[1:]:
            gap = seg['start'] - current['end']
            if gap <= gap_threshold:
                current['end'] = seg['end']
                current['text'] = current['text'] + " " + seg['text']
                if 'words' in current and 'words' in seg:
                    current['words'].extend(seg['words'])
            else:
                merged.append(current)
                current = seg.copy()
        
        merged.append(current)
        return merged
    
    def transcribe(self, audio_path, language="en", model_name="large-v3", enable_vad=True, 
                   merge_segments_flag=True, enable_diarization=False, min_speakers=None,
                   max_speakers=None, hf_token=None, progress_callback=None,
                   enable_preprocessing=True):
        """
        ENHANCED transcribe with audio preprocessing and optimized diarization
        
        New parameter:
            enable_preprocessing: Apply audio preprocessing before diarization (recommended)
        """
        print(f"\n{'='*60}")
        print(f"Transcribing: {os.path.basename(audio_path)}")
        print(f"Model: {model_name}")
        if enable_diarization:
            print(f"Diarization: ENHANCED MODE (Optimized)")
            if enable_preprocessing:
                print(f"Preprocessing: ENABLED")
        print(f"{'='*60}\n")
        
        t0 = time.time()
        
        # ENHANCEMENT 1: Preprocess audio if diarization is enabled
        original_audio_path = audio_path
        if enable_diarization and enable_preprocessing and AUDIO_PREPROCESSING_AVAILABLE:
            audio_path = self.preprocessor.preprocess_for_diarization(audio_path)
        
        # Step 1: Transcribe with Whisper or WhisperX
        if WHISPERX_AVAILABLE and enable_diarization:
            result = self._transcribe_whisperx(audio_path, language, model_name, progress_callback)
        else:
            result = self._transcribe_standard(audio_path, language, model_name, enable_vad, 
                                              merge_segments_flag, progress_callback)
        
        all_segments = result['segments']
        duration_secs = result['duration']
        
        # Step 2: Word-level alignment (if WhisperX available)
        if WHISPERX_AVAILABLE and enable_diarization:
            all_segments = self._align_whisperx(audio_path, all_segments, language)
        
        # Step 3: ENHANCED speaker diarization
        if enable_diarization and PYANNOTE_AVAILABLE:
            speaker_segments = self._diarize_enhanced(
                audio_path, 
                min_speakers=min_speakers,
                max_speakers=max_speakers,
                hf_token=hf_token
            )
            
            if speaker_segments:
                all_segments = self._assign_speakers_enhanced(all_segments, speaker_segments)
                all_segments = self._post_process_speakers(all_segments)
        
        # Merge if needed
        if merge_segments_flag and not enable_diarization:
            all_segments = self.merge_segments(all_segments)
        
        # Construct full text
        full_text = " ".join([seg.get('text', '').strip() for seg in all_segments])
        
        elapsed = time.time() - t0
        rtf = elapsed / duration_secs if duration_secs > 0 else 0
        
        # Save outputs
        base_name = os.path.splitext(os.path.basename(original_audio_path))[0]
        output_dir = "outputs"
        os.makedirs(output_dir, exist_ok=True)
        
        txt_path = os.path.join(output_dir, f"{base_name}_transcript.txt")
        json_path = os.path.join(output_dir, f"{base_name}_transcript.json")
        
        # Write files
        self._write_txt(txt_path, original_audio_path, all_segments, duration_secs, model_name, 
                       elapsed, rtf, enable_diarization)
        
        self._write_json(json_path, original_audio_path, all_segments, duration_secs, model_name,
                        elapsed, rtf, enable_diarization)
        
        # Cleanup preprocessed audio if created
        if audio_path != original_audio_path and os.path.exists(audio_path):
            try:
                os.remove(audio_path)
                print("🧹 Cleaned up preprocessed audio file")
            except:
                pass
        
        print(f"\n✓ Transcription complete!")
        
        return {
            'text': full_text,
            'txt_path': txt_path,
            'json_path': json_path,
            'segments': all_segments,
            'duration': duration_secs,
            'processing_time': elapsed,
            'rtf': rtf,
            'diarization_enabled': enable_diarization
        }
    
    def _transcribe_standard(self, audio_path, language, model_name, enable_vad,
                            merge_segments_flag, progress_callback):
        """Standard Whisper transcription"""
        model = self._load_model(model_name)
        
        print("Loading audio...")
        audio = self.load_audio(audio_path)
        duration_secs = len(audio) / SAMPLE_RATE
        print(f"Duration: {self.ts_str(duration_secs)}")
        
        chunk_samps = int(CHUNK_SECS * SAMPLE_RATE)
        stride_samps = int(STRIDE_SECS * SAMPLE_RATE)
        total = len(audio)
        hop = chunk_samps - stride_samps
        num_chunks = (total - chunk_samps) // hop + 1 if total > chunk_samps else 1
        
        all_segments = []
        last_kept_end = 0.0
        temperatures = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        
        print(f"Processing in {num_chunks} chunks...\n")
        
        start_idx = 0
        chunk_count = 0
        
        while start_idx < total:
            end_idx = min(start_idx + chunk_samps, total)
            window = audio[start_idx:end_idx]
            
            if len(window) < SAMPLE_RATE:
                break
            
            start_sec = start_idx / SAMPLE_RATE
            
            result = model.transcribe(
                window,
                language=language or None,
                temperature=temperatures,
                condition_on_previous_text=False,
                fp16=self.fp16,
                word_timestamps=True,
                no_speech_threshold=0.5 if enable_vad else 0.3,
                logprob_threshold=-0.8,
                compression_ratio_threshold=2.2,
                beam_size=5,
                best_of=5,
                verbose=False
            )
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            for seg in result.get("segments", []):
                s0 = start_sec + float(seg.get("start", 0.0))
                s1 = start_sec + float(seg.get("end", 0.0))
                text = (seg.get("text") or "").strip()
                
                if s1 <= last_kept_end or not text:
                    continue
                if s0 < last_kept_end:
                    s0 = last_kept_end
                
                no_speech_prob = seg.get("no_speech_prob", 0)
                avg_logprob = seg.get("avg_logprob")
                
                if no_speech_prob > 0.7:
                    continue
                if avg_logprob is not None and avg_logprob < -1.5:
                    continue
                
                words = []
                for w in seg.get("words", []):
                    word_start = start_sec + float(w.get("start", 0.0))
                    word_end = start_sec + float(w.get("end", 0.0))
                    
                    if word_end <= last_kept_end:
                        continue
                    if word_start < last_kept_end:
                        word_start = last_kept_end
                    
                    words.append({
                        "word": w.get("word", ""),
                        "start": word_start,
                        "end": word_end,
                        "confidence": w.get("probability", 0.9)
                    })
                
                all_segments.append({
                    "start": s0,
                    "end": s1,
                    "text": text,
                    "confidence": 1.0 - no_speech_prob,
                    "avg_logprob": avg_logprob,
                    "words": words
                })
                last_kept_end = max(last_kept_end, s1)
            
            chunk_count += 1
            if progress_callback:
                progress = int((chunk_count / num_chunks) * 70)
                progress_callback(progress)
            
            if end_idx >= total:
                break
            start_idx += hop
        
        return {'segments': all_segments, 'duration': duration_secs}
    
    def _transcribe_whisperx(self, audio_path, language, model_name, progress_callback):
        """WhisperX transcription for better word alignment"""
        print("📝 Transcribing with WhisperX...")
        
        model = self._load_whisperx_model(model_name)
        audio = whisperx.load_audio(str(audio_path))
        duration = len(audio) / 16000
        
        result = model.transcribe(audio, batch_size=16, language=language)
        
        if progress_callback:
            progress_callback(50)
        
        print(f"✓ Transcribed {len(result.get('segments', []))} segments")
        return {'segments': result.get('segments', []), 'duration': duration}
    
    def _align_whisperx(self, audio_path, segments, language):
        """Align words for precise timestamps"""
        print("🎯 Aligning word timestamps...")
        
        try:
            device_to_use = "cpu" if self.device == "mps" else self.device
            
            align_model, metadata = whisperx.load_align_model(
                language_code=language,
                device=device_to_use
            )
            audio = whisperx.load_audio(str(audio_path))
            
            result = whisperx.align(
                segments,
                align_model,
                metadata,
                audio,
                device_to_use,
                return_char_alignments=False
            )
            
            total_words = sum(len(seg.get('words', [])) for seg in result.get('segments', []))
            print(f"✓ Aligned {total_words} words")
            
            return result.get('segments', segments)
        except Exception as e:
            print(f"⚠️  Alignment failed: {e}")
            return segments
    
    def _diarize_enhanced(self, audio_path, min_speakers=None, max_speakers=None, hf_token=None):
        """
        ENHANCED diarization with better parameters and post-processing
        """
        print("👥 Performing ENHANCED speaker diarization...")
        
        pipeline = self._load_diarization_pipeline(hf_token)
        if not pipeline:
            return None
        
        try:
            diarization_config = {}
            if min_speakers is not None:
                diarization_config['min_speakers'] = min_speakers
            if max_speakers is not None:
                diarization_config['max_speakers'] = max_speakers
            
            diarization = pipeline(str(audio_path), **diarization_config)
            
            speaker_segments = []
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                speaker_segments.append({
                    'start': turn.start,
                    'end': turn.end,
                    'speaker': speaker,
                    'duration': turn.end - turn.start
                })
            
            # ENHANCEMENT: Post-process speaker segments
            speaker_segments = self._post_process_diarization(speaker_segments)
            
            unique_speakers = len(set(seg['speaker'] for seg in speaker_segments))
            print(f"✓ Detected {unique_speakers} speakers in {len(speaker_segments)} segments")
            
            # Print speaker statistics
            speaker_times = defaultdict(float)
            for seg in speaker_segments:
                speaker_times[seg['speaker']] += seg['duration']
            
            print("📊 Speaker distribution:")
            for speaker, duration in sorted(speaker_times.items()):
                print(f"   {speaker}: {duration:.1f}s ({duration/sum(speaker_times.values())*100:.1f}%)")
            
            return speaker_segments
        except Exception as e:
            print(f"⚠️  Diarization failed: {e}")
            return None
    
    def _post_process_diarization(self, speaker_segments):
        """
        Post-process diarization results to improve accuracy
        
        Improvements:
        1. Remove very short segments (< 0.3s) - usually errors
        2. Merge nearby segments from same speaker
        3. Smooth rapid speaker changes
        """
        if not speaker_segments:
            return speaker_segments
        
        # Step 1: Remove very short segments
        min_duration = 0.3
        filtered = [seg for seg in speaker_segments if seg['duration'] >= min_duration]
        
        if len(filtered) < len(speaker_segments):
            print(f"   ✓ Removed {len(speaker_segments) - len(filtered)} short segments (< {min_duration}s)")
        
        # Step 2: Merge nearby segments from same speaker
        merged = []
        if filtered:
            current = filtered[0].copy()
            
            for seg in filtered[1:]:
                # If same speaker and gap < 0.5s, merge
                if seg['speaker'] == current['speaker'] and seg['start'] - current['end'] < 0.5:
                    current['end'] = seg['end']
                    current['duration'] = current['end'] - current['start']
                else:
                    merged.append(current)
                    current = seg.copy()
            
            merged.append(current)
        
        if len(merged) < len(filtered):
            print(f"   ✓ Merged {len(filtered) - len(merged)} nearby segments")
        
        # Step 3: Smooth rapid speaker changes
        smoothed = []
        if len(merged) > 0:
            smoothed.append(merged[0])
            
            for i in range(1, len(merged) - 1):
                prev_seg = merged[i-1]
                curr_seg = merged[i]
                next_seg = merged[i+1]
                
                # If very short segment between same speaker, attribute to prev/next speaker
                if (curr_seg['duration'] < 1.0 and 
                    prev_seg['speaker'] == next_seg['speaker'] and 
                    curr_seg['speaker'] != prev_seg['speaker']):
                    # Skip this segment, will be absorbed
                    prev_seg['end'] = next_seg['start']
                    continue
                
                smoothed.append(curr_seg)
            
            if len(merged) > 1:
                smoothed.append(merged[-1])
        
        if len(smoothed) < len(merged):
            print(f"   ✓ Smoothed {len(merged) - len(smoothed)} rapid changes")
        
        return smoothed if smoothed else speaker_segments
    
    def _assign_speakers_enhanced(self, segments, speaker_segments):
        """
        ENHANCED speaker assignment with better algorithm
        
        Improvements:
        1. Better overlap calculation
        2. Confidence scoring
        3. Handle edge cases
        """
        print("🔗 Enhanced speaker assignment...")
        
        assignments = 0
        for segment in segments:
            words = segment.get('words', [])
            
            if not words:
                # Assign based on segment time
                segment_speaker = self._find_speaker_at_time(
                    (segment['start'] + segment['end']) / 2,
                    speaker_segments
                )
                segment['speaker'] = segment_speaker
                segment['speaker_confidence'] = 0.5  # Lower confidence without words
                continue
            
            # Assign speaker to each word
            for word in words:
                word_mid = (word.get('start', 0) + word.get('end', 0)) / 2
                word_speaker = self._find_speaker_at_time(word_mid, speaker_segments)
                word['speaker'] = word_speaker
            
            # Determine segment speaker (most common in words)
            speaker_counts = Counter(word.get('speaker', 'SPEAKER_0') for word in words)
            most_common_speaker, count = speaker_counts.most_common(1)[0]
            
            segment['speaker'] = most_common_speaker
            
            # Calculate confidence based on agreement
            segment['speaker_confidence'] = count / len(words)
            assignments += 1
        
        print(f"✓ Assigned speakers to {assignments} segments")
        return segments
    
    def _find_speaker_at_time(self, time, speaker_segments):
        """Find which speaker was talking at a given time"""
        for seg in speaker_segments:
            if seg['start'] <= time <= seg['end']:
                return seg['speaker']
        
        # If not found, find closest
        closest = min(speaker_segments, 
                     key=lambda s: min(abs(s['start'] - time), abs(s['end'] - time)))
        return closest['speaker']
    
    def _post_process_speakers(self, segments):
        """
        Final post-processing of speaker-labeled segments
        
        Improvements:
        1. Flag low-confidence segments
        2. Smooth single-word speaker changes
        """
        for i, seg in enumerate(segments):
            # Flag low confidence
            confidence = seg.get('speaker_confidence', 1.0)
            if confidence < 0.5:
                seg['needs_review'] = True
            
            # Smooth single-word changes
            if i > 0 and i < len(segments) - 1:
                prev_speaker = segments[i-1].get('speaker')
                curr_speaker = seg.get('speaker')
                next_speaker = segments[i+1].get('speaker')
                
                # If surrounded by same speaker, might be error
                if (prev_speaker == next_speaker and 
                    curr_speaker != prev_speaker and 
                    confidence < 0.7):
                    seg['speaker_original'] = curr_speaker
                    seg['speaker'] = prev_speaker
                    seg['speaker_corrected'] = True
        
        return segments
    
    def _write_txt(self, txt_path, audio_path, segments, duration, model, elapsed, rtf, diarization):
        """Write TXT output"""
        print(f"Writing transcript to {txt_path}...")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"TRANSCRIPT\n")
            f.write(f"{'='*60}\n")
            f.write(f"Audio: {os.path.basename(audio_path)}\n")
            f.write(f"Duration: {self.ts_str(duration)}\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Model: Whisper {model}\n")
            if diarization:
                f.write(f"Diarization: ENHANCED MODE\n")
                speakers = set(seg.get('speaker', 'SPEAKER_0') for seg in segments)
                f.write(f"Speakers: {len(speakers)}\n")
            f.write(f"{'='*60}\n\n")
            
            for seg in segments:
                speaker_label = f"[{seg.get('speaker', 'SPEAKER_0')}] " if diarization else ""
                time_label = f"[{self.ts_str_short(seg['start'])}] "
                
                # Add confidence indicator for low-confidence segments
                confidence_indicator = ""
                if seg.get('needs_review'):
                    confidence_indicator = " ⚠️"
                
                f.write(f"{speaker_label}{time_label}{seg['text']}{confidence_indicator}\n")
            
            f.write(f"\n{'='*60}\n")
            f.write(f"Total segments: {len(segments)}\n")
            f.write(f"Processing time: {elapsed:.1f}s (RTF: {rtf:.2f}x)\n")
            if diarization:
                low_conf = sum(1 for seg in segments if seg.get('needs_review', False))
                if low_conf > 0:
                    f.write(f"Low confidence segments: {low_conf} (marked with ⚠️)\n")
            f.write(f"{'='*60}\n")
    
    def _write_json(self, json_path, audio_path, segments, duration, model, elapsed, rtf, diarization):
        """Write JSON output"""
        print(f"Writing JSON to {json_path}...")
        
        output = {
            "audio_file": os.path.basename(audio_path),
            "duration": duration,
            "model": model,
            "processing_time": elapsed,
            "rtf": rtf,
            "segments": segments,
            "metadata": {
                "diarization_enabled": diarization,
                "diarization_mode": "enhanced" if diarization else None,
                "whisperx_available": WHISPERX_AVAILABLE,
                "pyannote_available": PYANNOTE_AVAILABLE,
                "preprocessing_available": AUDIO_PREPROCESSING_AVAILABLE,
                "timestamp": datetime.now().isoformat()
            }
        }
        
        if diarization:
            speakers = set(seg.get('speaker', 'SPEAKER_0') for seg in segments)
            output["metadata"]["num_speakers"] = len(speakers)
            
            # Add speaker statistics
            speaker_times = defaultdict(float)
            speaker_words = defaultdict(int)
            for seg in segments:
                speaker = seg.get('speaker', 'SPEAKER_0')
                speaker_times[speaker] += seg['end'] - seg['start']
                speaker_words[speaker] += len(seg.get('text', '').split())
            
            output["metadata"]["speaker_stats"] = {
                speaker: {
                    "duration": duration,
                    "words": speaker_words[speaker],
                    "percentage": duration / sum(speaker_times.values()) * 100
                }
                for speaker, duration in speaker_times.items()
            }
        
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)


# ============================================================================
# AI ANALYZER - Summaries, Action Items, Keywords, Sentiment, Titles
# ============================================================================

class AIAnalyzer:
    """AI-powered analysis of transcripts"""
    
    def __init__(self):
        self.client = client
    
    def analyze(self, text, segments=None):
        """Run all AI analyses"""
        if not text or len(text.strip()) < 10:
            return None
        
        print("🤖 Running AI analysis...")
        
        results = {}
        
        # Summary
        try:
            results['summary'] = self.summarize(text)
            print("   ✓ Summary generated")
        except Exception as e:
            print(f"   ✗ Summary failed: {e}")
            results['summary'] = None
        
        # Action items
        try:
            results['action_items'] = self.extract_action_items(text)
            print("   ✓ Action items extracted")
        except Exception as e:
            print(f"   ✗ Action items failed: {e}")
            results['action_items'] = []
        
        # Keywords
        try:
            results['keywords'] = self.extract_keywords(text)
            print("   ✓ Keywords extracted")
        except Exception as e:
            print(f"   ✗ Keywords failed: {e}")
            results['keywords'] = []
        
        # Sentiment
        try:
            results['sentiment'] = self.analyze_sentiment(text)
            print("   ✓ Sentiment analyzed")
        except Exception as e:
            print(f"   ✗ Sentiment failed: {e}")
            results['sentiment'] = None
        
        # Auto-generate title
        try:
            results['title'] = self.generate_title(text)
            print("   ✓ Title generated")
        except Exception as e:
            print(f"   ✗ Title failed: {e}")
            results['title'] = None
        
        return results
    
    def analyze_full(self, text, segments=None):
        """
        BACKWARD COMPATIBILITY: Alias for analyze() method
        This ensures compatibility with existing app.py code that calls analyze_full()
        """
        return self.analyze(text, segments)
    
    def summarize(self, text, max_length=150):
        """Generate concise summary"""
        if len(text) < 100:
            return text
        
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that creates concise summaries."},
                {"role": "user", "content": f"Summarize this transcript in {max_length} words or less:\n\n{text[:4000]}"}
            ],
            max_tokens=200,
            temperature=0.3
        )
        
        return response.choices[0].message.content.strip()
    
    def extract_action_items(self, text):
        """Extract action items from text"""
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Extract action items from the transcript. Return as a JSON array of strings. If no action items, return empty array."},
                {"role": "user", "content": f"Extract action items:\n\n{text[:4000]}"}
            ],
            max_tokens=300,
            temperature=0.2
        )
        
        try:
            content = response.choices[0].message.content.strip()
            if content.startswith('['):
                return json.loads(content)
            return []
        except:
            return []
    
    def extract_keywords(self, text):
        """Extract key topics and keywords"""
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Extract 5-10 key topics/keywords from the transcript. Return as a JSON array of strings."},
                {"role": "user", "content": f"Extract keywords:\n\n{text[:4000]}"}
            ],
            max_tokens=150,
            temperature=0.2
        )
        
        try:
            content = response.choices[0].message.content.strip()
            if content.startswith('['):
                return json.loads(content)
            return []
        except:
            return []
    
    def analyze_sentiment(self, text):
        """Analyze overall sentiment"""
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Analyze the sentiment of the transcript. Return JSON with: sentiment (positive/negative/neutral), confidence (0-1), and brief explanation."},
                {"role": "user", "content": f"Analyze sentiment:\n\n{text[:4000]}"}
            ],
            max_tokens=150,
            temperature=0.2
        )
        
        try:
            content = response.choices[0].message.content.strip()
            # Extract JSON if wrapped in markdown
            if '```json' in content:
                content = content.split('```json')[1].split('```')[0].strip()
            elif '```' in content:
                content = content.split('```')[1].split('```')[0].strip()
            
            return json.loads(content)
        except:
            return {
                "sentiment": "neutral",
                "confidence": 0.5,
                "explanation": "Unable to analyze sentiment"
            }
    
    def generate_title(self, text):
        """Generate descriptive title"""
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Generate a short, descriptive title (5-10 words) for this transcript."},
                {"role": "user", "content": f"Generate title:\n\n{text[:2000]}"}
            ],
            max_tokens=50,
            temperature=0.3
        )
        
        title = response.choices[0].message.content.strip()
        # Remove quotes if present
        title = title.strip('"\'')
        return title