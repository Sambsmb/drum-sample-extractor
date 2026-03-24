"""
Professional audio processing module for drum samples.
Applies studio-quality processing to extracted drum hits:
- Noise gating
- Normalization (peak and RMS)
- Transient shaping (attack enhancement)
- DC offset removal
- Fade in/out
- High-pass filtering
- Sample rate conversion
- Bit depth conversion (16-bit or 24-bit WAV export)
"""

import logging
import os
from typing import Optional

import numpy as np
import soundfile as sf
from scipy import signal as scipy_signal

logger = logging.getLogger(__name__)


class AudioProcessor:
    """Applies professional audio processing to drum samples."""

    def __init__(
        self,
        target_sr: int = 44100,
        bit_depth: int = 24,
        normalize_peak_db: float = -0.3,
        noise_gate_threshold_db: float = -60.0,
        fade_in_ms: float = 1.0,
        fade_out_ms: float = 15.0,
        high_pass_freq: float = 20.0,
        transient_boost_db: float = 3.0,
    ):
        """
        Args:
            target_sr: Target sample rate for output.
            bit_depth: Output bit depth (16 or 24).
            normalize_peak_db: Peak normalization target in dB.
            noise_gate_threshold_db: Noise gate threshold in dB.
            fade_in_ms: Fade-in duration in milliseconds.
            fade_out_ms: Fade-out duration in milliseconds.
            high_pass_freq: High-pass filter cutoff frequency in Hz.
            transient_boost_db: Amount of transient enhancement in dB.
        """
        self.target_sr = target_sr
        self.bit_depth = bit_depth
        self.normalize_peak_db = normalize_peak_db
        self.noise_gate_threshold_db = noise_gate_threshold_db
        self.fade_in_ms = fade_in_ms
        self.fade_out_ms = fade_out_ms
        self.high_pass_freq = high_pass_freq
        self.transient_boost_db = transient_boost_db

    def process_hit(
        self,
        hit: dict,
        output_path: Optional[str] = None,
    ) -> dict:
        """
        Apply professional processing to a single drum hit.

        Args:
            hit: Hit dict from OnsetDetector with 'audio' and 'sr' keys.
            output_path: Optional path to save processed audio.

        Returns:
            Updated hit dict with 'processed_audio' key and optional 'output_path'.
        """
        audio = hit["audio"].copy()
        sr = hit["sr"]

        # Work in float64 for processing precision
        audio = audio.astype(np.float64)

        # Process each channel
        processed_channels = []
        for ch in range(audio.shape[0]):
            channel = audio[ch]
            channel = self._remove_dc_offset(channel)
            channel = self._apply_high_pass(channel, sr)
            channel = self._apply_noise_gate(channel, sr)
            channel = self._enhance_transient(channel, sr)
            channel = self._apply_fade_in(channel, sr)
            channel = self._apply_fade_out(channel, sr)
            processed_channels.append(channel)

        processed = np.array(processed_channels)

        # Normalize (across all channels together for stereo coherence)
        processed = self._normalize_peak(processed)

        # Resample if needed
        if sr != self.target_sr:
            processed = self._resample(processed, sr, self.target_sr)
            sr = self.target_sr

        hit["processed_audio"] = processed
        hit["processed_sr"] = sr

        # Save if output path specified
        if output_path:
            self._save_wav(processed, sr, output_path)
            hit["output_path"] = output_path

        return hit

    def process_all(
        self,
        hits: list[dict],
        output_dir: str,
        progress_callback: Optional[callable] = None,
    ) -> list[dict]:
        """
        Process all drum hits and save to output directory.

        Args:
            hits: List of hit dicts.
            output_dir: Directory to save processed samples.
            progress_callback: Optional progress callback.

        Returns:
            List of processed hit dicts with output paths.
        """
        os.makedirs(output_dir, exist_ok=True)

        if progress_callback:
            progress_callback("Processing drum samples to studio quality...")

        for i, hit in enumerate(hits):
            # Create filename from category
            category = hit.get("category", "unknown")
            cat_index = hit.get("category_index", i + 1)
            filename = f"{category}_{cat_index:02d}.wav"
            output_path = os.path.join(output_dir, filename)

            self.process_hit(hit, output_path)

            if progress_callback and (i + 1) % max(1, len(hits) // 10) == 0:
                progress_callback(
                    f"Processing samples: {i + 1}/{len(hits)}"
                )

        if progress_callback:
            progress_callback(f"All {len(hits)} samples processed.")

        return hits

    def _remove_dc_offset(self, audio: np.ndarray) -> np.ndarray:
        """Remove DC offset from audio signal."""
        return audio - np.mean(audio)

    def _apply_high_pass(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Apply a high-pass filter to remove sub-bass rumble."""
        if self.high_pass_freq <= 0 or sr <= 0:
            return audio
        nyquist = sr / 2.0
        if self.high_pass_freq >= nyquist:
            return audio

        normalized_freq = self.high_pass_freq / nyquist
        b, a = scipy_signal.butter(4, normalized_freq, btype="highpass")
        # Use filtfilt for zero-phase filtering (preserves transients)
        try:
            filtered = scipy_signal.filtfilt(b, a, audio)
            return filtered
        except ValueError:
            return audio

    def _apply_noise_gate(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Apply a noise gate to remove low-level noise."""
        threshold_linear = 10 ** (self.noise_gate_threshold_db / 20.0)

        # Compute envelope using RMS with short window
        window_samples = int(0.005 * sr)  # 5ms window
        if window_samples < 1:
            return audio

        envelope = np.zeros_like(audio)
        for i in range(len(audio)):
            start = max(0, i - window_samples // 2)
            end = min(len(audio), i + window_samples // 2)
            envelope[i] = np.sqrt(np.mean(audio[start:end] ** 2))

        # Create gate mask with smooth transitions
        gate_mask = np.ones_like(audio)
        attack_samples = int(0.001 * sr)  # 1ms attack
        release_samples = int(0.010 * sr)  # 10ms release

        is_open = envelope > threshold_linear

        # Find gate open/close transitions and smooth
        for i in range(len(audio)):
            if not is_open[i]:
                gate_mask[i] = 0.0

        # Smooth the gate to avoid clicks
        if release_samples > 0:
            kernel_size = release_samples * 2 + 1
            kernel = np.ones(kernel_size) / kernel_size
            gate_mask = np.convolve(gate_mask, kernel, mode="same")
            gate_mask = np.clip(gate_mask, 0.0, 1.0)

        return audio * gate_mask

    def _enhance_transient(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Enhance the attack transient of the drum hit."""
        if self.transient_boost_db <= 0:
            return audio

        boost_linear = 10 ** (self.transient_boost_db / 20.0)

        # Find the peak (transient)
        peak_idx = np.argmax(np.abs(audio))

        # Create an envelope that boosts the first few ms around the peak
        attack_duration = int(0.005 * sr)  # 5ms
        sustain_duration = int(0.010 * sr)  # 10ms

        envelope = np.ones_like(audio)

        # Boost region around peak
        boost_start = max(0, peak_idx - attack_duration // 2)
        boost_end = min(len(audio), peak_idx + sustain_duration)

        # Create smooth boost curve
        boost_len = boost_end - boost_start
        if boost_len > 0:
            # Rising part
            rise_len = min(peak_idx - boost_start, boost_len)
            if rise_len > 0:
                envelope[boost_start : boost_start + rise_len] = np.linspace(
                    1.0, boost_linear, rise_len
                )

            # Peak
            envelope[peak_idx] = boost_linear

            # Falling part
            fall_start = peak_idx + 1
            fall_len = boost_end - fall_start
            if fall_len > 0:
                envelope[fall_start:boost_end] = np.linspace(
                    boost_linear, 1.0, fall_len
                )

        return audio * envelope

    def _apply_fade_in(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Apply a smooth fade-in to prevent clicks."""
        fade_samples = int(self.fade_in_ms * sr / 1000.0)
        if fade_samples <= 0 or fade_samples >= len(audio):
            return audio

        fade_curve = np.linspace(0.0, 1.0, fade_samples) ** 2  # Quadratic curve
        audio[:fade_samples] *= fade_curve
        return audio

    def _apply_fade_out(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Apply a smooth fade-out to prevent clicks."""
        fade_samples = int(self.fade_out_ms * sr / 1000.0)
        if fade_samples <= 0 or fade_samples >= len(audio):
            return audio

        fade_curve = np.linspace(1.0, 0.0, fade_samples) ** 2  # Quadratic curve
        audio[-fade_samples:] *= fade_curve
        return audio

    def _normalize_peak(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio to target peak level."""
        peak = np.max(np.abs(audio))
        if peak == 0:
            return audio

        target_linear = 10 ** (self.normalize_peak_db / 20.0)
        gain = target_linear / peak
        return audio * gain

    def _resample(
        self, audio: np.ndarray, original_sr: int, target_sr: int
    ) -> np.ndarray:
        """Resample audio to target sample rate using high-quality resampling."""
        if original_sr == target_sr:
            return audio

        ratio = target_sr / original_sr
        resampled_channels = []
        for ch in range(audio.shape[0]):
            new_length = int(len(audio[ch]) * ratio)
            resampled = scipy_signal.resample(audio[ch], new_length)
            resampled_channels.append(resampled)

        return np.array(resampled_channels)

    def _save_wav(self, audio: np.ndarray, sr: int, output_path: str):
        """Save audio as WAV file with specified bit depth."""
        # Transpose to (samples, channels) for soundfile
        audio_out = audio.T

        # Clip to prevent overflow
        audio_out = np.clip(audio_out, -1.0, 1.0)

        if self.bit_depth == 24:
            subtype = "PCM_24"
        elif self.bit_depth == 16:
            subtype = "PCM_16"
        else:
            subtype = "PCM_24"

        sf.write(output_path, audio_out, sr, subtype=subtype)
        logger.info(f"Saved: {output_path} ({sr}Hz, {self.bit_depth}-bit)")
