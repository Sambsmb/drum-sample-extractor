"""
Onset detection module for identifying individual drum hits in an audio track.
Uses librosa's onset detection with spectral flux and adaptive thresholding.
"""

import logging
from typing import Optional

import librosa
import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


class OnsetDetector:
    """Detects individual drum hit onsets in an audio signal."""

    def __init__(
        self,
        hop_length: int = 512,
        min_hit_duration_ms: float = 50.0,
        max_hit_duration_ms: float = 2000.0,
        pre_onset_ms: float = 5.0,
        sensitivity: float = 0.5,
    ):
        """
        Args:
            hop_length: Hop length for STFT analysis.
            min_hit_duration_ms: Minimum duration of a drum hit in milliseconds.
            max_hit_duration_ms: Maximum duration of a drum hit in milliseconds.
            pre_onset_ms: Amount of audio to include before the onset.
            sensitivity: Detection sensitivity (0.0 = less sensitive, 1.0 = most sensitive).
        """
        self.hop_length = hop_length
        self.min_hit_duration_ms = min_hit_duration_ms
        self.max_hit_duration_ms = max_hit_duration_ms
        self.pre_onset_ms = pre_onset_ms
        self.sensitivity = sensitivity

    def detect_onsets(
        self,
        audio_path: str,
        progress_callback: Optional[callable] = None,
    ) -> list[dict]:
        """
        Detect drum hit onsets in an audio file.

        Args:
            audio_path: Path to the drum audio file.
            progress_callback: Optional progress callback.

        Returns:
            List of dicts with keys: 'start_sample', 'end_sample', 'start_time',
            'end_time', 'strength', 'audio' (numpy array), 'sr' (sample rate).
        """
        if progress_callback:
            progress_callback("Analyzing drum hits...")

        # Load audio as mono for analysis
        y, sr = librosa.load(audio_path, sr=None, mono=False)

        # Keep the original multi-channel for extraction
        if y.ndim == 1:
            y_original = y[np.newaxis, :]
            y_mono = y
        else:
            y_original = y
            y_mono = librosa.to_mono(y)

        # Compute onset strength envelope using multiple features for robustness
        onset_env = librosa.onset.onset_strength(
            y=y_mono,
            sr=sr,
            hop_length=self.hop_length,
            aggregate=np.median,
        )

        # Adaptive threshold based on sensitivity
        # Lower delta = more onsets detected
        delta = 0.1 + (1.0 - self.sensitivity) * 0.5

        # Detect onset frames
        onset_frames = librosa.onset.onset_detect(
            y=y_mono,
            sr=sr,
            hop_length=self.hop_length,
            onset_envelope=onset_env,
            delta=delta,
            wait=int(self.min_hit_duration_ms * sr / (1000.0 * self.hop_length)),
            pre_max=3,
            post_max=3,
            pre_avg=5,
            post_avg=5,
        )

        if len(onset_frames) == 0:
            logger.warning("No drum hits detected. Try increasing sensitivity.")
            return []

        # Convert frames to sample positions
        onset_samples = librosa.frames_to_samples(onset_frames, hop_length=self.hop_length)
        onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=self.hop_length)

        # Get onset strengths for each detection
        onset_strengths = onset_env[onset_frames]
        max_strength = onset_strengths.max() if onset_strengths.max() > 0 else 1.0
        onset_strengths = onset_strengths / max_strength

        # Extract individual hits
        pre_samples = int(self.pre_onset_ms * sr / 1000.0)
        min_samples = int(self.min_hit_duration_ms * sr / 1000.0)
        max_samples = int(self.max_hit_duration_ms * sr / 1000.0)
        total_samples = y_original.shape[-1]

        hits = []
        for i, (onset_sample, onset_time, strength) in enumerate(
            zip(onset_samples, onset_times, onset_strengths)
        ):
            # Start slightly before onset for clean attack
            start = max(0, onset_sample - pre_samples)

            # End at next onset or max duration
            if i + 1 < len(onset_samples):
                next_onset = onset_samples[i + 1]
                end = min(start + max_samples, next_onset - pre_samples)
            else:
                end = min(start + max_samples, total_samples)

            # Ensure minimum duration
            if end - start < min_samples:
                end = min(start + min_samples, total_samples)

            # Find the natural end by detecting silence
            end = self._find_natural_end(y_mono, start, end, sr)

            # Extract the hit audio (preserve original channels)
            hit_audio = y_original[:, start:end].copy()

            hits.append({
                "index": i,
                "start_sample": start,
                "end_sample": end,
                "start_time": start / sr,
                "end_time": end / sr,
                "duration_ms": (end - start) / sr * 1000.0,
                "strength": float(strength),
                "audio": hit_audio,
                "sr": sr,
            })

        if progress_callback:
            progress_callback(f"Found {len(hits)} drum hits.")

        logger.info(f"Detected {len(hits)} drum hits")
        return hits

    def _find_natural_end(
        self, y_mono: np.ndarray, start: int, max_end: int, sr: int
    ) -> int:
        """
        Find where the drum hit naturally decays to silence.
        Uses RMS energy to detect the tail end.
        """
        segment = y_mono[start:max_end]
        if len(segment) == 0:
            return max_end

        # Compute RMS in small frames
        frame_len = int(0.01 * sr)  # 10ms frames
        if frame_len == 0:
            return max_end

        n_frames = len(segment) // frame_len
        if n_frames < 2:
            return max_end

        rms_values = []
        for j in range(n_frames):
            frame = segment[j * frame_len : (j + 1) * frame_len]
            rms = np.sqrt(np.mean(frame ** 2))
            rms_values.append(rms)

        rms_values = np.array(rms_values)
        peak_rms = rms_values.max()
        if peak_rms == 0:
            return max_end

        # Find where energy drops below -40dB relative to peak
        threshold = peak_rms * 0.01  # -40dB
        silence_frames = np.where(rms_values < threshold)[0]

        # Find the first sustained silence (3+ consecutive frames below threshold)
        if len(silence_frames) > 0:
            for k in range(len(silence_frames) - 2):
                if (
                    silence_frames[k + 1] == silence_frames[k] + 1
                    and silence_frames[k + 2] == silence_frames[k] + 2
                ):
                    end_frame = silence_frames[k] + 3
                    natural_end = start + end_frame * frame_len
                    return min(natural_end, max_end)

        return max_end
