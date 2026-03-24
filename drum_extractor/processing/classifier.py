"""
Drum hit classification module.
Classifies isolated drum hits into categories (kick, snare, hi-hat, tom, cymbal, etc.)
using spectral feature analysis.
"""

import logging
from typing import Optional

import librosa
import numpy as np

logger = logging.getLogger(__name__)

# Drum categories
DRUM_CATEGORIES = [
    "kick",
    "snare",
    "hihat_closed",
    "hihat_open",
    "tom_high",
    "tom_mid",
    "tom_low",
    "crash",
    "ride",
    "percussion",
]

# MIDI note mappings for General MIDI drum map (useful for e-drum kits)
MIDI_MAP = {
    "kick": 36,
    "snare": 38,
    "hihat_closed": 42,
    "hihat_open": 46,
    "tom_high": 48,
    "tom_mid": 45,
    "tom_low": 41,
    "crash": 49,
    "ride": 51,
    "percussion": 39,
}


class DrumClassifier:
    """Classifies drum hits based on spectral characteristics."""

    def __init__(self):
        self._feature_cache = {}

    def classify(
        self,
        hits: list[dict],
        progress_callback: Optional[callable] = None,
    ) -> list[dict]:
        """
        Classify each drum hit into a category.

        Args:
            hits: List of hit dicts from OnsetDetector.
            progress_callback: Optional progress callback.

        Returns:
            The same list with added 'category', 'confidence', and 'midi_note' keys.
        """
        if progress_callback:
            progress_callback("Classifying drum hits...")

        for i, hit in enumerate(hits):
            audio = hit["audio"]
            sr = hit["sr"]

            # Use mono for classification
            if audio.ndim > 1:
                mono = np.mean(audio, axis=0)
            else:
                mono = audio

            features = self._extract_features(mono, sr)
            category, confidence = self._classify_from_features(features)

            hit["category"] = category
            hit["confidence"] = confidence
            hit["midi_note"] = MIDI_MAP.get(category, 0)
            hit["display_name"] = self._make_display_name(category, i, hits)

            if progress_callback and (i + 1) % max(1, len(hits) // 10) == 0:
                progress_callback(
                    f"Classifying hits: {i + 1}/{len(hits)}"
                )

        # Assign sequential numbers within each category
        self._assign_numbers(hits)

        if progress_callback:
            progress_callback(f"Classification complete: {len(hits)} hits classified.")

        return hits

    def _extract_features(self, mono: np.ndarray, sr: int) -> dict:
        """Extract spectral features from a mono drum hit."""
        if len(mono) < 512:
            mono = np.pad(mono, (0, 512 - len(mono)))

        features = {}

        # Spectral centroid (brightness)
        centroid = librosa.feature.spectral_centroid(y=mono, sr=sr, hop_length=256)
        features["centroid_mean"] = float(np.mean(centroid))
        features["centroid_std"] = float(np.std(centroid))

        # Spectral rolloff
        rolloff = librosa.feature.spectral_rolloff(y=mono, sr=sr, hop_length=256)
        features["rolloff_mean"] = float(np.mean(rolloff))

        # Spectral bandwidth
        bandwidth = librosa.feature.spectral_bandwidth(y=mono, sr=sr, hop_length=256)
        features["bandwidth_mean"] = float(np.mean(bandwidth))

        # Zero crossing rate (noisiness)
        zcr = librosa.feature.zero_crossing_rate(y=mono, hop_length=256)
        features["zcr_mean"] = float(np.mean(zcr))

        # RMS energy envelope
        rms = librosa.feature.rms(y=mono, hop_length=256)[0]
        features["rms_max"] = float(np.max(rms)) if len(rms) > 0 else 0.0
        if len(rms) > 1 and features["rms_max"] > 0:
            peak_idx = np.argmax(rms)
            # Decay rate: how quickly energy drops after peak
            if peak_idx < len(rms) - 1:
                tail = rms[peak_idx:]
                if len(tail) > 1:
                    decay = (tail[0] - tail[-1]) / len(tail)
                    features["decay_rate"] = float(decay)
                else:
                    features["decay_rate"] = 0.0
            else:
                features["decay_rate"] = 0.0
        else:
            features["decay_rate"] = 0.0

        # Duration in ms
        features["duration_ms"] = len(mono) / sr * 1000.0

        # Low-frequency energy ratio (kick detection)
        n_fft = min(2048, len(mono))
        S = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=256))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

        total_energy = np.sum(S ** 2) + 1e-10
        low_mask = freqs < 200
        mid_mask = (freqs >= 200) & (freqs < 2000)
        high_mask = freqs >= 2000

        features["low_energy_ratio"] = float(np.sum(S[low_mask] ** 2) / total_energy)
        features["mid_energy_ratio"] = float(np.sum(S[mid_mask] ** 2) / total_energy)
        features["high_energy_ratio"] = float(np.sum(S[high_mask] ** 2) / total_energy)

        # Spectral flatness (tonal vs noisy)
        flatness = librosa.feature.spectral_flatness(y=mono, hop_length=256)
        features["flatness_mean"] = float(np.mean(flatness))

        # MFCCs for timbral fingerprinting
        mfccs = librosa.feature.mfcc(y=mono, sr=sr, n_mfcc=13, hop_length=256)
        for j in range(13):
            features[f"mfcc_{j}"] = float(np.mean(mfccs[j]))

        return features

    def _classify_from_features(self, features: dict) -> tuple[str, float]:
        """
        Rule-based classification using spectral features.
        Returns (category, confidence) where confidence is 0.0-1.0.
        """
        scores = {cat: 0.0 for cat in DRUM_CATEGORIES}

        centroid = features["centroid_mean"]
        low_ratio = features["low_energy_ratio"]
        mid_ratio = features["mid_energy_ratio"]
        high_ratio = features["high_energy_ratio"]
        zcr = features["zcr_mean"]
        flatness = features["flatness_mean"]
        decay_rate = features["decay_rate"]
        duration = features["duration_ms"]
        bandwidth = features["bandwidth_mean"]

        # --- Kick drum ---
        # Low frequency dominant, low centroid, fast decay
        if low_ratio > 0.5:
            scores["kick"] += 3.0
        if low_ratio > 0.3:
            scores["kick"] += 1.5
        if centroid < 1000:
            scores["kick"] += 2.0
        elif centroid < 2000:
            scores["kick"] += 1.0
        if zcr < 0.1:
            scores["kick"] += 1.0
        if duration < 500:
            scores["kick"] += 0.5

        # --- Snare drum ---
        # Mid-frequency, noisy (high flatness/zcr), broadband
        if mid_ratio > 0.3:
            scores["snare"] += 1.5
        if flatness > 0.1:
            scores["snare"] += 1.5
        if zcr > 0.05 and zcr < 0.3:
            scores["snare"] += 1.0
        if bandwidth > 2000:
            scores["snare"] += 1.5
        if centroid > 1000 and centroid < 5000:
            scores["snare"] += 1.5
        if low_ratio > 0.1 and high_ratio > 0.1:
            scores["snare"] += 1.0  # Broadband

        # --- Closed hi-hat ---
        # High frequency, short, noisy
        if high_ratio > 0.4:
            scores["hihat_closed"] += 2.5
        if centroid > 5000:
            scores["hihat_closed"] += 2.0
        elif centroid > 3000:
            scores["hihat_closed"] += 1.0
        if duration < 150:
            scores["hihat_closed"] += 2.0
        elif duration < 300:
            scores["hihat_closed"] += 1.0
        if zcr > 0.2:
            scores["hihat_closed"] += 1.5
        if flatness > 0.2:
            scores["hihat_closed"] += 1.0

        # --- Open hi-hat ---
        # High frequency, longer than closed, noisy
        if high_ratio > 0.3:
            scores["hihat_open"] += 2.0
        if centroid > 4000:
            scores["hihat_open"] += 1.5
        if duration > 150 and duration < 800:
            scores["hihat_open"] += 1.5
        if zcr > 0.15:
            scores["hihat_open"] += 1.0
        if flatness > 0.15:
            scores["hihat_open"] += 1.0
        if decay_rate < 0.01:
            scores["hihat_open"] += 1.0  # Slower decay than closed

        # --- Toms ---
        # Mid to low frequency, tonal, moderate duration
        if centroid > 500 and centroid < 2000:
            scores["tom_mid"] += 1.5
        if centroid > 300 and centroid < 1000:
            scores["tom_low"] += 1.5
        if centroid > 1000 and centroid < 3000:
            scores["tom_high"] += 1.5

        for tom in ["tom_high", "tom_mid", "tom_low"]:
            if low_ratio > 0.15 and mid_ratio > 0.2:
                scores[tom] += 1.0
            if flatness < 0.15:
                scores[tom] += 1.0  # More tonal than noisy
            if duration > 100 and duration < 800:
                scores[tom] += 0.5

        # --- Crash cymbal ---
        # Very high frequency, long sustain, noisy
        if high_ratio > 0.3:
            scores["crash"] += 1.5
        if centroid > 3000:
            scores["crash"] += 1.0
        if duration > 500:
            scores["crash"] += 2.0
        if flatness > 0.1:
            scores["crash"] += 1.0
        if decay_rate < 0.005:
            scores["crash"] += 1.5  # Long sustain

        # --- Ride cymbal ---
        # High frequency, moderate sustain, more tonal than crash
        if high_ratio > 0.25:
            scores["ride"] += 1.5
        if centroid > 3000 and centroid < 8000:
            scores["ride"] += 1.5
        if duration > 200 and duration < 1500:
            scores["ride"] += 1.0
        if flatness > 0.05 and flatness < 0.2:
            scores["ride"] += 1.0

        # --- Percussion (catch-all) ---
        scores["percussion"] += 0.5  # Small base score

        # Find the best category
        best_category = max(scores, key=scores.get)
        best_score = scores[best_category]

        # Calculate confidence as normalized score
        total_score = sum(scores.values())
        confidence = best_score / total_score if total_score > 0 else 0.0

        return best_category, round(confidence, 3)

    def _make_display_name(self, category: str, index: int, hits: list) -> str:
        """Create a human-readable display name."""
        name_map = {
            "kick": "Kick",
            "snare": "Snare",
            "hihat_closed": "Hi-Hat (Closed)",
            "hihat_open": "Hi-Hat (Open)",
            "tom_high": "Tom (High)",
            "tom_mid": "Tom (Mid)",
            "tom_low": "Tom (Low)",
            "crash": "Crash",
            "ride": "Ride",
            "percussion": "Percussion",
        }
        return name_map.get(category, category.title())

    def _assign_numbers(self, hits: list[dict]):
        """Assign sequential numbers within each category."""
        category_counts: dict[str, int] = {}
        for hit in hits:
            cat = hit["category"]
            count = category_counts.get(cat, 0) + 1
            category_counts[cat] = count
            hit["category_index"] = count

        # Update display names with numbers if there are multiples
        for hit in hits:
            cat = hit["category"]
            if category_counts[cat] > 1:
                hit["display_name"] = f"{hit['display_name']} {hit['category_index']}"
