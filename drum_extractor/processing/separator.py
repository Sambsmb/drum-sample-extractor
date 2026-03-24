"""
Drum separation module using Meta's Demucs deep learning model.
Isolates drum tracks from full audio mixes with studio-quality results.
"""

import os
import tempfile
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


class DrumSeparator:
    """Separates drums from audio mixes using Demucs source separation."""

    def __init__(self, model_name: str = "htdemucs", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._separator = None

    def _load_model(self, progress_callback: Optional[callable] = None):
        """Lazy-load the Demucs model on first use."""
        if self._separator is not None:
            return

        if progress_callback:
            progress_callback("Loading Demucs AI model (first time may download ~80MB)...")

        try:
            import torch
            from demucs.api import Separator

            self._separator = Separator(
                model=self.model_name,
                device=self.device,
                shifts=1,
                overlap=0.25,
            )
            logger.info(f"Loaded Demucs model: {self.model_name} on {self.device}")
        except Exception as e:
            logger.error(f"Failed to load Demucs model: {e}")
            raise RuntimeError(
                f"Could not load the AI separation model. "
                f"Please ensure you have enough disk space and memory. Error: {e}"
            )

    def separate(
        self,
        audio_path: str,
        output_dir: Optional[str] = None,
        progress_callback: Optional[callable] = None,
    ) -> str:
        """
        Separate drums from an audio file.

        Args:
            audio_path: Path to the input audio file.
            output_dir: Directory to save the separated drum track.
                        If None, uses a temp directory.
            progress_callback: Optional callback for progress updates.

        Returns:
            Path to the separated drum audio file (WAV, 44.1kHz).
        """
        self._load_model(progress_callback)

        if output_dir is None:
            output_dir = tempfile.mkdtemp(prefix="drum_extract_")

        if progress_callback:
            progress_callback("Separating drums from mix using AI...")

        try:
            origin, separated = self._separator.separate_audio_file(audio_path)

            drums_audio = separated["drums"]

            # Convert to numpy: drums_audio is a torch.Tensor of shape (channels, samples)
            drums_np = drums_audio.cpu().numpy()

            # Ensure stereo or mono
            if drums_np.ndim == 1:
                drums_np = drums_np[np.newaxis, :]

            # Transpose to (samples, channels) for soundfile
            drums_np = drums_np.T

            # Determine sample rate from the model
            sr = self._separator.samplerate

            # Save as high-quality WAV
            output_path = os.path.join(output_dir, "drums_isolated.wav")
            sf.write(output_path, drums_np, sr, subtype="PCM_24")

            if progress_callback:
                progress_callback("Drum separation complete.")

            logger.info(f"Drums separated and saved to: {output_path}")
            return output_path

        except Exception as e:
            logger.error(f"Drum separation failed: {e}")
            raise RuntimeError(f"Failed to separate drums from audio: {e}")

    def cleanup(self):
        """Release model resources."""
        self._model = None
        self._separator = None
        import gc
        gc.collect()
