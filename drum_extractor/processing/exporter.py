"""
Export module for drum samples.
Exports processed samples in formats compatible with electronic drum modules:
- Individual WAV files (44.1kHz/24-bit or 48kHz/16-bit)
- ZIP archive of all samples
- Optional naming scheme for popular e-drum brands
"""

import logging
import os
import shutil
import zipfile
from typing import Optional

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

# Naming schemes for popular e-drum module brands
NAMING_SCHEMES = {
    "default": {
        "kick": "Kick",
        "snare": "Snare",
        "hihat_closed": "HiHat_Closed",
        "hihat_open": "HiHat_Open",
        "tom_high": "Tom_High",
        "tom_mid": "Tom_Mid",
        "tom_low": "Tom_Low",
        "crash": "Crash",
        "ride": "Ride",
        "percussion": "Percussion",
    },
    "roland": {
        "kick": "KCK",
        "snare": "SNR",
        "hihat_closed": "HHC",
        "hihat_open": "HHO",
        "tom_high": "TM1",
        "tom_mid": "TM2",
        "tom_low": "TM3",
        "crash": "CRS",
        "ride": "RDE",
        "percussion": "PRC",
    },
    "yamaha": {
        "kick": "BD",
        "snare": "SD",
        "hihat_closed": "HHc",
        "hihat_open": "HHo",
        "tom_high": "HT",
        "tom_mid": "MT",
        "tom_low": "LT",
        "crash": "CY1",
        "ride": "CY2",
        "percussion": "PC",
    },
    "alesis": {
        "kick": "Kick",
        "snare": "Snare",
        "hihat_closed": "HH_Closed",
        "hihat_open": "HH_Open",
        "tom_high": "Tom1",
        "tom_mid": "Tom2",
        "tom_low": "Tom3",
        "crash": "Crash",
        "ride": "Ride",
        "percussion": "Perc",
    },
}


class SampleExporter:
    """Exports processed drum samples in various formats."""

    def __init__(
        self,
        sample_rate: int = 44100,
        bit_depth: int = 24,
        naming_scheme: str = "default",
    ):
        self.sample_rate = sample_rate
        self.bit_depth = bit_depth
        self.naming_scheme = naming_scheme

    def export_samples(
        self,
        hits: list[dict],
        output_dir: str,
        kit_name: str = "DrumKit",
        progress_callback: Optional[callable] = None,
    ) -> str:
        """
        Export all processed drum samples to a directory.

        Args:
            hits: List of processed hit dicts.
            output_dir: Base output directory.
            kit_name: Name for the drum kit folder.
            progress_callback: Optional progress callback.

        Returns:
            Path to the kit directory.
        """
        kit_dir = os.path.join(output_dir, kit_name)
        os.makedirs(kit_dir, exist_ok=True)

        scheme = NAMING_SCHEMES.get(self.naming_scheme, NAMING_SCHEMES["default"])

        if progress_callback:
            progress_callback(f"Exporting {len(hits)} samples...")

        exported_files = []
        for i, hit in enumerate(hits):
            category = hit.get("category", "unknown")
            cat_index = hit.get("category_index", 1)

            # Get name from scheme
            base_name = scheme.get(category, category.title())
            filename = f"{base_name}_{cat_index:02d}.wav"
            filepath = os.path.join(kit_dir, filename)

            # Use processed audio if available, otherwise use raw
            if "processed_audio" in hit:
                audio = hit["processed_audio"]
                sr = hit.get("processed_sr", self.sample_rate)
            else:
                audio = hit["audio"]
                sr = hit["sr"]

            self._write_wav(audio, sr, filepath)
            hit["exported_path"] = filepath
            exported_files.append(filepath)

            if progress_callback and (i + 1) % max(1, len(hits) // 5) == 0:
                progress_callback(f"Exporting: {i + 1}/{len(hits)}")

        if progress_callback:
            progress_callback(f"Exported {len(exported_files)} samples to {kit_dir}")

        return kit_dir

    def export_zip(
        self,
        hits: list[dict],
        output_dir: str,
        kit_name: str = "DrumKit",
        progress_callback: Optional[callable] = None,
    ) -> str:
        """
        Export all samples as a ZIP archive.

        Args:
            hits: List of processed hit dicts.
            output_dir: Output directory for the ZIP file.
            kit_name: Name for the archive.
            progress_callback: Optional progress callback.

        Returns:
            Path to the ZIP file.
        """
        # First export to a temp directory
        kit_dir = self.export_samples(hits, output_dir, kit_name, progress_callback)

        # Create ZIP
        zip_path = os.path.join(output_dir, f"{kit_name}.zip")
        if progress_callback:
            progress_callback("Creating ZIP archive...")

        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, dirs, files in os.walk(kit_dir):
                for file in sorted(files):
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, output_dir)
                    zf.write(file_path, arcname)

        if progress_callback:
            progress_callback(f"ZIP archive created: {zip_path}")

        return zip_path

    def _write_wav(self, audio: np.ndarray, sr: int, filepath: str):
        """Write audio to WAV file with proper format."""
        # Ensure correct shape for soundfile: (samples, channels)
        if audio.ndim == 1:
            audio_out = audio
        elif audio.shape[0] <= 2:  # channels first
            audio_out = audio.T
        else:
            audio_out = audio

        audio_out = np.clip(audio_out.astype(np.float64), -1.0, 1.0)

        subtype = "PCM_24" if self.bit_depth == 24 else "PCM_16"
        sf.write(filepath, audio_out, sr, subtype=subtype)

    @staticmethod
    def get_available_schemes() -> list[str]:
        """Return list of available naming schemes."""
        return list(NAMING_SCHEMES.keys())

    @staticmethod
    def get_scheme_preview(scheme_name: str) -> dict[str, str]:
        """Return the naming map for a given scheme."""
        return NAMING_SCHEMES.get(scheme_name, NAMING_SCHEMES["default"])
