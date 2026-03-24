"""
Main processing pipeline that orchestrates the full drum extraction workflow:
1. Source separation (isolate drums)
2. Onset detection (find individual hits)
3. Classification (identify drum type)
4. Audio processing (studio-quality enhancement)
5. Export (save as professional samples)
"""

import logging
import os
import tempfile
from typing import Optional

logger = logging.getLogger(__name__)


class ExtractionPipeline:
    """Orchestrates the complete drum sample extraction pipeline."""

    def __init__(
        self,
        device: str = "cpu",
        sensitivity: float = 0.5,
        target_sr: int = 44100,
        bit_depth: int = 24,
        naming_scheme: str = "default",
        normalize_db: float = -0.3,
        noise_gate_db: float = -60.0,
        transient_boost_db: float = 3.0,
        fade_in_ms: float = 1.0,
        fade_out_ms: float = 15.0,
        high_pass_freq: float = 20.0,
        skip_separation: bool = False,
    ):
        self.device = device
        self.sensitivity = sensitivity
        self.target_sr = target_sr
        self.bit_depth = bit_depth
        self.naming_scheme = naming_scheme
        self.normalize_db = normalize_db
        self.noise_gate_db = noise_gate_db
        self.transient_boost_db = transient_boost_db
        self.fade_in_ms = fade_in_ms
        self.fade_out_ms = fade_out_ms
        self.high_pass_freq = high_pass_freq
        self.skip_separation = skip_separation

        self._separator = None
        self._onset_detector = None
        self._classifier = None
        self._processor = None
        self._exporter = None

    def _init_components(self):
        """Initialize processing components lazily."""
        from drum_extractor.processing.separator import DrumSeparator
        from drum_extractor.processing.onset_detector import OnsetDetector
        from drum_extractor.processing.classifier import DrumClassifier
        from drum_extractor.processing.audio_processor import AudioProcessor
        from drum_extractor.processing.exporter import SampleExporter

        if not self.skip_separation:
            self._separator = DrumSeparator(device=self.device)

        self._onset_detector = OnsetDetector(sensitivity=self.sensitivity)

        self._classifier = DrumClassifier()

        self._processor = AudioProcessor(
            target_sr=self.target_sr,
            bit_depth=self.bit_depth,
            normalize_peak_db=self.normalize_db,
            noise_gate_threshold_db=self.noise_gate_db,
            transient_boost_db=self.transient_boost_db,
            fade_in_ms=self.fade_in_ms,
            fade_out_ms=self.fade_out_ms,
            high_pass_freq=self.high_pass_freq,
        )

        self._exporter = SampleExporter(
            sample_rate=self.target_sr,
            bit_depth=self.bit_depth,
            naming_scheme=self.naming_scheme,
        )

    def run(
        self,
        audio_path: str,
        output_dir: str,
        kit_name: str = "DrumKit",
        export_zip: bool = True,
        progress_callback: Optional[callable] = None,
    ) -> dict:
        """
        Run the complete extraction pipeline.

        Args:
            audio_path: Path to the input audio file.
            output_dir: Directory to save output files.
            kit_name: Name for the drum kit.
            export_zip: Whether to also create a ZIP archive.
            progress_callback: Callback for progress updates. Called with (message: str).

        Returns:
            Dict with keys:
                - 'hits': List of processed hit dicts
                - 'kit_dir': Path to the exported kit directory
                - 'zip_path': Path to ZIP archive (if export_zip=True)
                - 'drums_path': Path to the isolated drum track
        """
        self._init_components()
        result = {}

        os.makedirs(output_dir, exist_ok=True)

        # Step 1: Separate drums (or skip if input is already drums)
        if self.skip_separation:
            drums_path = audio_path
            if progress_callback:
                progress_callback("Skipping separation (input is already a drum track).")
        else:
            if progress_callback:
                progress_callback("Step 1/5: Separating drums from mix...")
            temp_dir = tempfile.mkdtemp(prefix="drum_sep_")
            drums_path = self._separator.separate(
                audio_path, temp_dir, progress_callback
            )

        result["drums_path"] = drums_path

        # Step 2: Detect onsets
        if progress_callback:
            progress_callback("Step 2/5: Detecting individual drum hits...")
        hits = self._onset_detector.detect_onsets(drums_path, progress_callback)

        if not hits:
            if progress_callback:
                progress_callback("No drum hits detected. Try adjusting sensitivity.")
            result["hits"] = []
            return result

        # Step 3: Classify hits
        if progress_callback:
            progress_callback(f"Step 3/5: Classifying {len(hits)} drum hits...")
        hits = self._classifier.classify(hits, progress_callback)

        # Step 4: Process audio
        if progress_callback:
            progress_callback("Step 4/5: Applying professional audio processing...")
        hits = self._processor.process_all(hits, output_dir, progress_callback)

        # Step 5: Export
        if progress_callback:
            progress_callback("Step 5/5: Exporting samples...")
        kit_dir = self._exporter.export_samples(
            hits, output_dir, kit_name, progress_callback
        )
        result["kit_dir"] = kit_dir
        result["hits"] = hits

        if export_zip:
            zip_path = self._exporter.export_zip(
                hits, output_dir, kit_name, progress_callback
            )
            result["zip_path"] = zip_path

        if progress_callback:
            progress_callback(
                f"Done! Extracted {len(hits)} samples to {kit_dir}"
            )

        return result

    def cleanup(self):
        """Release resources."""
        if self._separator:
            self._separator.cleanup()
