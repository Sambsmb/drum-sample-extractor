"""
Main desktop GUI application for Drum Sample Extractor.
Built with CustomTkinter for a modern, professional look.
"""

import logging
import os
import platform
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Optional

import customtkinter as ctk
import numpy as np

from drum_extractor.gui.waveform_view import WaveformView
from drum_extractor.gui.sample_list import SampleListView
from drum_extractor.processing.pipeline import ExtractionPipeline
from drum_extractor.processing.exporter import SampleExporter

logger = logging.getLogger(__name__)

# App theme
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

SUPPORTED_FORMATS = [
    ("Audio Files", "*.wav *.mp3 *.flac *.ogg *.aac *.m4a *.wma *.aiff *.aif"),
    ("WAV Files", "*.wav"),
    ("MP3 Files", "*.mp3"),
    ("FLAC Files", "*.flac"),
    ("All Files", "*.*"),
]


class DrumExtractorApp(ctk.CTk):
    """Main application window."""

    def __init__(self):
        super().__init__()

        self.title("Drum Sample Extractor")
        self.geometry("1200x800")
        self.minsize(900, 600)

        # State
        self._audio_path: Optional[str] = None
        self._hits: list[dict] = []
        self._processing = False
        self._pipeline: Optional[ExtractionPipeline] = None
        self._output_dir: Optional[str] = None
        self._playback_process = None

        # Build UI
        self._build_ui()

    def _build_ui(self):
        """Construct the main UI layout."""
        # Configure grid
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        # --- Top bar ---
        self._build_top_bar()

        # --- Settings panel ---
        self._build_settings_panel()

        # --- Main content area ---
        self._build_content_area()

        # --- Status bar ---
        self._build_status_bar()

    def _build_top_bar(self):
        """Build the top toolbar with file controls."""
        top_frame = ctk.CTkFrame(self, height=60, corner_radius=0)
        top_frame.grid(row=0, column=0, sticky="ew", padx=0, pady=0)
        top_frame.grid_columnconfigure(2, weight=1)

        # App title
        title_label = ctk.CTkLabel(
            top_frame,
            text="🥁 Drum Sample Extractor",
            font=ctk.CTkFont(size=20, weight="bold"),
        )
        title_label.grid(row=0, column=0, padx=20, pady=15)

        # Load button
        self._load_btn = ctk.CTkButton(
            top_frame,
            text="📂 Load Audio",
            command=self._on_load_audio,
            width=140,
            height=36,
            font=ctk.CTkFont(size=14),
        )
        self._load_btn.grid(row=0, column=1, padx=10, pady=15)

        # File name display
        self._file_label = ctk.CTkLabel(
            top_frame,
            text="No file loaded",
            font=ctk.CTkFont(size=13),
            text_color="gray",
        )
        self._file_label.grid(row=0, column=2, padx=10, pady=15, sticky="w")

        # Extract button
        self._extract_btn = ctk.CTkButton(
            top_frame,
            text="⚡ Extract Samples",
            command=self._on_extract,
            width=180,
            height=36,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#28a745",
            hover_color="#218838",
            state="disabled",
        )
        self._extract_btn.grid(row=0, column=3, padx=10, pady=15)

        # Export button
        self._export_btn = ctk.CTkButton(
            top_frame,
            text="💾 Export Kit",
            command=self._on_export,
            width=140,
            height=36,
            font=ctk.CTkFont(size=14),
            state="disabled",
        )
        self._export_btn.grid(row=0, column=4, padx=(10, 20), pady=15)

    def _build_settings_panel(self):
        """Build the collapsible settings panel."""
        settings_frame = ctk.CTkFrame(self, corner_radius=8)
        settings_frame.grid(row=1, column=0, sticky="ew", padx=10, pady=(5, 0))
        settings_frame.grid_columnconfigure((0, 1, 2, 3, 4, 5), weight=1)

        # Skip separation toggle
        self._skip_sep_var = ctk.BooleanVar(value=False)
        skip_sep_check = ctk.CTkCheckBox(
            settings_frame,
            text="Input is already a drum track (skip AI separation)",
            variable=self._skip_sep_var,
            font=ctk.CTkFont(size=12),
        )
        skip_sep_check.grid(row=0, column=0, columnspan=2, padx=15, pady=10, sticky="w")

        # Sensitivity slider
        sens_label = ctk.CTkLabel(
            settings_frame, text="Sensitivity:", font=ctk.CTkFont(size=12)
        )
        sens_label.grid(row=0, column=2, padx=(15, 5), pady=10, sticky="e")
        self._sensitivity_slider = ctk.CTkSlider(
            settings_frame, from_=0.1, to=1.0, number_of_steps=18
        )
        self._sensitivity_slider.set(0.5)
        self._sensitivity_slider.grid(row=0, column=3, padx=5, pady=10, sticky="ew")

        # Bit depth
        depth_label = ctk.CTkLabel(
            settings_frame, text="Bit Depth:", font=ctk.CTkFont(size=12)
        )
        depth_label.grid(row=0, column=4, padx=(15, 5), pady=10, sticky="e")
        self._bit_depth_var = ctk.StringVar(value="24-bit")
        bit_depth_menu = ctk.CTkOptionMenu(
            settings_frame,
            variable=self._bit_depth_var,
            values=["16-bit", "24-bit"],
            width=100,
        )
        bit_depth_menu.grid(row=0, column=5, padx=(5, 15), pady=10, sticky="w")

        # Row 2: More settings
        # Sample rate
        sr_label = ctk.CTkLabel(
            settings_frame, text="Sample Rate:", font=ctk.CTkFont(size=12)
        )
        sr_label.grid(row=1, column=0, padx=(15, 5), pady=(0, 10), sticky="e")
        self._sr_var = ctk.StringVar(value="44100 Hz")
        sr_menu = ctk.CTkOptionMenu(
            settings_frame,
            variable=self._sr_var,
            values=["44100 Hz", "48000 Hz", "96000 Hz"],
            width=120,
        )
        sr_menu.grid(row=1, column=1, padx=(5, 15), pady=(0, 10), sticky="w")

        # Naming scheme
        scheme_label = ctk.CTkLabel(
            settings_frame, text="Naming Scheme:", font=ctk.CTkFont(size=12)
        )
        scheme_label.grid(row=1, column=2, padx=(15, 5), pady=(0, 10), sticky="e")
        self._scheme_var = ctk.StringVar(value="default")
        scheme_menu = ctk.CTkOptionMenu(
            settings_frame,
            variable=self._scheme_var,
            values=SampleExporter.get_available_schemes(),
            width=120,
        )
        scheme_menu.grid(row=1, column=3, padx=(5, 15), pady=(0, 10), sticky="w")

        # Transient boost
        trans_label = ctk.CTkLabel(
            settings_frame, text="Transient Boost:", font=ctk.CTkFont(size=12)
        )
        trans_label.grid(row=1, column=4, padx=(15, 5), pady=(0, 10), sticky="e")
        self._transient_slider = ctk.CTkSlider(
            settings_frame, from_=0.0, to=6.0, number_of_steps=12
        )
        self._transient_slider.set(3.0)
        self._transient_slider.grid(row=1, column=5, padx=(5, 15), pady=(0, 10), sticky="ew")

    def _build_content_area(self):
        """Build the main content area with waveform and sample list."""
        content_frame = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        content_frame.grid(row=2, column=0, sticky="nsew", padx=10, pady=5)
        content_frame.grid_columnconfigure(0, weight=3)
        content_frame.grid_columnconfigure(1, weight=2)
        content_frame.grid_rowconfigure(0, weight=1)

        # Left: Waveform view
        waveform_frame = ctk.CTkFrame(content_frame, corner_radius=8)
        waveform_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5), pady=0)
        waveform_frame.grid_rowconfigure(1, weight=1)
        waveform_frame.grid_columnconfigure(0, weight=1)

        wf_label = ctk.CTkLabel(
            waveform_frame,
            text="Waveform",
            font=ctk.CTkFont(size=14, weight="bold"),
        )
        wf_label.grid(row=0, column=0, padx=10, pady=(10, 0), sticky="w")

        self._waveform_view = WaveformView(waveform_frame)
        self._waveform_view.grid(row=1, column=0, sticky="nsew", padx=10, pady=10)

        # Right: Sample list
        sample_frame = ctk.CTkFrame(content_frame, corner_radius=8)
        sample_frame.grid(row=0, column=1, sticky="nsew", padx=(5, 0), pady=0)
        sample_frame.grid_rowconfigure(1, weight=1)
        sample_frame.grid_columnconfigure(0, weight=1)

        sl_label = ctk.CTkLabel(
            sample_frame,
            text="Extracted Samples",
            font=ctk.CTkFont(size=14, weight="bold"),
        )
        sl_label.grid(row=0, column=0, padx=10, pady=(10, 0), sticky="w")

        self._sample_list = SampleListView(sample_frame, on_play=self._on_play_sample)
        self._sample_list.grid(row=1, column=0, sticky="nsew", padx=10, pady=10)

    def _build_status_bar(self):
        """Build the bottom status bar."""
        status_frame = ctk.CTkFrame(self, height=35, corner_radius=0)
        status_frame.grid(row=3, column=0, sticky="ew", padx=0, pady=0)
        status_frame.grid_columnconfigure(0, weight=1)

        self._status_label = ctk.CTkLabel(
            status_frame,
            text="Ready. Load an audio file to begin.",
            font=ctk.CTkFont(size=12),
            text_color="gray",
        )
        self._status_label.grid(row=0, column=0, padx=15, pady=5, sticky="w")

        self._progress_bar = ctk.CTkProgressBar(status_frame, width=300)
        self._progress_bar.grid(row=0, column=1, padx=15, pady=5, sticky="e")
        self._progress_bar.set(0)

    # --- Actions ---

    def _on_load_audio(self):
        """Handle loading an audio file."""
        filepath = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=SUPPORTED_FORMATS,
        )
        if not filepath:
            return

        self._audio_path = filepath
        filename = os.path.basename(filepath)
        self._file_label.configure(text=filename, text_color="white")
        self._extract_btn.configure(state="normal")
        self._set_status(f"Loaded: {filename}")

        # Show waveform
        self._waveform_view.load_audio(filepath)

    def _on_extract(self):
        """Start the extraction pipeline in a background thread."""
        if self._processing or not self._audio_path:
            return

        self._processing = True
        self._extract_btn.configure(state="disabled", text="Processing...")
        self._export_btn.configure(state="disabled")
        self._load_btn.configure(state="disabled")
        self._progress_bar.set(0)

        # Create output dir
        self._output_dir = tempfile.mkdtemp(prefix="drum_kit_")

        # Get settings
        bit_depth = 24 if "24" in self._bit_depth_var.get() else 16
        sr_text = self._sr_var.get()
        target_sr = int(sr_text.split()[0])

        self._pipeline = ExtractionPipeline(
            device="cpu",
            sensitivity=self._sensitivity_slider.get(),
            target_sr=target_sr,
            bit_depth=bit_depth,
            naming_scheme=self._scheme_var.get(),
            transient_boost_db=self._transient_slider.get(),
            skip_separation=self._skip_sep_var.get(),
        )

        # Run in background thread
        thread = threading.Thread(target=self._run_pipeline, daemon=True)
        thread.start()

    def _run_pipeline(self):
        """Run the extraction pipeline (called from background thread)."""
        try:
            kit_name = Path(self._audio_path).stem + "_Kit"

            result = self._pipeline.run(
                audio_path=self._audio_path,
                output_dir=self._output_dir,
                kit_name=kit_name,
                export_zip=False,
                progress_callback=self._on_progress,
            )

            self._hits = result.get("hits", [])

            # Update UI on main thread
            self.after(0, self._on_extraction_complete)

        except Exception as e:
            logger.exception("Pipeline failed")
            self.after(0, lambda: self._on_extraction_error(str(e)))

    def _on_progress(self, message: str):
        """Handle progress updates from the pipeline (called from bg thread)."""
        self.after(0, lambda: self._set_status(message))

        # Rough progress estimation based on step keywords
        if "Step 1" in message:
            self.after(0, lambda: self._progress_bar.set(0.1))
        elif "Step 2" in message:
            self.after(0, lambda: self._progress_bar.set(0.3))
        elif "Step 3" in message:
            self.after(0, lambda: self._progress_bar.set(0.5))
        elif "Step 4" in message:
            self.after(0, lambda: self._progress_bar.set(0.7))
        elif "Step 5" in message:
            self.after(0, lambda: self._progress_bar.set(0.85))
        elif "Done!" in message:
            self.after(0, lambda: self._progress_bar.set(1.0))

    def _on_extraction_complete(self):
        """Handle successful extraction completion."""
        self._processing = False
        self._extract_btn.configure(state="normal", text="⚡ Extract Samples")
        self._export_btn.configure(state="normal")
        self._load_btn.configure(state="normal")
        self._progress_bar.set(1.0)

        # Populate sample list
        self._sample_list.set_samples(self._hits)

        # Update waveform with hit markers
        self._waveform_view.set_hit_markers(self._hits)

        count = len(self._hits)
        self._set_status(
            f"Extraction complete: {count} samples extracted. "
            f"Click 'Export Kit' to save."
        )

    def _on_extraction_error(self, error_msg: str):
        """Handle extraction failure."""
        self._processing = False
        self._extract_btn.configure(state="normal", text="⚡ Extract Samples")
        self._load_btn.configure(state="normal")
        self._progress_bar.set(0)
        self._set_status(f"Error: {error_msg}")
        messagebox.showerror("Extraction Failed", f"An error occurred:\n\n{error_msg}")

    def _on_export(self):
        """Export the extracted samples to a user-chosen directory."""
        if not self._hits:
            return

        export_dir = filedialog.askdirectory(title="Choose Export Directory")
        if not export_dir:
            return

        kit_name = Path(self._audio_path).stem + "_Kit"

        from drum_extractor.processing.exporter import SampleExporter

        bit_depth = 24 if "24" in self._bit_depth_var.get() else 16
        sr_text = self._sr_var.get()
        target_sr = int(sr_text.split()[0])

        exporter = SampleExporter(
            sample_rate=target_sr,
            bit_depth=bit_depth,
            naming_scheme=self._scheme_var.get(),
        )

        try:
            # Export both individual files and ZIP
            kit_dir = exporter.export_samples(
                self._hits, export_dir, kit_name,
                progress_callback=lambda msg: self._set_status(msg),
            )
            zip_path = exporter.export_zip(
                self._hits, export_dir, kit_name,
                progress_callback=lambda msg: self._set_status(msg),
            )

            self._set_status(f"Exported to: {kit_dir}")
            messagebox.showinfo(
                "Export Complete",
                f"Drum kit exported successfully!\n\n"
                f"Samples: {kit_dir}\n"
                f"ZIP: {zip_path}\n\n"
                f"{len(self._hits)} samples exported as "
                f"{target_sr}Hz / {bit_depth}-bit WAV",
            )

            # Open the folder
            self._open_folder(kit_dir)

        except Exception as e:
            logger.exception("Export failed")
            messagebox.showerror("Export Failed", str(e))

    def _on_play_sample(self, hit: dict):
        """Play a sample using the system audio."""
        filepath = hit.get("exported_path") or hit.get("output_path")
        if not filepath or not os.path.exists(filepath):
            # Save to temp file for playback
            audio = hit.get("processed_audio", hit.get("audio"))
            sr = hit.get("processed_sr", hit.get("sr", 44100))
            if audio is None:
                return

            import soundfile as sf

            filepath = tempfile.mktemp(suffix=".wav")
            audio_out = audio.T if audio.ndim > 1 else audio
            sf.write(filepath, audio_out, sr, subtype="PCM_16")

        try:
            import pygame

            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2)

            pygame.mixer.music.load(filepath)
            pygame.mixer.music.play()
        except Exception as e:
            logger.warning(f"Pygame playback failed: {e}, trying system player")
            self._play_with_system(filepath)

    def _play_with_system(self, filepath: str):
        """Fallback: play audio with system default player."""
        system = platform.system()
        try:
            if system == "Darwin":
                subprocess.Popen(["afplay", filepath])
            elif system == "Windows":
                os.startfile(filepath)
            else:
                subprocess.Popen(["aplay", filepath])
        except Exception as e:
            logger.error(f"System playback failed: {e}")

    def _open_folder(self, path: str):
        """Open a folder in the system file manager."""
        system = platform.system()
        try:
            if system == "Darwin":
                subprocess.Popen(["open", path])
            elif system == "Windows":
                os.startfile(path)
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception:
            pass

    def _set_status(self, message: str):
        """Update the status bar text."""
        self._status_label.configure(text=message)
        self.update_idletasks()
