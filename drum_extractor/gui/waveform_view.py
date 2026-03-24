"""
Waveform visualization widget using matplotlib embedded in CustomTkinter.
Displays the audio waveform with colored markers for detected drum hits.
"""

import logging
from typing import Optional

import customtkinter as ctk
import numpy as np

logger = logging.getLogger(__name__)

# Colors for different drum categories
CATEGORY_COLORS = {
    "kick": "#FF4444",
    "snare": "#44AAFF",
    "hihat_closed": "#FFAA00",
    "hihat_open": "#FFCC44",
    "tom_high": "#AA44FF",
    "tom_mid": "#8844CC",
    "tom_low": "#6644AA",
    "crash": "#44FF44",
    "ride": "#44FFAA",
    "percussion": "#FF44AA",
}


class WaveformView(ctk.CTkFrame):
    """Widget that displays an audio waveform with hit markers."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)

        self._audio_data = None
        self._sr = None
        self._hits: list[dict] = []
        self._canvas = None

        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self._build_canvas()

    def _build_canvas(self):
        """Create the matplotlib canvas for waveform display."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure

            self._fig = Figure(figsize=(8, 3), dpi=100, facecolor="#2b2b2b")
            self._ax = self._fig.add_subplot(111)
            self._style_axes()

            self._canvas = FigureCanvasTkAgg(self._fig, master=self)
            self._canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
            self._canvas.draw()

            self._has_matplotlib = True
        except ImportError:
            self._has_matplotlib = False
            placeholder = ctk.CTkLabel(
                self,
                text="Waveform display requires matplotlib.\nInstall with: pip install matplotlib",
                font=ctk.CTkFont(size=13),
                text_color="gray",
            )
            placeholder.grid(row=0, column=0, sticky="nsew", padx=20, pady=20)

    def _style_axes(self):
        """Apply dark theme styling to matplotlib axes."""
        self._ax.set_facecolor("#1e1e1e")
        self._ax.tick_params(colors="gray", labelsize=8)
        self._ax.spines["bottom"].set_color("#555555")
        self._ax.spines["top"].set_visible(False)
        self._ax.spines["right"].set_visible(False)
        self._ax.spines["left"].set_color("#555555")
        self._ax.set_ylabel("Amplitude", color="gray", fontsize=9)
        self._ax.set_xlabel("Time (s)", color="gray", fontsize=9)

    def load_audio(self, audio_path: str):
        """Load and display audio waveform from file."""
        if not self._has_matplotlib:
            return

        try:
            import librosa

            # Load audio for display (downsample for performance)
            y, sr = librosa.load(audio_path, sr=None, mono=True)
            self._audio_data = y
            self._sr = sr
            self._hits = []

            self._draw_waveform()

        except Exception as e:
            logger.error(f"Failed to load audio for waveform: {e}")

    def _draw_waveform(self):
        """Render the waveform on the matplotlib canvas."""
        if not self._has_matplotlib or self._audio_data is None:
            return

        self._ax.clear()
        self._style_axes()

        y = self._audio_data
        sr = self._sr
        duration = len(y) / sr

        # Downsample for display if very long
        max_points = 50000
        if len(y) > max_points:
            step = len(y) // max_points
            y_display = y[::step]
            t = np.linspace(0, duration, len(y_display))
        else:
            y_display = y
            t = np.linspace(0, duration, len(y_display))

        # Draw waveform
        self._ax.plot(t, y_display, color="#4a9eff", linewidth=0.5, alpha=0.8)
        self._ax.fill_between(t, y_display, alpha=0.15, color="#4a9eff")

        # Draw hit markers
        for hit in self._hits:
            start_time = hit.get("start_time", 0)
            end_time = hit.get("end_time", 0)
            category = hit.get("category", "unknown")
            color = CATEGORY_COLORS.get(category, "#888888")

            self._ax.axvspan(
                start_time, end_time, alpha=0.2, color=color, linewidth=0
            )
            self._ax.axvline(
                x=start_time, color=color, linewidth=1, alpha=0.7
            )

        self._ax.set_xlim(0, duration)
        y_max = np.max(np.abs(y_display)) * 1.1 if len(y_display) > 0 else 1.0
        self._ax.set_ylim(-y_max, y_max)

        self._fig.tight_layout(pad=0.5)
        self._canvas.draw()

    def set_hit_markers(self, hits: list[dict]):
        """Add hit markers to the waveform display."""
        self._hits = hits
        self._draw_waveform()

    def clear(self):
        """Clear the waveform display."""
        self._audio_data = None
        self._sr = None
        self._hits = []
        if self._has_matplotlib:
            self._ax.clear()
            self._style_axes()
            self._canvas.draw()
