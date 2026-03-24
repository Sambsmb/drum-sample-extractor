"""
Sample list view widget for displaying and previewing extracted drum samples.
Shows each sample with its category, confidence, duration, and playback controls.
"""

import logging
from typing import Callable, Optional

import customtkinter as ctk

logger = logging.getLogger(__name__)

# Category display colors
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


class SampleListView(ctk.CTkScrollableFrame):
    """Scrollable list of extracted drum samples with playback controls."""

    def __init__(self, master, on_play: Optional[Callable] = None, **kwargs):
        super().__init__(master, **kwargs)

        self._on_play = on_play
        self._sample_rows: list[ctk.CTkFrame] = []
        self._hits: list[dict] = []

        # Header
        self._empty_label = ctk.CTkLabel(
            self,
            text="No samples extracted yet.\nLoad an audio file and click 'Extract Samples'.",
            font=ctk.CTkFont(size=13),
            text_color="gray",
            justify="center",
        )
        self._empty_label.pack(pady=40)

    def set_samples(self, hits: list[dict]):
        """Populate the list with extracted samples."""
        # Clear existing
        self._clear()
        self._hits = hits

        if not hits:
            self._empty_label = ctk.CTkLabel(
                self,
                text="No drum hits detected.\nTry adjusting the sensitivity setting.",
                font=ctk.CTkFont(size=13),
                text_color="gray",
                justify="center",
            )
            self._empty_label.pack(pady=40)
            return

        # Summary header
        categories = {}
        for h in hits:
            cat = h.get("category", "unknown")
            categories[cat] = categories.get(cat, 0) + 1

        summary_parts = [f"{count} {cat}" for cat, count in sorted(categories.items())]
        summary_text = f"{len(hits)} samples: " + ", ".join(summary_parts)

        summary_label = ctk.CTkLabel(
            self,
            text=summary_text,
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#aaaaaa",
        )
        summary_label.pack(padx=10, pady=(5, 10), anchor="w")
        self._sample_rows.append(summary_label)

        # Sample rows
        for i, hit in enumerate(hits):
            row = self._create_sample_row(hit, i)
            row.pack(fill="x", padx=5, pady=2)
            self._sample_rows.append(row)

    def _create_sample_row(self, hit: dict, index: int) -> ctk.CTkFrame:
        """Create a single sample row widget."""
        row = ctk.CTkFrame(self, corner_radius=6, height=50)
        row.grid_columnconfigure(1, weight=1)

        category = hit.get("category", "unknown")
        color = CATEGORY_COLORS.get(category, "#888888")

        # Color indicator
        color_bar = ctk.CTkFrame(row, width=6, corner_radius=3, fg_color=color)
        color_bar.grid(row=0, column=0, rowspan=2, sticky="ns", padx=(5, 8), pady=5)

        # Display name
        display_name = hit.get("display_name", f"Sample {index + 1}")
        name_label = ctk.CTkLabel(
            row,
            text=display_name,
            font=ctk.CTkFont(size=13, weight="bold"),
            anchor="w",
        )
        name_label.grid(row=0, column=1, sticky="w", padx=5, pady=(5, 0))

        # Details line
        duration_ms = hit.get("duration_ms", 0)
        confidence = hit.get("confidence", 0)
        midi_note = hit.get("midi_note", 0)
        details = (
            f"{duration_ms:.0f}ms  |  "
            f"Confidence: {confidence:.0%}  |  "
            f"MIDI: {midi_note}"
        )
        detail_label = ctk.CTkLabel(
            row,
            text=details,
            font=ctk.CTkFont(size=11),
            text_color="gray",
            anchor="w",
        )
        detail_label.grid(row=1, column=1, sticky="w", padx=5, pady=(0, 5))

        # Play button
        play_btn = ctk.CTkButton(
            row,
            text="▶",
            width=40,
            height=32,
            font=ctk.CTkFont(size=16),
            command=lambda h=hit: self._play(h),
            fg_color="#333333",
            hover_color="#555555",
        )
        play_btn.grid(row=0, column=2, rowspan=2, padx=(5, 10), pady=5)

        return row

    def _play(self, hit: dict):
        """Trigger sample playback."""
        if self._on_play:
            self._on_play(hit)

    def _clear(self):
        """Remove all sample rows."""
        for widget in self._sample_rows:
            widget.destroy()
        self._sample_rows = []

        if hasattr(self, "_empty_label") and self._empty_label.winfo_exists():
            self._empty_label.destroy()
