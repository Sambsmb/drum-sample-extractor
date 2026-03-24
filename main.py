#!/usr/bin/env python3
"""
Drum Sample Extractor - Main Entry Point

Extract professional studio-quality drum samples from any audio track.
Uses AI-powered source separation (Demucs) and intelligent onset detection
to isolate individual drum hits and export them as e-drum compatible samples.

Usage:
    python main.py              # Launch the GUI application
    python main.py --cli FILE   # Run headless extraction on FILE
"""

import argparse
import logging
import os
import sys


def setup_logging(verbose: bool = False):
    """Configure application logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def run_gui():
    """Launch the desktop GUI application."""
    from drum_extractor.gui.app import DrumExtractorApp

    app = DrumExtractorApp()
    app.mainloop()


def run_cli(args):
    """Run extraction in CLI/headless mode."""
    from drum_extractor.processing.pipeline import ExtractionPipeline

    input_path = args.input
    output_dir = args.output or os.path.join(os.getcwd(), "drum_samples_output")

    if not os.path.isfile(input_path):
        print(f"Error: File not found: {input_path}")
        sys.exit(1)

    print(f"Input:  {input_path}")
    print(f"Output: {output_dir}")
    print()

    pipeline = ExtractionPipeline(
        device="cpu",
        sensitivity=args.sensitivity,
        target_sr=args.sample_rate,
        bit_depth=args.bit_depth,
        naming_scheme=args.naming_scheme,
        skip_separation=args.skip_separation,
    )

    def progress(msg: str):
        print(f"  {msg}")

    result = pipeline.run(
        audio_path=input_path,
        output_dir=output_dir,
        kit_name=args.kit_name or os.path.splitext(os.path.basename(input_path))[0] + "_Kit",
        export_zip=not args.no_zip,
        progress_callback=progress,
    )

    hits = result.get("hits", [])
    print(f"\nExtracted {len(hits)} samples.")

    if result.get("kit_dir"):
        print(f"Samples saved to: {result['kit_dir']}")
    if result.get("zip_path"):
        print(f"ZIP archive: {result['zip_path']}")


def main():
    parser = argparse.ArgumentParser(
        prog="Drum Sample Extractor",
        description="Extract professional drum samples from audio tracks.",
    )

    parser.add_argument(
        "--cli",
        dest="input",
        metavar="FILE",
        help="Run in CLI mode on the specified audio file (no GUI).",
    )
    parser.add_argument(
        "-o", "--output",
        help="Output directory for extracted samples.",
    )
    parser.add_argument(
        "--kit-name",
        help="Name for the drum kit folder/archive.",
    )
    parser.add_argument(
        "--sensitivity",
        type=float,
        default=0.5,
        help="Hit detection sensitivity (0.1-1.0, default: 0.5).",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=44100,
        choices=[44100, 48000, 96000],
        help="Output sample rate in Hz (default: 44100).",
    )
    parser.add_argument(
        "--bit-depth",
        type=int,
        default=24,
        choices=[16, 24],
        help="Output bit depth (default: 24).",
    )
    parser.add_argument(
        "--naming-scheme",
        default="default",
        choices=["default", "roland", "yamaha", "alesis"],
        help="File naming scheme for e-drum compatibility.",
    )
    parser.add_argument(
        "--skip-separation",
        action="store_true",
        help="Skip AI drum separation (use if input is already a drum track).",
    )
    parser.add_argument(
        "--no-zip",
        action="store_true",
        help="Don't create a ZIP archive.",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging.",
    )

    args = parser.parse_args()
    setup_logging(args.verbose)

    if args.input:
        run_cli(args)
    else:
        run_gui()


if __name__ == "__main__":
    main()
