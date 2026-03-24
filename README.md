# Drum Sample Extractor

Extract professional studio-quality drum samples from any audio track. Uses AI-powered source separation to isolate drums, then intelligently detects and classifies individual hits for use with electronic drum kits.

## Features

- **AI Drum Isolation** — Uses Meta's Demucs deep learning model to separate drums from full mixes
- **Smart Hit Detection** — Librosa-based onset detection with adaptive thresholding finds individual drum hits
- **Automatic Classification** — Spectral analysis classifies hits as kick, snare, hi-hat, tom, crash, ride, etc.
- **Studio-Quality Processing** — Noise gating, transient shaping, normalization, DC offset removal, high-pass filtering, fade in/out
- **E-Drum Ready** — Export as 44.1kHz/48kHz/96kHz, 16-bit or 24-bit WAV samples
- **Brand Naming Schemes** — File naming presets for Roland, Yamaha, Alesis, and generic e-drum modules
- **Desktop GUI** — Modern dark-themed interface with waveform visualization and sample preview
- **CLI Mode** — Headless batch processing for automation
- **ZIP Export** — One-click export of complete drum kits

## Installation

### Requirements

- Python 3.10 or later
- ~500MB disk space (for AI model on first run)

### Install from source

```bash
git clone <repo-url>
cd drum-extractor
pip install -r requirements.txt
```

### Build standalone executable

```bash
pip install pyinstaller
pyinstaller build.spec
```

The executable will be in `dist/DrumSampleExtractor/`.

## Usage

### GUI Mode (default)

```bash
python main.py
```

1. Click **Load Audio** to select any audio file (WAV, MP3, FLAC, OGG, AAC, M4A, AIFF)
2. Adjust settings:
   - Toggle "Input is already a drum track" if your file contains only drums
   - Set sensitivity (higher = more hits detected)
   - Choose bit depth, sample rate, and naming scheme
3. Click **Extract Samples** to run the AI pipeline
4. Preview samples in the list — click ▶ to audition
5. Click **Export Kit** to save samples and ZIP to your chosen folder

### CLI Mode

```bash
# Basic extraction
python main.py --cli path/to/song.mp3

# Full options
python main.py --cli song.mp3 \
  --output ./my_kit \
  --kit-name "MyDrumKit" \
  --sensitivity 0.6 \
  --sample-rate 48000 \
  --bit-depth 24 \
  --naming-scheme roland \
  --skip-separation  # if input is already drums
```

### CLI Options

| Flag | Description | Default |
|------|-------------|---------|
| `--cli FILE` | Run headless on FILE | (launches GUI) |
| `-o, --output DIR` | Output directory | `./drum_samples_output` |
| `--kit-name NAME` | Kit folder/archive name | `<filename>_Kit` |
| `--sensitivity N` | Detection sensitivity (0.1–1.0) | `0.5` |
| `--sample-rate N` | Output sample rate (44100/48000/96000) | `44100` |
| `--bit-depth N` | Output bit depth (16/24) | `24` |
| `--naming-scheme` | `default`, `roland`, `yamaha`, `alesis` | `default` |
| `--skip-separation` | Skip AI separation (input = drums only) | off |
| `--no-zip` | Don't create ZIP archive | off |
| `-v, --verbose` | Verbose logging | off |

## Processing Pipeline

1. **Source Separation** — Demucs isolates the drum stem from the full mix
2. **Onset Detection** — Spectral flux analysis finds each individual drum hit
3. **Classification** — Spectral features (centroid, bandwidth, ZCR, MFCCs, energy ratios) classify each hit
4. **Audio Processing** — Each sample is processed:
   - DC offset removal
   - High-pass filter (20Hz) to remove sub-bass rumble
   - Noise gate (-60dB threshold) to clean up bleed
   - Transient enhancement for punchy attacks
   - Smooth fade-in (1ms) and fade-out (15ms) to prevent clicks
   - Peak normalization to -0.3dB
5. **Export** — Samples saved as broadcast-quality WAV files

## Output Format

Samples are exported as:
- **Format:** WAV (uncompressed)
- **Sample Rate:** 44.1kHz, 48kHz, or 96kHz
- **Bit Depth:** 16-bit or 24-bit PCM
- **Channels:** Stereo (preserves original stereo field)

These are directly compatible with most electronic drum modules from Roland, Yamaha, Alesis, and others.

## Project Structure

```
drum-extractor/
├── main.py                          # Entry point (GUI + CLI)
├── requirements.txt                 # Python dependencies
├── setup.py                         # Package setup
├── build.spec                       # PyInstaller build config
├── drum_extractor/
│   ├── __init__.py
│   ├── processing/
│   │   ├── separator.py             # Demucs drum isolation
│   │   ├── onset_detector.py        # Hit detection
│   │   ├── classifier.py            # Drum type classification
│   │   ├── audio_processor.py       # Studio audio processing
│   │   ├── exporter.py              # Sample export & ZIP
│   │   └── pipeline.py              # Orchestration
│   └── gui/
│       ├── app.py                   # Main application window
│       ├── waveform_view.py         # Waveform visualization
│       └── sample_list.py           # Sample list & preview
└── README.md
```

## License

All rights reserved. This software is proprietary and available for purchase.
