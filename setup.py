"""Setup script for Drum Sample Extractor."""

from setuptools import setup, find_packages

setup(
    name="drum-sample-extractor",
    version="1.0.0",
    description="Extract professional studio-quality drum samples from any audio track",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="Drum Sample Extractor",
    python_requires=">=3.10",
    packages=find_packages(),
    install_requires=[
        "demucs>=4.0.0",
        "librosa>=0.10.0",
        "soundfile>=0.12.0",
        "scipy>=1.11.0",
        "numpy>=1.24.0",
        "customtkinter>=5.2.0",
        "matplotlib>=3.7.0",
        "Pillow>=10.0.0",
        "pygame>=2.5.0",
    ],
    extras_require={
        "build": ["pyinstaller>=6.0.0"],
    },
    entry_points={
        "console_scripts": [
            "drum-extractor=main:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Other Audience",
        "Topic :: Multimedia :: Sound/Audio :: Analysis",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: OS Independent",
    ],
)
