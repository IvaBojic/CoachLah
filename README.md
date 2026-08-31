# CoachLah Audio Transcription Pipeline

This repository contains a Python-based transcription and diarization pipeline for audio/video recordings. The script processes input files and generates timestamped CSV outputs with speaker labels and transcribed text.

## What this project does

- reads one audio/video file or a directory of files
- segments the recording by speaker activity
- runs speech transcription using the Whisper model
- writes structured CSV output with:
  - segment id
  - start time
  - end time
  - speaker label
  - transcription

## Usage

Run the script with an input file or folder and an output location:

```bash
python transcribe_audio_pipeline.py --input /path/to/input.mp4 --output /path/to/output_dir
```

For a single output file:

```bash
python transcribe_audio_pipeline.py --input /path/to/input.mp4 --output /path/to/output.csv
```

## Requirements

- Python 3.10+
- PyTorch
- pyannote.audio
- transformers
- pydub
- numpy

## Data availability

Data are available upon request.

Please contact:

- lkc-cadence-cvd@ntu.edu.sg
- geraldine.lim.xiuping@cadence.cris.sg

## Notes

This repository is intended for sharing the processing workflow and public-facing project information. Sensitive datasets are not included in this public release.
