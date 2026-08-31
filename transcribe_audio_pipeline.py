import argparse
import csv
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from pydub import AudioSegment
from pyannote.audio import Pipeline
from transformers import (
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperTokenizer,
    set_seed,
)

set_seed(30)


def audio_to_numpy(audio, sample_rate=16000):
    audio = audio.set_channels(1).set_frame_rate(sample_rate)
    samples = np.asarray(audio.get_array_of_samples())
    scale = {1: 128.0, 2: 32768.0, 3: 2**23, 4: 2**31}[audio.sample_width]
    if audio.sample_width == 1:
        samples = samples.astype(np.float32) - 128.0
    return samples.astype(np.float32) / scale, sample_rate


def split_audio(audio, sample_rate, max_seconds=30, search_seconds=2):
    chunk_size = int(max_seconds * sample_rate)
    frame_size = int(0.01 * sample_rate)
    search_size = int(search_seconds * sample_rate)
    chunks = []
    start = 0

    while start < len(audio):
        boundary = start + chunk_size
        if boundary >= len(audio):
            chunks.append(audio[start:])
            break

        search_start = max(start, boundary - search_size)
        region = audio[search_start:boundary]
        energies = [
            np.sqrt(np.mean(region[i:i + frame_size] ** 2))
            for i in range(0, len(region) - frame_size, frame_size)
        ]
        cut = search_start + int(np.argmin(energies)) * frame_size if energies else boundary
        cut = max(cut, start + 1)
        chunks.append(audio[start:cut])
        start = cut

    return chunks


def timecode(seconds):
    minutes, remainder = divmod(float(seconds), 60)
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours:02d}:{minutes:02d}:{remainder:06.3f}"


def initialize_models(model_name, language, task, device):
    diarization = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")
    diarization.to(device)

    tokenizer = WhisperTokenizer.from_pretrained(model_name, language=language, task=task)
    extractor = WhisperFeatureExtractor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name).to(device)
    model.eval()
    return diarization, tokenizer, extractor, model


def transcribe(audio, extractor, model, tokenizer, device):
    samples, sample_rate = audio_to_numpy(audio)
    texts = []
    for chunk in split_audio(samples, sample_rate):
        if not chunk.size:
            continue
        features = extractor(chunk, sampling_rate=sample_rate, return_tensors="pt").input_features.to(device)
        with torch.no_grad():
            ids = model.generate(features)
        texts.append(tokenizer.batch_decode(ids, skip_special_tokens=True)[0])
    return " ".join(texts).strip()


def process_file(input_file, output_file, diarization, extractor, model, tokenizer, device):
    audio = AudioSegment.from_file(input_file, format="mp4")
    result = diarization(input_file)
    diarization = getattr(result, "speaker_diarization", result)
    turns = list(diarization.itertracks(yield_label=True))
    speakers = [speaker for _, _, speaker in turns]
    selected = {speaker for speaker, _ in Counter(speakers).most_common(2)}

    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["segment_id", "start_time", "end_time", "speaker", "transcription"])
        current_speaker = None
        current_audio = None
        current_start = current_end = None
        segment_id = 0

        def write_segment():
            nonlocal segment_id
            if current_audio is None:
                return
            label = "SPEAKER_00" if current_speaker == speakers[0] else "SPEAKER_01"
            writer.writerow([
                segment_id,
                timecode(current_start),
                timecode(current_end),
                label,
                transcribe(current_audio, extractor, model, tokenizer, device),
            ])
            segment_id += 1

        for turn, _, speaker in turns:
            if speaker not in selected or turn.end - turn.start <= 1:
                continue
            start, end = float(turn.start), float(turn.end)
            segment = audio[int(start * 1000):int(end * 1000)]
            if speaker != current_speaker:
                write_segment()
                current_speaker, current_audio = speaker, segment
                current_start, current_end = start, end
            else:
                current_audio += segment
                current_end = end
        write_segment()


def resolve_input_files(input_path):
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    if input_path.is_file():
        return [input_path]
    return sorted(input_path.rglob("*.mp4"))


def resolve_output_path(input_path, output_path, input_file):
    output_path = Path(output_path)
    if output_path.suffix.lower() == ".csv" and input_path.is_file():
        return output_path
    if input_path.is_file():
        return output_path / f"{input_file.stem}.csv"
    return output_path / input_file.relative_to(input_path).parent / f"{input_file.stem}.csv"


def main():
    parser = argparse.ArgumentParser(description="Transcribe and diarize audio/video files.")
    parser.add_argument("--input", "-i", required=True, help="Input file or directory containing .mp4 files")
    parser.add_argument("--output", "-o", required=True, help="Output file or directory for generated CSV results")
    parser.add_argument("--model-name", default="ivabojic/whisper-medium-sing2eng-transcribe")
    parser.add_argument("--language", default="en")
    parser.add_argument("--task", default="transcribe")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if input_path.is_dir():
        output_path.mkdir(parents=True, exist_ok=True)
    elif output_path.suffix.lower() != ".csv":
        output_path.mkdir(parents=True, exist_ok=True)

    model_name = args.model_name
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    diarization, tokenizer, extractor, model = initialize_models(
        model_name, args.language, args.task, device
    )

    worker = int(os.getenv("GPU_INDEX", "0"))
    workers = int(os.getenv("NUM_AVAILABLE_GPUS", "1"))
    files = resolve_input_files(input_path)

    for input_file in files[worker::workers]:
        output_file = resolve_output_path(input_path, output_path, input_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        process_file(input_file, output_file, diarization, extractor, model, tokenizer, device)


if __name__ == "__main__":
    main()
