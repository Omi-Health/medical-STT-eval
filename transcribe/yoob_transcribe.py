#!/usr/bin/env python3
"""
Yoob-ASR-Pro v1 transcriber (https://yoob.com), medical domain.
Whole-file requests to the public transcription API with language=en and domain=medical, the same request a
customer sends for clinical audio. No custom vocabulary, no prompts, no diarization.
"""

import os
import time
from pathlib import Path
from typing import List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from base_transcriber import BaseTranscriber, TranscriptionResult


class YoobTranscriber(BaseTranscriber):
    """Yoob-ASR-Pro v1 via the public REST API, medical domain."""

    URL = "https://tts-api.yoob.com/v1/audio/transcriptions"
    EXCLUDED_FILES = ['day1_consultation07', 'day3_consultation03']

    def __init__(self, api_key: str = None, results_dir: str = None, max_workers: int = 1):
        super().__init__("yoob-asr-pro-v1-medical", results_dir)
        self.api_key = api_key or os.getenv('YOOB_API_KEY')
        if not self.api_key:
            raise ValueError("Yoob API key required. Set YOOB_API_KEY.")
        self.max_workers = max_workers
        self.headers = {"Authorization": f"Bearer {self.api_key}"}

    def transcribe_file(self, audio_file: str) -> TranscriptionResult:
        if not Path(audio_file).exists():
            raise FileNotFoundError(f"Audio file not found: {audio_file}")
        start_time = time.time()
        for attempt in range(5):
            with open(audio_file, 'rb') as f:
                response = requests.post(
                    self.URL,
                    headers=self.headers,
                    files={"file": (Path(audio_file).name, f, "audio/wav")},
                    data={"model": "yoob-asr-pro-v1", "language": "en", "domain": "medical", "response_format": "json"},
                    timeout=1800,
                )
            if response.status_code in (429, 502, 503, 504, 524):
                time.sleep(10 * (attempt + 1))
                continue
            if response.status_code == 200 and response.headers.get("X-Yoob-Fallback"):
                # another model answered (Pro busy); ask again so every transcript is Yoob-ASR-Pro v1
                time.sleep(30)
                continue
            break
        if response.status_code != 200 or response.headers.get("X-Yoob-Fallback"):
            raise Exception(f"Transcription failed {response.status_code}: {response.text[:300]}")
        text = (response.json().get("text") or "").strip()
        duration = time.time() - start_time
        if not text:
            raise ValueError("Empty transcription result")
        return TranscriptionResult(text=text, duration=duration, model_name=self.model_name, audio_file=audio_file)

    def transcribe_batch(self, audio_files: List[str]) -> List[TranscriptionResult]:
        to_process, skipped = [], 0
        for audio_file in audio_files:
            audio_name = Path(audio_file).stem
            if any(exc in audio_name for exc in self.EXCLUDED_FILES):
                print(f"  Skipping (excluded): {Path(audio_file).name}")
                skipped += 1
                continue
            if (self.transcripts_dir / f"{audio_name}_transcript.txt").exists():
                print(f"  Skipping (exists): {Path(audio_file).name}")
                skipped += 1
                continue
            to_process.append(audio_file)
        total = len(to_process)
        print(f"\nStarting transcription with {self.model_name}: {total} files (skipped {skipped}), workers {self.max_workers}\n")
        if not to_process:
            return []
        results, errors = [], []

        def _process_one(audio_file: str) -> Optional[TranscriptionResult]:
            result = self.transcribe_file(audio_file)
            self._save_transcript(result)
            return result

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_file = {executor.submit(_process_one, f): f for f in to_process}
            for future in as_completed(future_to_file):
                name = Path(future_to_file[future]).name
                try:
                    result = future.result()
                    results.append(result)
                    print(f"  [{len(results) + len(errors)}/{total}] Done: {name} ({result.duration:.1f}s)")
                except Exception as e:
                    errors.append((name, str(e)))
                    print(f"  [{len(results) + len(errors)}/{total}] FAILED: {name} - {e}")
        if errors:
            print(f"\n  {len(errors)} failures:")
            for name, err in errors:
                print(f"    {name}: {err}")
        self._save_metrics(results)
        print(f"\nBatch complete: {len(results)}/{total} files processed")
        return results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Yoob-ASR-Pro v1 Transcription (medical domain)")
    parser.add_argument("--audio_dir", required=True, help="Directory containing audio files")
    parser.add_argument("--api_key", help="Yoob API key (or set YOOB_API_KEY)")
    parser.add_argument("--results_dir", default="results", help="Results directory")
    parser.add_argument("--pattern", default="*_conversation.wav", help="Audio file pattern")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of files (0 = all)")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel workers")
    args = parser.parse_args()
    transcriber = YoobTranscriber(api_key=args.api_key, results_dir=args.results_dir, max_workers=args.workers)
    audio_files = transcriber.get_audio_files(args.audio_dir, args.pattern)
    if args.limit > 0:
        audio_files = audio_files[:args.limit]
    print(f"Found {len(audio_files)} audio files")
    results = transcriber.transcribe_batch(audio_files)
    print(f"\nProcessed {len(results)} files; transcripts in {transcriber.transcripts_dir}" if results else "\nNo files processed")


if __name__ == "__main__":
    main()
