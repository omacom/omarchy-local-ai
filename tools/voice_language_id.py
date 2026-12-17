"""Classify the rendered speech independently of the TTS engine or input text."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

REPOSITORY = "speechbrain/lang-id-voxlingua107-ecapa"
REVISION = "0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9"
MODEL = f"{REPOSITORY}@{REVISION}"


def language_label(language):
  base = language.split("-")[0]
  return "tl" if base == "fil" else base


class SpokenLanguage:
  def __init__(self, cache):
    from huggingface_hub import snapshot_download
    from speechbrain.inference.classifiers import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    snapshot = snapshot_download(
      REPOSITORY, revision=REVISION, token=False, cache_dir=cache,
      allow_patterns=["hyperparams.yaml", "*.ckpt", "label_encoder.txt"],
    )
    with tempfile.TemporaryDirectory() as savedir:
      self.classifier = EncoderClassifier.from_hparams(
        source=snapshot, savedir=savedir, use_auth_token=False,
        overrides={"pretrained_path": snapshot},
        local_strategy=LocalStrategy.NO_LINK, run_opts={"device": "cpu"},
      )

  def classify(self, pcm, rate):
    import numpy as np
    import torch
    import torchaudio.functional as audio

    samples = torch.from_numpy(np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768)
    if rate != 16000:
      samples = audio.resample(samples, rate, 16000)
    if samples.numel() == 0:
      raise ValueError("language identification requires nonempty audio")
    with torch.inference_mode():
      _, score, _, labels = self.classifier.classify_batch(samples.unsqueeze(0))
    return labels[0].partition(":")[0], round(float(score.exp().item()), 4)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--language", required=True, help="expected ISO 639 language code")
  parser.add_argument("--cache", type=Path, required=True, help="directory for the pinned model")
  parser.add_argument("audio", type=Path, nargs="+", help="audio files decodable by FFmpeg")
  args = parser.parse_args()
  classifier = SpokenLanguage(args.cache)
  expected = language_label(args.language)
  passed = True
  for path in args.audio:
    pcm = subprocess.check_output([
      "ffmpeg", "-nostdin", "-v", "error", "-i", str(path.resolve()), "-map", "0:a:0",
      "-ac", "1", "-ar", "16000", "-f", "s16le", "-",
    ])
    language, confidence = classifier.classify(pcm, 16000)
    print(json.dumps({"sample": str(path), "expected": expected, "detected": language,
                      "confidence": confidence, "model": MODEL}), flush=True)
    passed &= language == expected
  return 0 if passed else 1


if __name__ == "__main__":
  sys.exit(main())
