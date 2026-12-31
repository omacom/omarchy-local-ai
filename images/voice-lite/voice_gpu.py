"""Local GPU speech models for Voice, loaded only when selected by the recipe."""

from pathlib import Path
import threading

import numpy as np
import torch


def require_gpu():
  if not torch.cuda.is_available():
    raise RuntimeError("GPU Voice requires a CUDA or ROCm device")


class WhisperGPU:
  def __init__(self, directory: Path, language: str) -> None:
    from transformers import pipeline

    require_gpu()
    self.language = language
    self.files = sorted(str(path) for path in directory.iterdir() if path.is_file())
    self._pipeline = pipeline(
      "automatic-speech-recognition", model=str(directory), device="cuda",
      dtype=torch.float16, chunk_length_s=30, trust_remote_code=False,
      model_kwargs={"use_safetensors": True, "local_files_only": True},
    )
    self._lock = threading.Lock()

  def transcribe(self, samples: np.ndarray, sample_rate: int) -> tuple[str, str]:
    if not samples.size:
      return "", ""
    with self._lock, torch.inference_mode():
      result = self._pipeline(
        {"raw": samples, "sampling_rate": sample_rate},
        generate_kwargs={"language": self.language, "task": "transcribe", "num_beams": 5},
      )
    text = str(result["text"]).strip()
    return text, self.language if text else ""
