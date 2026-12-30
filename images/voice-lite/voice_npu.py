"""Speech recognition on the NPU of Snapdragon X2 (HexEngine), AMD (FastFlowLM) and Intel (OpenVINO) machines."""

import atexit
import http.client
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import wave

import numpy as np

PORT = 8087
SAMPLE_RATE = 16000
# Parakeet's encoder as compiled for Intel's NPU, which takes 20 seconds. Setup does it once, by running this file.
COMPILED = Path("/prepared/encoder.blob")
# HexEngine lets go of the NPU after 6 seconds without a request, and takes most of a second to take it back.
IDLE_SECONDS = 5


class Recognizer:
  """Splits a recording into the pieces a model can take."""

  max_seconds = 30

  def __init__(self, directory: Path, language: str) -> None:
    self.files = sorted(str(path) for path in directory.rglob("*") if path.is_file())
    self.language = language
    self._lock = threading.Lock()

  def transcribe(self, samples: np.ndarray, sample_rate: int) -> tuple[str, str]:
    if samples.size and sample_rate != SAMPLE_RATE:
      count = round(samples.size * SAMPLE_RATE / sample_rate)
      samples = np.interp(np.arange(count) * sample_rate / SAMPLE_RATE, np.arange(samples.size), samples)
    limit = self.max_seconds * SAMPLE_RATE
    texts = []
    while samples.size:
      end = samples.size
      if end > limit:
        # Split at the quietest tenth of a second in the last ten.
        tail = samples[limit - 10 * SAMPLE_RATE:limit].reshape(100, -1)
        end = limit - (99 - int(np.abs(tail).mean(axis=1).argmin())) * tail.shape[1] - tail.shape[1] // 2
      texts.append(self._transcribe(samples[:end]))
      samples = samples[end:]
    text = " ".join(filter(None, texts))
    return text, self.language if text else ""


class NpuServer(Recognizer):
  """A runtime with a server of its own, on loopback."""

  name = model = health = ""

  def _start(self, command: list[str], env: dict[str, str]) -> None:
    self._last_used = time.monotonic()
    self._closing = False
    self._process = subprocess.Popen(command, env={**os.environ, **env})
    atexit.register(self.close)
    self._wait_until_ready()
    threading.Thread(target=self._exit_with_it, daemon=True).start()

  def _wait_until_ready(self) -> None:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
      if self._process.poll() is not None:
        raise RuntimeError(f"{self.name} exited with {self._process.returncode}")
      try:
        if self._request("GET", self.health)[0] == 200:
          return
      except OSError:
        pass
      time.sleep(0.1)
    raise RuntimeError(f"{self.name} didn't start within a minute")

  def _exit_with_it(self) -> None:
    code = self._process.wait()
    if not self._closing:
      print(f"voice-server: {self.name} exited with {code}", flush=True)
      os._exit(1)

  def _request(self, method: str, path: str, body: bytes = b"", content_type: str = "") -> tuple[int, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", PORT, timeout=30)
    try:
      connection.request(method, path, body, {"Content-Type": content_type} if content_type else {})
      response = connection.getresponse()
      return response.status, response.read()
    finally:
      connection.close()

  def _transcribe(self, samples: np.ndarray) -> str:
    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
      wav.setnchannels(1)
      wav.setsampwidth(2)
      wav.setframerate(SAMPLE_RATE)
      wav.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    boundary = "voice-server"
    body = b"".join(
      f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
      for name, value in (("model", self.model), ("language", self.language), ("response_format", "json")) if value
    ) + (
      f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
      "Content-Type: audio/wav\r\n\r\n"
    ).encode() + audio.getvalue() + f"\r\n--{boundary}--\r\n".encode()
    # One at a time, so that a request's timeout doesn't run while it waits for others.
    with self._lock:
      self._last_used = time.monotonic()
      status, reply = self._request("POST", "/v1/audio/transcriptions", body, f"multipart/form-data; boundary={boundary}")
      self._last_used = time.monotonic()
    if status != 200:
      raise RuntimeError(f"{self.name} returned {status}: {reply[:200].decode(errors='replace')}")
    return str(json.loads(reply)["text"]).strip()

  def close(self) -> None:
    # Never killed: a process that dies holding the NPU can leave it unusable until a reboot.
    self._closing = True
    self._process.terminate()
    try:
      self._process.wait(timeout=5)
    except subprocess.TimeoutExpired:
      print(f"voice-server: still waiting for {self.name} to let go of the NPU", flush=True)
      self._process.wait()


class HexEngine(NpuServer):
  name = "HexEngine"
  model = "cohere-nano"
  health = "/health"
  # It takes up to 81.92 seconds of audio at once, but the model leaves out whole passages well before that.
  max_seconds = 30

  def __init__(self, directory: Path, language: str) -> None:
    super().__init__(directory, language)
    # It looks its models up by name in this folder.
    home = Path("/tmp/hexengine")
    models = home / ".local/share/hex/models"
    models.parent.mkdir(parents=True, exist_ok=True)
    models.unlink(missing_ok=True)
    models.symlink_to(directory.resolve())
    self._start(["hexnpu", "serve", self.model, "--host", "127.0.0.1", "--port", str(PORT)], {"HOME": str(home)})

  def wake(self) -> None:
    """Take the NPU back while the person is still talking."""
    if time.monotonic() - self._last_used > IDLE_SECONDS:
      self._last_used = time.monotonic()
      threading.Thread(target=self._transcribe, args=(np.zeros(SAMPLE_RATE // 2, np.float32),), daemon=True).start()


class FastFlowLM(NpuServer):
  name = "FastFlowLM"
  model = "parakeet-tdt-v3:0.6b"
  health = "/v1/models"

  def __init__(self, directory: Path, language: str) -> None:
    # Parakeet hears which language it is, but doesn't tell.
    super().__init__(directory, "")
    self._start(
      ["flm", "serve", "-a", self.model, "--host", "127.0.0.1", "--port", str(PORT)],
      {"HOME": "/tmp", "FLM_MODEL_PATH": str(directory.resolve())},
    )


class ParakeetOpenVINO(Recognizer):
  """Parakeet TDT with its encoder on the NPU. The small networks around it run on the CPU."""

  # The networks take 15 seconds of audio, no more and no less.
  max_seconds = 15
  BLANK = 8192

  def __init__(self, directory: Path, language: str) -> None:
    super().__init__(directory, "")
    import openvino

    core = openvino.Core()

    def load(name: str, threads: int):
      options = {"INFERENCE_NUM_THREADS": threads}
      return core.compile_model(directory / f"parakeet_{name}.xml", "CPU", options).create_infer_request()

    self._features = load("melspectogram", 2)
    self._encoder = self._load_encoder(core, directory)
    self._decoder = load("decoder", 1)
    self._joint = load("joint", 1)
    vocabulary = json.loads((directory / "parakeet_v3_vocab.json").read_text(encoding="utf-8"))
    self._tokens = {int(token): text for token, text in vocabulary.items()}

  @staticmethod
  def compile(core, directory: Path):
    return core.compile_model(directory / "parakeet_encoder.xml", "NPU", {"PERFORMANCE_HINT": "LATENCY"})

  def _load_encoder(self, core, directory: Path):
    if COMPILED.is_file():
      try:
        return core.import_model(COMPILED.read_bytes(), "NPU").create_infer_request()
      except RuntimeError as error:
        print(f"voice-server: compiling the encoder again: {error}", flush=True)
    return self.compile(core, directory).create_infer_request()

  def _transcribe(self, samples: np.ndarray) -> str:
    with self._lock:
      return self._decode(samples)

  def _decode(self, samples: np.ndarray) -> str:
    audio = np.zeros((1, self.max_seconds * SAMPLE_RATE), np.float32)
    audio[0, :samples.size] = samples
    features, length = self._features.infer([audio, np.array([samples.size], np.int64)]).values()
    encoded, length = self._encoder.infer([features, length.astype(np.int32)]).values()
    frames = encoded[0].T
    hidden = cell = np.zeros((2, 1, 640), np.float32)

    def predict(token: int):
      return [value.copy() for value in self._decoder.infer([np.array([[token]], np.int64), hidden, cell]).values()]

    tokens = []
    prediction, next_hidden, next_cell = predict(self.BLANK)
    frame = emitted = 0
    while frame < int(length[0]):
      scores = next(iter(self._joint.infer([frames[frame][None, None], prediction]).values())).ravel()
      # The scores of the tokens, then of how many frames to move on.
      token, skip = int(scores[:self.BLANK + 1].argmax()), int(scores[self.BLANK + 1:].argmax())
      if token != self.BLANK:
        tokens.append(token)
        hidden, cell = next_hidden, next_cell
        prediction, next_hidden, next_cell = predict(token)
        emitted += 1
      if skip == 0 and (token == self.BLANK or emitted >= 10):
        skip = 1
      if skip:
        emitted = 0
      frame += skip
    pieces = (self._tokens[token] for token in tokens)
    return "".join(piece for piece in pieces if not piece.startswith("<")).replace("\u2581", " ").strip()


if __name__ == "__main__":
  import openvino

  partial = COMPILED.with_suffix(".partial")
  partial.write_bytes(ParakeetOpenVINO.compile(openvino.Core(), Path(sys.argv[1])).export_model().getbuffer())
  partial.replace(COMPILED)
