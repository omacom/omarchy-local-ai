#!/opt/venv/bin/python3
"""In-container smoke test for voice-server: real ONNX Runtime sessions, audio helpers, and HTTP routes."""

from __future__ import annotations

import http.client
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np


def _voice_server_path() -> Path:
  installed = Path("/usr/bin/voice-server")
  return installed if installed.is_file() else Path(__file__).with_name("voice-server")


def _load_voice_server():
  loader = importlib.machinery.SourceFileLoader("voice_server", str(_voice_server_path()))
  spec = importlib.util.spec_from_loader("voice_server", loader)
  assert spec is not None
  mod = importlib.util.module_from_spec(spec)
  loader.exec_module(mod)
  return mod


# Minimal protobuf wire helpers so we can emit valid ONNX graphs with zero extra packages.
def _varint(val: int) -> bytes:
  out = bytearray()
  v = int(val)
  while True:
    b = v & 0x7F
    v >>= 7
    if v:
      out.append(b | 0x80)
    else:
      out.append(b)
      return bytes(out)


def _field_varint(num: int, val: int) -> bytes:
  return _varint((num << 3) | 0) + _varint(val)


def _field_bytes(num: int, data: bytes) -> bytes:
  return _varint((num << 3) | 2) + _varint(len(data)) + data


def _value_info(name: str, elem_type: int, dims: list[int | str]) -> bytes:
  # elem_type: 1=FLOAT, 7=INT64
  dim_msgs = b""
  for d in dims:
    if isinstance(d, int):
      dim_msgs += _field_bytes(1, _field_varint(1, d))
    else:
      dim_msgs += _field_bytes(1, _field_bytes(2, d.encode("utf-8")))
  tensor_type = _field_varint(1, elem_type) + _field_bytes(2, dim_msgs)
  type_proto = _field_bytes(1, tensor_type)
  return _field_bytes(1, name.encode("utf-8")) + _field_bytes(2, type_proto)


def _node(op_type: str, inputs: list[str], outputs: list[str], attrs: bytes = b"") -> bytes:
  msg = b""
  for i in inputs:
    msg += _field_bytes(1, i.encode("utf-8"))
  for o in outputs:
    msg += _field_bytes(2, o.encode("utf-8"))
  msg += _field_bytes(4, op_type.encode("utf-8"))
  msg += attrs
  return msg


def _tensor_f32(name: str, dims: list[int], values: list[float]) -> bytes:
  msg = b""
  for d in dims:
    msg += _field_varint(1, d)
  msg += _field_varint(2, 1)  # FLOAT
  msg += _field_bytes(8, name.encode("utf-8"))
  msg += _field_bytes(9, struct.pack(f"<{len(values)}f", *values))
  return msg


def _const_attr(tensor_bytes: bytes) -> bytes:
  # AttributeProto: name="value", t=tensor, type=TENSOR(4)
  return _field_bytes(1, b"value") + _field_bytes(5, tensor_bytes) + _field_varint(20, 4)


def _onnx_model(
  inputs: list[bytes],
  outputs: list[bytes],
  nodes: list[bytes],
  metadata: dict[str, str] | None = None,
) -> bytes:
  graph = b"".join(_field_bytes(1, n) for n in nodes)
  graph += _field_bytes(2, b"smoke_graph")
  graph += b"".join(_field_bytes(11, i) for i in inputs)
  graph += b"".join(_field_bytes(12, o) for o in outputs)
  opset = _field_bytes(1, b"") + _field_varint(2, 13)
  model = _field_varint(1, 8) + _field_bytes(8, opset) + _field_bytes(7, graph)
  for k, v in (metadata or {}).items():
    entry = _field_bytes(1, k.encode("utf-8")) + _field_bytes(2, v.encode("utf-8"))
    model += _field_bytes(14, entry)
  return model


def _write_smoke_models(root: Path) -> None:
  # 1. Silero VAD v5 shape contract (at onnx/model.onnx, matching the real recipe layout)
  vad_dir = root / "onnx"
  vad_dir.mkdir(parents=True)
  vad_prob = _node("Constant", [], ["output"], _field_bytes(5, _const_attr(_tensor_f32("p", [1, 1], [0.75]))))
  vad_state = _node("Identity", ["state"], ["stateN"])
  (vad_dir / "model.onnx").write_bytes(
    _onnx_model(
      inputs=[
        _value_info("input", 1, [1, 576]),
        _value_info("state", 1, [2, 1, 128]),
        _value_info("sr", 7, []),
      ],
      outputs=[
        _value_info("output", 1, [1, 1]),
        _value_info("stateN", 1, [2, 1, 128]),
      ],
      nodes=[vad_prob, vad_state],
    )
  )

  # 2. Smart Turn v3.2 shape contract: input_features [1, 80, 800] f32 -> logits [1, 1] f32
  turn_node = _node("Constant", [], ["logits"], _field_bytes(5, _const_attr(_tensor_f32("t", [1, 1], [0.85]))))
  (root / "smart-turn-v3.2-cpu.onnx").write_bytes(
    _onnx_model(
      inputs=[_value_info("input_features", 1, [1, 80, 800])],
      outputs=[_value_info("logits", 1, [1, 1])],
      nodes=[turn_node],
    )
  )

  # 3. Kokoro-82M shape contract: tokens [1, N] int64, style [1, 256] f32, speed [1] f32 -> audio [1, 256] f32
  tts_dir = root / "kokoro"
  tts_dir.mkdir(parents=True)
  # Use style directly as output audio so ORT validates the live tensor shape & values.
  tts_node = _node("Identity", ["style"], ["audio"])
  (tts_dir / "model.onnx").write_bytes(
    _onnx_model(
      inputs=[
        _value_info("tokens", 7, [1, "N"]),
        _value_info("style", 1, [1, 256]),
        _value_info("speed", 1, [1]),
      ],
      outputs=[_value_info("audio", 1, [1, 256])],
      nodes=[tts_node],
      metadata={"speaker_names": "af_heart,am_michael,bf_emma"},
    )
  )
  voices = np.full((3, 510, 256), 0.1, dtype=np.float32)
  voices.tofile(tts_dir / "voices.bin")
  vocab_chars = list("abcdefghijklmnopqrstuvwxyzəɪɛæɑɔʊʌɜːˈˌ .,?!;:-θðʃʒŋɹɾʔ")
  (tts_dir / "tokens.txt").write_text(
    "\n".join(f"{ch} {idx + 1}" for idx, ch in enumerate(vocab_chars)) + "\n",
    encoding="utf-8",
  )


def _req(port: int, method: str, path: str, body: bytes = b"", headers: dict[str, str] | None = None):
  conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
  try:
    conn.request(method, path, body=body, headers=headers or {})
    resp = conn.getresponse()
    return resp.status, dict(resp.getheaders()), resp.read()
  finally:
    conn.close()


def _check_sherpa_tts(m, root: Path) -> None:
  piper_dir = root / "piper"
  piper_dir.mkdir()
  (piper_dir / "voice.onnx").touch()
  (piper_dir / "tokens.txt").touch()
  supertonic_dir = root / "supertonic"
  supertonic_dir.mkdir()
  for filename in m.SUPERTONIC_FILES.values():
    (supertonic_dir / filename).touch()

  # Exercise the real sherpa configuration types and eSpeak. Stub native
  # inference here so this smoke test does not download production weights.
  samples = np.array([0.25, -0.5], dtype=np.float32)
  with patch.object(m.sherpa_onnx, "OfflineTts") as native:
    native.return_value.sample_rate = 24000
    native.return_value.generate.return_value = SimpleNamespace(samples=samples)
    supertonic = m.SherpaTTSEngine(supertonic_dir, "supertonic", 2, "da")
    piper = m.SherpaTTSEngine(piper_dir, "piper", 2, "da")
    supertonic_model = native.call_args_list[0].args[0].model
    piper_model = native.call_args_list[1].args[0].model
    assert supertonic_model.supertonic.vocoder == str(supertonic_dir / m.SUPERTONIC_FILES["vocoder"])
    assert piper_model.vits.model == str(piper_dir / "voice.onnx")

    pcm = supertonic.synthesize("Husk din aftale.", "woman", 1.1, "da")
    text, config = native.return_value.generate.call_args.args
    assert text == "Husk din aftale." and config.extra == {"lang": "da"}
    assert config.sid == 0 and config.num_steps == 8 and abs(config.speed - 1.1) < 1e-6
    assert pcm == m.float32_to_pcm_s16(samples) and supertonic.sample_rate == 24000

    supertonic.synthesize("Husk din aftale.", "man", 1.1, "da")
    assert native.return_value.generate.call_args.args[1].sid == 5

    pcm = piper.synthesize("Husk din aftale.", "man", 1.0, "da")
    text, config = native.return_value.generate.call_args.args
    assert text == "" and len(config.phoneme_codepoints) == 1
    phonemes = "".join(chr(codepoint) for codepoint in config.phoneme_codepoints[0])
    assert phonemes and phonemes != "Husk din aftale."
    assert pcm == m.float32_to_pcm_s16(samples) and piper.sample_rate == 24000


def _check_kokoro_cuda_recovery(m, engine) -> None:
  gpu_audio = np.array([0.25], dtype=np.float32)
  cpu_audio = np.array([-0.5], dtype=np.float32)
  allocation_error = m.Fail("BFCArena::AllocateRawInternal failed to allocate memory")
  unrelated_error = m.Fail("Kokoro input failed")
  gpu = Mock()
  gpu.run.side_effect = [[gpu_audio], allocation_error, [gpu_audio], unrelated_error]
  cpu = Mock()
  cpu.run.return_value = [cpu_audio]
  token = next(iter(engine._vocab))
  three_chunks = token * (2 * m.KOKORO_MAX_TOKENS + 1)

  with (
    patch.object(m, "phonemize_with_espeak", side_effect=[three_chunks, token, token]),
    patch.object(engine, "_session", gpu),
    patch.object(engine, "_run_options", m.ort.RunOptions()),
    patch.object(engine, "_cpu_fallback", None),
    patch.object(m.ort, "InferenceSession", return_value=cpu) as create_session,
  ):
    assert engine.synthesize("Three chunks.", "af_heart") == m.float32_to_pcm_s16(
      np.concatenate([gpu_audio, cpu_audio, cpu_audio])
    )
    assert gpu.run.call_count == 2 and cpu.run.call_count == 2
    create_session.assert_called_once_with(engine._model_path, sess_options=engine._session_options,
                                           providers=["CPUExecutionProvider"])
    failed_feeds = gpu.run.call_args.args[1]
    assert cpu.run.call_args_list[0].args[1] is failed_feeds
    assert all(call.args[2:] in ((), (None,)) for call in cpu.run.call_args_list)

    assert engine.synthesize("CUDA again.", "af_heart") == m.float32_to_pcm_s16(gpu_audio)
    assert gpu.run.call_count == 3 and cpu.run.call_count == 2
    try:
      engine.synthesize("Unrelated failure.", "af_heart")
    except m.Fail as error:
      assert error is unrelated_error
    else:
      raise AssertionError("Kokoro suppressed an unrelated ONNX Runtime failure")
    assert cpu.run.call_count == 2


def main() -> None:
  m = _load_voice_server()

  # An explicit CLI setting must respect both the quota and affinity caps.
  for affinity, cpu_max, expected in [(8, "400000 100000", 4), (4, "max 100000", 4), (8, "max 100000", 6)]:
    with (
      patch.object(m.os, "sched_getaffinity", return_value=set(range(affinity))),
      patch.object(m, "Path") as path,
      patch.object(m, "VoiceEngine") as engine_factory,
      patch.object(m, "VoiceHTTPServer"),
      patch.object(m.signal, "signal"),
      patch.object(m.sys, "argv", ["voice-server", "--models=/models", "--threads=6"]),
      patch.dict(os.environ, {"VOICE_API_KEY": "smoke-key"}),
    ):
      path.return_value.read_text.return_value = cpu_max
      assert m.main() == 0
      assert engine_factory.call_args.kwargs["threads"] == expected

  # 1. Audio helpers & espeak-ng inline punctuation (preserving numbers & abbreviations)
  ipa = m.phonemize_with_espeak("Hello, how are you? Goodbye.")
  assert "," in ipa and "?" in ipa and ipa.index(",") < ipa.index("?") < ipa.rindex("."), repr(ipa)
  assert not ipa.endswith(",?."), repr(ipa)
  ipa_num = m.phonemize_with_espeak("Pi is 3.14, 1,000 items at 10:30, Dr. Smith.")
  assert ipa_num.endswith(".") and "," in ipa_num, repr(ipa_num)
  # Decimal, thousands separator, time colon, and Dr. must NOT be split into separate clauses.
  assert ipa_num.count(".") == 1 and ipa_num.count(",") == 2 and ":" not in ipa_num, repr(ipa_num)
  fb = m.whisper_mel_filterbank()
  mel_empty = m.compute_whisper_log_mel(np.zeros(0, dtype=np.float32), fb)
  tone = np.sin(np.linspace(0, 20, 1600, dtype=np.float32))
  mel_tone = m.compute_whisper_log_mel(tone, fb)
  mel_quiet = m.compute_whisper_log_mel(tone * 0.1, fb)
  assert mel_empty.shape == (1, 80, 800) and np.all(np.isfinite(mel_empty))
  assert mel_tone.shape == (1, 80, 800) and np.all(np.isfinite(mel_tone))
  # Zero-mean unit-variance waveform normalization makes Whisper log-mel invariant to overall gain.
  assert np.allclose(mel_tone, mel_quiet, atol=1e-3)
  wav48 = m.pcm_s16_to_wav(b"\x00\x01" * 480, 48000)
  s48, r48 = m.decode_audio_payload(wav48)
  assert r48 == 48000 and m._resample_linear(s48, r48, 16000).size == 160

  # 2. Real ONNX Runtime loading for Silero VAD, Smart Turn, and Kokoro TTS + HTTP route contracts
  with tempfile.TemporaryDirectory(prefix="voice-smoke-") as td:
    models_dir = Path(td)
    _check_sherpa_tts(m, models_dir)
    _write_smoke_models(models_dir)
    found = m.discover_models(models_dir)
    assert found["vad"] == ["onnx/model.onnx"], found
    assert found["turn"] == ["smart-turn-v3.2-cpu.onnx"], found
    assert found["tts"] == ["kokoro/model.onnx", "kokoro/voices.bin", "kokoro/tokens.txt"], found

    engine = m.VoiceEngine(models_dir, threads=1, alias="parakeet-kokoro-voice")
    assert engine.vad is not None and engine.turn is not None and engine.tts is not None
    _check_kokoro_cuda_recovery(m, engine.tts)
    assert engine.vad.score(np.zeros(0, dtype=np.float32)) == (0.0, False)
    # Short 20ms (320-sample) frames buffer until a full 512-sample frame arrives (no zero-padding).
    short = np.full(320, 0.1, dtype=np.float32)
    assert engine.vad.score(short, session_id="short-frames") == (0.0, True)
    assert engine.vad.score(short, session_id="short-frames") == (0.75, False)
    engine.vad.reset("short-frames")

    class StubSTT:
      def transcribe(self, samples: np.ndarray, sample_rate: int = 16000) -> tuple[str, str]:
        return ("", "") if samples.size == 0 else (f"ok-{sample_rate}-{samples.size}", "da")

    engine.stt = StubSTT()

    srv = m.VoiceHTTPServer(("127.0.0.1", 0), m.make_handler(engine, "secret-key"))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    auth = {"Authorization": "Bearer secret-key"}
    try:
      st, _, _ = _req(port, "GET", "/health")
      assert st == 401
      # Fast-path --health-check CLI probe reads VOICE_API_KEY from env (never argv).
      hc_cmd = [str(_voice_server_path()), "--health-check", f"http://127.0.0.1:{port}/health"]
      assert subprocess.run(hc_cmd, env={**os.environ, "VOICE_API_KEY": "wrong"}).returncode != 0
      assert subprocess.run(hc_cmd, env={**os.environ, "VOICE_API_KEY": "secret-key"}).returncode == 0
      st, _, body = _req(port, "GET", "/props", headers=auth)
      assert st == 200 and json.loads(body)["voices"] == ["af_heart", "am_michael", "bf_emma"]
      assert json.loads(body)["tts_languages"] == ["en"]

      # /v1/audio/vad: valid frame + buffered short frame (pending) + reset + oversized check
      pcm512 = b"\x00\x04" * 512
      st, _, body = _req(port, "POST", "/v1/audio/vad", body=pcm512, headers={**auth, "X-Voice-Session": "s1"})
      parsed = json.loads(body)
      assert st == 200 and parsed["speech"] is True and parsed["prob"] == 0.75 and parsed["pending"] is False
      st, _, body = _req(port, "POST", "/v1/audio/vad", body=b"\x00\x04" * 320, headers={**auth, "X-Voice-Session": "s2"})
      parsed = json.loads(body)
      assert st == 200 and parsed["speech"] is False and parsed["pending"] is True
      st, _, body = _req(port, "POST", "/v1/audio/vad?reset=1", body=b"", headers={**auth, "X-Voice-Session": "s1"})
      assert st == 200 and json.loads(body)["prob"] == 0.0 and json.loads(body)["pending"] is False
      st, _, _ = _req(
        port, "POST", "/v1/audio/vad",
        body=b"\x00" * (m.MAX_VAD_AUDIO_BYTES + 2),
        headers={**auth, "X-Voice-Session": "s1"},
      )
      assert st == 400

      # /v1/audio/turn: empty rejected, 16k PCM & 48k WAV accepted
      st, _, _ = _req(port, "POST", "/v1/audio/turn", body=b"", headers=auth)
      assert st == 400
      st, _, body = _req(port, "POST", "/v1/audio/turn", body=pcm512 * 4, headers=auth)
      assert st == 200 and json.loads(body)["complete"] is True
      st, _, body = _req(port, "POST", "/v1/audio/turn", body=wav48, headers=auth)
      assert st == 200 and json.loads(body)["probability"] == 0.85

      # /v1/audio/speech: presets, OpenAI aliases, PCM + WAV, and validation 400s
      st, hdrs, body = _req(
        port, "POST", "/v1/audio/speech",
        body=json.dumps({"input": "Hello world.", "voice": "alloy", "response_format": "pcm"}).encode(),
        headers={**auth, "Content-Type": "application/json"},
      )
      assert st == 200 and len(body) == 512 and hdrs.get("X-Sample-Rate") == "24000"
      st, _, body = _req(
        port, "POST", "/v1/audio/speech",
        body=json.dumps({"input": "Hello world.", "voice": "fable", "response_format": "wav", "language": "en-GB"}).encode(),
        headers={**auth, "Content-Type": "application/json"},
      )
      assert st == 200 and body[:4] == b"RIFF" and body[8:12] == b"WAVE"
      st, _, _ = _req(
        port, "POST", "/v1/audio/speech",
        body=json.dumps({"input": "Goddag", "language": "da"}).encode(),
        headers={**auth, "Content-Type": "application/json"},
      )
      assert st == 400
      st, _, _ = _req(
        port, "POST", "/v1/audio/speech",
        body=json.dumps({"input": "Hello", "voice": "nonexistent"}).encode(),
        headers={**auth, "Content-Type": "application/json"},
      )
      assert st == 400
      st, _, _ = _req(
        port, "POST", "/v1/audio/speech",
        body=json.dumps({"input": "Hello", "voice": "woman", "response_format": "mp3"}).encode(),
        headers={**auth, "Content-Type": "application/json"},
      )
      assert st == 400
      st, _, _ = _req(
        port, "POST", "/v1/audio/speech",
        body=json.dumps({"input": "a" * (m.MAX_TEXT_CHARS + 1), "voice": "woman"}).encode(),
        headers={**auth, "Content-Type": "application/json"},
      )
      assert st == 400

      # /v1/audio/transcriptions: empty PCM, raw PCM, and multipart WAV
      st, _, body = _req(port, "POST", "/v1/audio/transcriptions", body=b"", headers=auth)
      assert st == 200 and json.loads(body)["text"] == ""
      st, _, body = _req(port, "POST", "/v1/audio/transcriptions?sample_rate=16000&language=da", body=pcm512, headers=auth)
      assert st == 200 and json.loads(body)["text"] == "ok-16000-512"
      assert json.loads(body)["language"] == "da"
      boundary = "----omarchy-smoke"
      mp = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="a.wav"\r\n'
        f"Content-Type: audio/wav\r\n\r\n"
      ).encode() + wav48 + f"\r\n--{boundary}--\r\n".encode()
      st, _, body = _req(
        port, "POST", "/v1/audio/transcriptions",
        body=mp,
        headers={**auth, "Content-Type": f"multipart/form-data; boundary={boundary}"},
      )
      assert st == 200 and json.loads(body)["text"] == "ok-48000-480"
    finally:
      srv.shutdown()
      srv.server_close()

  print("voice-server smoke test passed")


if __name__ == "__main__":
  main()
