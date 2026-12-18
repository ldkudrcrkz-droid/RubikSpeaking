from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import time
import numpy as np
import sherpa_onnx

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


@dataclass
class ModelSpec:
    name: str
    path: Path
    tokens: Path
    encoder: Path
    decoder: Path
    joiner: Path


def _pick_onnx(files: List[Path], keyword: str) -> Optional[Path]:
    matches = [f for f in files if keyword in f.name.lower() and f.suffix == ".onnx"]
    if not matches:
        return None
    # Prefer int8 quantized models for lower latency on CPU, else first match
    int8 = [f for f in matches if "int8" in f.name.lower()]
    return sorted(int8)[0] if int8 else sorted(matches)[0]


def discover_models(models_dir: Path = MODELS_DIR) -> Dict[str, ModelSpec]:
    """
    Discover any local streaming transducer (Zipformer) model folder inside models/.
    Does NOT require 'streaming' in the folder name—only checks for tokens.txt
    plus encoder, decoder, and joiner .onnx files.
    """
    found: Dict[str, ModelSpec] = {}
    if not models_dir.exists():
        return found

    for folder in sorted(models_dir.iterdir()):
        if not folder.is_dir():
            continue
        tokens = folder / "tokens.txt"
        onnx_files = list(folder.glob("*.onnx"))
        encoder = _pick_onnx(onnx_files, "encoder")
        decoder = _pick_onnx(onnx_files, "decoder")
        joiner = _pick_onnx(onnx_files, "joiner")

        if tokens.exists() and encoder and decoder and joiner:
            found[folder.name] = ModelSpec(
                name=folder.name,
                path=folder,
                tokens=tokens,
                encoder=encoder,
                decoder=decoder,
                joiner=joiner,
            )
    return found


class LocalStreamingASR:
    def __init__(self, model_spec: ModelSpec, sample_rate: int = 16000, num_threads: int = 4):
        self.spec = model_spec
        self.sample_rate = sample_rate
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(model_spec.tokens),
            encoder=str(model_spec.encoder),
            decoder=str(model_spec.decoder),
            joiner=str(model_spec.joiner),
            num_threads=num_threads,
            sample_rate=sample_rate,
            feature_dim=80,
            decoding_method="greedy_search",
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=1.2,
            rule2_min_trailing_silence=0.7,
            rule3_min_utterance_length=20.0,
        )

    def create_stream(self):
        return self.recognizer.create_stream()

    def process_chunk(self, stream, pcm_float32: np.ndarray) -> dict:
        t0 = time.perf_counter()
        stream.accept_waveform(self.sample_rate, pcm_float32.tolist())
        while self.recognizer.is_ready(stream):
            self.recognizer.decode_stream(stream)

        text = self.recognizer.get_result(stream).strip()
        is_endpoint = self.recognizer.is_endpoint(stream)
        if is_endpoint:
            self.recognizer.reset(stream)

        elapsed_s = time.perf_counter() - t0
        audio_s = max(len(pcm_float32) / self.sample_rate, 1e-6)

        return {
            "text": text,
            "is_final": bool(is_endpoint and text),
            "latency_ms": round(elapsed_s * 1000.0, 2),
            "rtf": round(elapsed_s / audio_s, 4),
        }


class ASRManager:
    """Caches loaded local models so switching models in the UI is fast."""
    def __init__(self, models_dir: Path = MODELS_DIR):
        self.models_dir = models_dir
        self._loaded: Dict[str, LocalStreamingASR] = {}

    def list_models(self) -> List[str]:
        return list(discover_models(self.models_dir).keys())

    def get_engine(self, model_name: Optional[str] = None) -> LocalStreamingASR:
        specs = discover_models(self.models_dir)
        if not specs:
            raise FileNotFoundError(
                f"No valid sherpa-onnx transducer models found in {self.models_dir}. "
                "Place a model folder containing tokens.txt and encoder/decoder/joiner .onnx files inside models/."
            )

        selected = model_name if (model_name and model_name in specs) else next(iter(specs.keys()))
        if selected not in self._loaded:
            self._loaded[selected] = LocalStreamingASR(specs[selected])
        return self._loaded[selected]
