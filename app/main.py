from __future__ import annotations
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.asr_engine import ASRManager
from app.parser import IncrementalCommandParser

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
LOG_FILE = DATA_DIR / "session_logs.jsonl"

app = FastAPI(title="Real-Time Voice Rubik's Cube (Local ASR)")
asr_manager = ASRManager()


def append_log(entry: dict) -> None:
    entry["timestamp"] = datetime.now(timezone.utc).isoformat()
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


@app.get("/api/models")
def get_models():
    models = asr_manager.list_models()
    return {"models": models, "count": len(models)}


@app.websocket("/ws/asr")
async def websocket_asr(
    websocket: WebSocket,
    model: str | None = Query(default=None),
):
    await websocket.accept()
    try:
        engine = asr_manager.get_engine(model)
    except FileNotFoundError as exc:
        await websocket.send_json({"type": "error", "message": str(exc)})
        await websocket.close()
        return

    stream = engine.create_stream()
    parser = IncrementalCommandParser()

    await websocket.send_json({
        "type": "ready",
        "model": engine.spec.name,
        "sample_rate": engine.sample_rate,
    })

    last_text = ""
    try:
        while True:
            raw_bytes = await websocket.receive_bytes()
            if not raw_bytes:
                continue

            pcm = np.frombuffer(raw_bytes, dtype=np.float32)
            if pcm.size == 0:
                continue

            result = engine.process_chunk(stream, pcm)
            text = result["text"]
            is_final = result["is_final"]

            if text != last_text or is_final:
                moves, commands = parser.feed(text, is_final=is_final)
                payload = {
                    "type": "final" if is_final else "partial",
                    "text": text,
                    "moves": moves,
                    "commands": commands,
                    "latency_ms": result["latency_ms"],
                    "rtf": result["rtf"],
                    "model": engine.spec.name,
                }
                await websocket.send_json(payload)

                if is_final:
                    append_log({
                        "model": engine.spec.name,
                        "transcript": text,
                        "moves": moves,
                        "commands": commands,
                        "latency_ms": result["latency_ms"],
                        "rtf": result["rtf"],
                    })
                    last_text = ""
                else:
                    last_text = text
            else:
                # Send lightweight latency heartbeat so UI stays live
                await websocket.send_json({
                    "type": "metrics",
                    "latency_ms": result["latency_ms"],
                    "rtf": result["rtf"],
                })
    except WebSocketDisconnect:
        pass


app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
