# Real-Time Voice Rubik's Cube (Local Streaming ASR)

Local web application for **COMP6822001 — Speech Recognition Final Project**.

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Add your local `sherpa-onnx` streaming model(s):**
   Copy your extracted model folder(s) (e.g. `zipformer-20m`, `zipformer-base`, `zipformer-v2`) into the `models/` directory.
   Each model folder only needs `tokens.txt` plus its `encoder*.onnx`, `decoder*.onnx`, and `joiner*.onnx` files.

3. **Run the local web app:**
   ```bash
   uvicorn app.main:app --reload
   ```
   Open **http://localhost:8000** in Chrome or Edge and click **Start Listening**.

## Technical Evaluation (WER & Error Analysis)

Edit `data/sample_eval.csv` with your recorded test utterances (Baseline vs. Noise/Speed/Accent conditions) and run:
```bash
python evaluate_wer.py data/sample_eval.csv
```
Session transcripts and latency metrics are also saved automatically to `data/session_logs.jsonl` and downloadable via the **Export Log (JSON)** button in the UI.
