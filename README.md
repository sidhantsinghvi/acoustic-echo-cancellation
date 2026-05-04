# ClearCap

Real-time mic cleanup pipeline for always-on wearable devices.

Built for the scenario where a speaker and microphone share the same form factor (smart glasses, earbuds, headsets) — the speaker leaks back into the mic and the user's voice drowns in their own echo.

## Pipeline

```
mic input ──┐
            ├──► LMS AEC ──► Spectral NS ──► VAD gate ──► clean output
speaker ref ┘
```

**LMS Adaptive Filter (aec.py)**  
Models the echo path from speaker to mic and cancels it sample-by-sample. Normalised step size keeps it stable across varying room acoustics.

**Spectral Subtraction (noise_suppress.py)**  
Estimates the residual noise floor during non-speech frames, then subtracts it from each frame's magnitude spectrum. A spectral floor (β) prevents musical noise artefacts.

**Energy VAD (vad.py)**  
Gates downstream processing so the pipeline doesn't run on silence. Smoothed RMS + hangover prevents clipping word edges.

## Usage

```bash
pip install -r requirements.txt

# Process a WAV file (generates clean.wav)
python pipeline.py --demo noisy_input.wav --out clean.wav

# Real-time stream from mic (requires sounddevice)
python pipeline.py
```

## Performance (16kHz, 20ms frames, MacBook M2)

| Metric | Value |
|---|---|
| Mean frame latency | ~0.3ms |
| P99 frame latency | ~0.6ms |
| Frame budget (20ms) | 3% utilised |

Sub-millisecond per frame means the full pipeline fits comfortably inside a 20ms real-time budget — necessary for any wearable where the cleaned audio feeds a downstream STT or LLM.

## Why this matters for wearables

Echo and ambient noise are the primary reasons on-device STT accuracy degrades in real use. A low-latency software AEC that runs before the model sees the audio is cheaper and more flexible than hardware DSP — and it's the first stage in any real always-on voice pipeline.
