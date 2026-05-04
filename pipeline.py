"""
ClearCap: real-time mic cleanup pipeline for wearable devices.

Architecture:
  mic input  ──┐
               ├──► LMS AEC ──► Spectral NS ──► VAD gate ──► clean output
  speaker ref ─┘

Run with --demo to process a WAV file offline.
Run without flags to stream from mic in real-time (requires sounddevice).
"""

import argparse
import time
import numpy as np

from aec import LMSFilter
from noise_suppress import SpectralSubtractor
from vad import EnergyVAD

SAMPLE_RATE = 16_000
FRAME_MS = 20
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_MS / 1000)


def build_pipeline(frame_size: int = FRAME_SAMPLES):
    aec = LMSFilter(filter_len=256, step_size=0.003)
    ns = SpectralSubtractor(frame_size=frame_size, alpha=1.5, beta=0.02)
    vad = EnergyVAD(sample_rate=SAMPLE_RATE, frame_ms=FRAME_MS)
    return aec, ns, vad


def process_frame(
    mic: np.ndarray,
    ref: np.ndarray,
    aec: LMSFilter,
    ns: SpectralSubtractor,
    vad: EnergyVAD,
) -> tuple[np.ndarray, bool]:
    after_aec = aec.process(ref, mic)
    after_ns = ns.process(after_aec)
    speech = vad.is_speech(after_ns)
    return after_ns, speech


def demo_wav(input_path: str, output_path: str):
    import scipy.io.wavfile as wav

    sr, data = wav.read(input_path)
    if data.ndim > 1:
        data = data[:, 0]
    data = data.astype(np.float32) / 32768.0

    # Synthesise a fake echo reference (loudspeaker = delayed + attenuated mic)
    delay = int(sr * 0.05)  # 50ms room delay
    ref = np.zeros_like(data)
    ref[delay:] = data[:-delay] * 0.4

    aec, ns, vad = build_pipeline(FRAME_SAMPLES)
    out_frames = []
    latencies = []

    n_frames = len(data) // FRAME_SAMPLES
    speech_count = 0

    for i in range(n_frames):
        sl = slice(i * FRAME_SAMPLES, (i + 1) * FRAME_SAMPLES)
        t0 = time.perf_counter()
        clean, is_speech = process_frame(data[sl], ref[sl], aec, ns, vad)
        latencies.append((time.perf_counter() - t0) * 1000)
        if is_speech:
            speech_count += 1
        out_frames.append(clean)

    output = np.concatenate(out_frames)
    output_i16 = (output * 32767).clip(-32768, 32767).astype(np.int16)
    wav.write(output_path, sr, output_i16)

    print(f"Processed {n_frames} frames  ({n_frames * FRAME_MS}ms audio)")
    print(f"Mean frame latency : {np.mean(latencies):.2f}ms")
    print(f"P99 frame latency  : {np.percentile(latencies, 99):.2f}ms")
    print(f"Speech frames      : {speech_count}/{n_frames} ({100*speech_count/n_frames:.1f}%)")
    print(f"Output written to  : {output_path}")


def realtime_stream():
    try:
        import sounddevice as sd
    except ImportError:
        print("Install sounddevice:  pip install sounddevice")
        return

    aec, ns, vad = build_pipeline(FRAME_SAMPLES)
    q_in: "queue.Queue[np.ndarray]" = __import__("queue").Queue()

    def callback(indata, outdata, frames, time_info, status):
        mic = indata[:, 0].astype(np.float32)
        ref = np.zeros_like(mic)  # no loopback reference in demo; swap with real speaker tap
        clean, is_speech = process_frame(mic, ref, aec, ns, vad)
        outdata[:, 0] = clean
        if outdata.shape[1] > 1:
            outdata[:, 1] = clean

    print("Streaming… Ctrl-C to stop.")
    with sd.Stream(
        samplerate=SAMPLE_RATE,
        blocksize=FRAME_SAMPLES,
        dtype="float32",
        channels=1,
        callback=callback,
    ):
        try:
            while True:
                time.sleep(0.1)
        except KeyboardInterrupt:
            print("Stopped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ClearCap audio pipeline")
    parser.add_argument("--demo", metavar="INPUT.wav", help="process a WAV file offline")
    parser.add_argument("--out", metavar="OUTPUT.wav", default="clean.wav")
    args = parser.parse_args()

    if args.demo:
        demo_wav(args.demo, args.out)
    else:
        realtime_stream()
