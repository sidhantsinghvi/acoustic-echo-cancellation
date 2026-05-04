"""
Lightweight energy-based Voice Activity Detector.

For a wearable pipeline (always-on mic) you need to gate processing so the
echo canceller and noise suppressor don't chase ghosts during silence.
"""

import numpy as np
from collections import deque


class EnergyVAD:
    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        hangover_ms: int = 200,
        threshold_db: float = -40.0,
    ):
        self.sr = sample_rate
        self.frame_samples = int(sample_rate * frame_ms / 1000)
        self.hangover_frames = int(hangover_ms / frame_ms)
        self.threshold = 10 ** (threshold_db / 20)
        self._hangover = 0
        self._smoothed_energy = 0.0

    def is_speech(self, frame: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
        # Smooth the energy estimate
        self._smoothed_energy = 0.8 * self._smoothed_energy + 0.2 * rms

        if self._smoothed_energy > self.threshold:
            self._hangover = self.hangover_frames
            return True
        if self._hangover > 0:
            self._hangover -= 1
            return True
        return False
