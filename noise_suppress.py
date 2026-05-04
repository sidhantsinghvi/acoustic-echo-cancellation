"""
Spectral subtraction noise suppressor.

Estimates the noise floor during non-speech frames (using a simple
energy threshold) and subtracts it from every frame's magnitude spectrum.
A spectral floor (beta) prevents musical noise artefacts.
"""

import numpy as np


class SpectralSubtractor:
    def __init__(
        self,
        frame_size: int = 512,
        alpha: float = 2.0,   # over-subtraction factor
        beta: float = 0.02,   # spectral floor relative to input
        noise_tau: float = 0.98,  # noise estimate smoothing
        voice_threshold: float = 0.02,
    ):
        self.n = frame_size
        self.alpha = alpha
        self.beta = beta
        self.tau = noise_tau
        self.thresh = voice_threshold
        self.noise_est: np.ndarray | None = None

    def _is_noise_frame(self, frame: np.ndarray) -> bool:
        return float(np.mean(frame ** 2)) < self.thresh

    def process(self, frame: np.ndarray) -> np.ndarray:
        spectrum = np.fft.rfft(frame, n=self.n)
        mag = np.abs(spectrum)
        phase = np.angle(spectrum)

        if self.noise_est is None:
            self.noise_est = mag.copy()
            return frame

        # Update noise estimate only on quiet frames
        if self._is_noise_frame(frame):
            self.noise_est = self.tau * self.noise_est + (1 - self.tau) * mag

        # Spectral subtraction with floor
        suppressed = mag - self.alpha * self.noise_est
        floor = self.beta * mag
        suppressed = np.maximum(suppressed, floor)

        out_spectrum = suppressed * np.exp(1j * phase)
        out = np.fft.irfft(out_spectrum, n=self.n)
        return out.astype(frame.dtype)
