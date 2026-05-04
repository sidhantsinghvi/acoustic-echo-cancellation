"""
Adaptive Least Mean Squares (LMS) filter for acoustic echo cancellation.

The reference signal is the loudspeaker output (known). The mic picks up
a mix of the user's voice + the echo of that speaker. The LMS filter
models the echo path and subtracts it frame-by-frame.
"""

import numpy as np


class LMSFilter:
    def __init__(self, filter_len: int = 512, step_size: float = 0.005):
        self.w = np.zeros(filter_len)
        self.buf = np.zeros(filter_len)
        self.mu = step_size

    def process(self, ref_frame: np.ndarray, mic_frame: np.ndarray) -> np.ndarray:
        out = np.empty_like(mic_frame)
        for i, (r, m) in enumerate(zip(ref_frame, mic_frame)):
            # Shift reference into buffer
            self.buf = np.roll(self.buf, 1)
            self.buf[0] = r

            # Echo estimate and error
            echo_est = np.dot(self.w, self.buf)
            err = m - echo_est

            # Normalised LMS weight update
            power = np.dot(self.buf, self.buf) + 1e-8
            self.w += (2 * self.mu / power) * err * self.buf
            out[i] = err
        return out
