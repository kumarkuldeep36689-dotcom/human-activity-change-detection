"""
Radiometric Normalization and Image Preprocessing Module
Performs histogram matching, CLAHE contrast enhancement, and noise filtering
to harmonize solar illumination and atmospheric attenuation.
"""

import cv2
import numpy as np

class RadiometricPreprocessor:
    """
    Handles radiometric calibration and histogram matching between T1 and T2.
    """
    @staticmethod
    def match_histograms(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """
        Matches the cumulative distribution function (CDF) of source to reference.
        Balances seasonal illumination variations and sensor gains.
        """
        matched = np.zeros_like(source)
        for channel in range(source.shape[2]):
            s_chan = source[:, :, channel]
            r_chan = reference[:, :, channel]

            # Compute histograms and CDFs
            s_hist, _ = np.histogram(s_chan.flatten(), 256, [0, 256])
            r_hist, _ = np.histogram(r_chan.flatten(), 256, [0, 256])

            s_cdf = s_hist.cumsum()
            s_cdf = (s_cdf / s_cdf[-1]) * 255

            r_cdf = r_hist.cumsum()
            r_cdf = (r_cdf / r_cdf[-1]) * 255

            # Lookup table for histogram mapping
            lut = np.interp(s_cdf, r_cdf, np.arange(256))
            matched[:, :, channel] = cv2.LUT(s_chan, lut.astype(np.uint8))

        return matched

    @staticmethod
    def enhance_contrast(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
        """Applies Contrast Limited Adaptive Histogram Equalization (CLAHE) in LAB color space."""
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        return cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)

    @staticmethod
    def preprocess_pair(img_t1: np.ndarray, img_t2: np.ndarray) -> tuple:
        """Applies full radiometric pipeline to satellite image pair."""
        # 1. CLAHE enhancement
        enh_t1 = RadiometricPreprocessor.enhance_contrast(img_t1)
        enh_t2 = RadiometricPreprocessor.enhance_contrast(img_t2)

        # 2. Histogram matching
        matched_t2 = RadiometricPreprocessor.match_histograms(enh_t2, enh_t1)
        return enh_t1, matched_t2
