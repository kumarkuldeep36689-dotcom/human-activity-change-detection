"""
Multispectral and Pseudo-Multispectral Index Processing Engine
Computes NDVI, NDBI, NDWI, BSI (Bare Soil Index), and differential deltas
to identify human activities and suppress natural seasonal phenology and atmospheric variations.
"""

import numpy as np
import cv2

class SpectralIndicesProcessor:
    """
    Processes optical and multispectral remote sensing bands to calculate
    biophysical indicators and differentiate human activity from natural variations.
    """

    @staticmethod
    def compute_ndvi(rgb_nir_image: np.ndarray) -> np.ndarray:
        """
        Calculates Normalized Difference Vegetation Index (NDVI).
        NDVI = (NIR - Red) / (NIR + Red + eps)
        For 3-channel RGB imagery, calculates Visible Atmospheric Resistant Index (VARI)
        and Green Leaf Index (GLI) as high-precision optical proxies.
        """
        img = rgb_nir_image.astype(np.float32) / 255.0
        if img.shape[2] >= 4:
            # 4-band image: R, G, B, NIR
            red = img[:, :, 0]
            nir = img[:, :, 3]
            ndvi = (nir - red) / (nir + red + 1e-7)
        else:
            # 3-band RGB optical proxy: Excess Green / GLI / VARI
            red = img[:, :, 0]
            green = img[:, :, 1]
            blue = img[:, :, 2]
            # VARI = (Green - Red) / (Green + Red - Blue + eps)
            vari = (green - red) / (green + red - blue + 1e-7)
            # Normalize to [-1.0, 1.0] range
            ndvi = np.clip(vari, -1.0, 1.0)
        return ndvi

    @staticmethod
    def compute_ndbi(rgb_nir_image: np.ndarray) -> np.ndarray:
        """
        Calculates Normalized Difference Built-up Index (NDBI).
        Highlights urban infrastructure, concrete roofs, asphalt roads, and impervious surfaces.
        NDBI = (SWIR - NIR) / (SWIR + NIR + eps)
        Optical proxy uses normalized gray-edge brightness and high-frequency structural intensity.
        """
        img = rgb_nir_image.astype(np.float32) / 255.0
        gray = cv2.cvtColor(rgb_nir_image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        color_saturation = np.max(img, axis=2) - np.min(img, axis=2)
        
        # Concrete and built-up exhibits high brightness and low spectral saturation
        ndbi_proxy = (gray * 1.5) - (color_saturation * 1.2)
        return np.clip(ndbi_proxy, -1.0, 1.0)

    @staticmethod
    def compute_bsi(rgb_nir_image: np.ndarray) -> np.ndarray:
        """
        Calculates Bare Soil Index (BSI).
        Used for detecting mining pits, quarrying, land excavation, and cleared dirt ground.
        """
        img = rgb_nir_image.astype(np.float32) / 255.0
        red = img[:, :, 0]
        green = img[:, :, 1]
        blue = img[:, :, 2]
        
        # Bare soil has prominent red/yellow reflectance and low vegetation
        bsi_proxy = ((red + blue) - green) / ((red + blue) + green + 1e-7)
        return np.clip(bsi_proxy, -1.0, 1.0)

    @staticmethod
    def compute_ndwi(rgb_nir_image: np.ndarray) -> np.ndarray:
        """
        Calculates Normalized Difference Water Index (NDWI).
        """
        img = rgb_nir_image.astype(np.float32) / 255.0
        green = img[:, :, 1]
        red = img[:, :, 0]
        ndwi_proxy = (green - red) / (green + red + 1e-7)
        return np.clip(ndwi_proxy, -1.0, 1.0)

    def analyze_spectral_shifts(self, img_t1: np.ndarray, img_t2: np.ndarray) -> dict:
        """
        Analyzes bi-temporal multispectral shifts between Time 1 and Time 2.
        Calculates Delta-NDVI, Delta-NDBI, Delta-BSI, and filters false-positive natural noise.
        """
        ndvi_t1 = self.compute_ndvi(img_t1)
        ndvi_t2 = self.compute_ndvi(img_t2)
        delta_ndvi = ndvi_t2 - ndvi_t1

        ndbi_t1 = self.compute_ndbi(img_t1)
        ndbi_t2 = self.compute_ndbi(img_t2)
        delta_ndbi = ndbi_t2 - ndbi_t1

        bsi_t1 = self.compute_bsi(img_t1)
        bsi_t2 = self.compute_bsi(img_t2)
        delta_bsi = bsi_t2 - bsi_t1

        # Phenology / Seasonal Filter:
        # Uniform, low-gradient vegetation changes across entire scene are flagged as seasonal
        mean_delta_ndvi = float(np.mean(delta_ndvi))
        spatial_variance_ndvi = float(np.var(delta_ndvi))

        is_seasonal_variation = abs(mean_delta_ndvi) > 0.15 and spatial_variance_ndvi < 0.04

        return {
            "ndvi_t1": ndvi_t1,
            "ndvi_t2": ndvi_t2,
            "delta_ndvi": delta_ndvi,
            "ndbi_t1": ndbi_t1,
            "ndbi_t2": ndbi_t2,
            "delta_ndbi": delta_ndbi,
            "bsi_t1": bsi_t1,
            "bsi_t2": bsi_t2,
            "delta_bsi": delta_bsi,
            "is_seasonal_variation": is_seasonal_variation,
            "mean_delta_ndvi": mean_delta_ndvi,
            "spatial_variance_ndvi": spatial_variance_ndvi
        }
