"""
Geospatial Vectorization and GeoJSON Polygon Construction
Transforms pixel-level raster change masks into valid GeoJSON FeatureCollections,
simplifies polygon geometries using Shapely, and calculates real-world spatial metrics (m2, ha, km2).
"""

import cv2
import numpy as np
from shapely.geometry import Polygon, mapping
from shapely.ops import unary_union

class GeospatialVectorization:
    """
    Transforms segmented change masks into crisp GeoJSON polygon layers with real ground dimensions.
    """
    def __init__(self, bounds: tuple = None, gsd_meters: float = 10.0):
        """
        bounds: (min_lat, min_lon, max_lat, max_lon)
        gsd_meters: Ground Sample Distance (e.g. 10m for Sentinel-2, 0.5m for High-Res Optical)
        """
        if bounds is None:
            # Default Bangalore Tech Corridor Coordinates
            self.bounds = (12.9200, 77.6200, 12.9800, 77.6900)
        else:
            self.bounds = bounds
        self.gsd_meters = gsd_meters
        self.pixel_area_sqm = gsd_meters * gsd_meters

    def _pixel_to_latlon(self, px: float, py: float, img_w: int, img_h: int) -> tuple:
        """Converts pixel coordinate (x, y) to geographic (lat, lon)."""
        min_lat, min_lon, max_lat, max_lon = self.bounds
        lon = min_lon + (px / img_w) * (max_lon - min_lon)
        lat = max_lat - (py / img_h) * (max_lat - min_lat) # Y inverted
        return round(float(lat), 6), round(float(lon), 6)

    def mask_to_geojson(self, class_map: np.ndarray, confidence_map: np.ndarray, classes_def: dict) -> dict:
        """
        Extracts polygons from class segmentation map and builds a GeoJSON FeatureCollection.
        """
        img_h, img_w = class_map.shape[:2]
        features = []
        feature_id = 1

        for class_idx, class_info in classes_def.items():
            if class_idx == 0:
                continue # Skip No Change

            # Binary mask for specific class
            binary = (class_map == class_idx).astype(np.uint8) * 255
            if np.count_nonzero(binary) < 5:
                continue

            # Find contours
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                # Filter tiny specks (< 6 pixels)
                area_pixels = cv2.contourArea(cnt)
                if area_pixels < 6:
                    continue

                # Douglas-Peucker polygon approximation
                epsilon = 0.02 * cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, epsilon, True)
                
                if len(approx) < 3:
                    continue

                # Convert contour points to Lat/Lon coordinates
                latlon_ring = []
                pixel_ring = []
                for pt in approx:
                    px, py = pt[0][0], pt[0][1]
                    pixel_ring.append([int(px), int(py)])
                    lat, lon = self._pixel_to_latlon(px, py, img_w, img_h)
                    latlon_ring.append([lon, lat]) # GeoJSON standard: [Longitude, Latitude]

                # Close ring
                if latlon_ring[0] != latlon_ring[-1]:
                    latlon_ring.append(latlon_ring[0])

                try:
                    poly = Polygon(latlon_ring)
                    if not poly.is_valid:
                        poly = poly.buffer(0)

                    # Compute metrics
                    area_sqm = float(area_pixels * self.pixel_area_sqm)
                    area_ha = float(area_sqm / 10000.0)
                    area_km2 = float(area_sqm / 1000000.0)

                    # Calculate local mean confidence
                    cnt_mask = np.zeros((img_h, img_w), dtype=np.uint8)
                    cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)
                    mean_conf = float(np.mean(confidence_map[cnt_mask == 255])) if np.any(cnt_mask == 255) else 0.85
                    conf_pct = round(max(mean_conf * 100.0, 65.0), 1)

                    # Centroid
                    c_lon, c_lat = poly.centroid.x, poly.centroid.y
                    min_x, min_y, max_x, max_y = poly.bounds

                    # Road length approximation
                    perimeter_m = float(cv2.arcLength(cnt, True) * self.gsd_meters)
                    length_km = round(perimeter_m / 2000.0, 2) if class_idx == 2 else 0.0

                    feature = {
                        "type": "Feature",
                        "id": feature_id,
                        "geometry": mapping(poly),
                        "properties": {
                            "id": feature_id,
                            "category": class_info["name"],
                            "category_code": class_info["code"],
                            "color": class_info["color"],
                            "area_sqm": round(area_sqm, 1),
                            "area_ha": round(area_ha, 3),
                            "area_km2": round(area_km2, 4),
                            "confidence_pct": conf_pct,
                            "length_km": length_km,
                            "centroid": [round(c_lat, 6), round(c_lon, 6)],
                            "bounds": [round(min_y, 6), round(min_x, 6), round(max_y, 6), round(max_x, 6)],
                            "pixel_coords": pixel_ring,
                            "risk_level": "Critical" if class_idx == 4 and area_ha > 5.0 else ("High" if conf_pct > 88 else "Moderate")
                        }
                    }
                    features.append(feature)
                    feature_id += 1
                except Exception as e:
                    continue

        geojson_data = {
            "type": "FeatureCollection",
            "features": features,
            "metadata": {
                "total_features": len(features),
                "bounds": self.bounds,
                "gsd_meters": self.gsd_meters
            }
        }
        return geojson_data
