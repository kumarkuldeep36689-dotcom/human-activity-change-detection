"""
Integration Test Suite for Human Activity Change Detection Pipeline
Exercises all core components including registration, preprocessing, AI engine,
vectorization, stats compilation, and PDF report creation on synthetic presets.
"""

import os
import sys
import unittest
import numpy as np
import cv2
import json

# Add project root to path for imports
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from backend.models.change_detector import ChangeDetectionEngine
from backend.core.preprocessing import RadiometricPreprocessor
from backend.core.registration import ImageRegistration
from backend.core.vectorization import GeospatialVectorization
from backend.core.statistics import ActivityStatisticsEngine
from backend.core.pdf_report import PDFReportGenerator

class TestChangeDetectionPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Prepares environment and loads the Bengaluru preset for testing."""
        cls.presets_dir = os.path.join(BASE_DIR, "backend", "data", "presets", "bengaluru")
        
        # Verify presets exist (if not, generate them)
        if not os.path.exists(cls.presets_dir):
            print("Presets not found during setup. Triggering generator...")
            from backend.data.generate_presets import main as gen_main
            gen_main()
            
        cls.t1_path = os.path.join(cls.presets_dir, "t1.png")
        cls.t2_path = os.path.join(cls.presets_dir, "t2.png")
        cls.meta_path = os.path.join(cls.presets_dir, "metadata.json")

        cls.assertTrue(os.path.exists(cls.t1_path), "T1 image not found")
        cls.assertTrue(os.path.exists(cls.t2_path), "T2 image not found")
        cls.assertTrue(os.path.exists(cls.meta_path), "Metadata not found")

        with open(cls.meta_path, "r") as f:
            cls.metadata = json.load(f)

        # Load images (convert to RGB format for pipeline)
        raw_t1 = cv2.imread(cls.t1_path)
        raw_t2 = cv2.imread(cls.t2_path)
        cls.img_t1 = cv2.cvtColor(raw_t1, cv2.COLOR_BGR2RGB)
        cls.img_t2 = cv2.cvtColor(raw_t2, cv2.COLOR_BGR2RGB)

    def test_01_image_registration(self):
        """Verifies that the registration module successfully aligns shifted T2 back to T1."""
        print("\n--- Testing Image Registration ---")
        aligned_t2, H, score = ImageRegistration.align_images(self.img_t1, self.img_t2)
        
        self.assertEqual(aligned_t2.shape, self.img_t1.shape, "Aligned image shape mismatch")
        self.assertEqual(H.shape, (3, 3), "Homography matrix shape must be 3x3")
        self.assertGreater(score, 0.70, f"Alignment quality score is too low: {score}")
        print(f"Alignment Score: {score:.4f}")
        
        # Save aligned image to class variable for later stages
        self.__class__.aligned_t2 = aligned_t2
        self.__class__.reg_score = score

    def test_02_radiometric_preprocessing(self):
        """Verifies CLAHE and histogram matching normalize bi-temporal pairs."""
        print("\n--- Testing Preprocessing ---")
        prep_t1, prep_t2 = RadiometricPreprocessor.preprocess_pair(self.img_t1, self.aligned_t2)
        
        self.assertEqual(prep_t1.shape, self.img_t1.shape)
        self.assertEqual(prep_t2.shape, self.aligned_t2.shape)
        self.assertEqual(prep_t1.dtype, np.uint8)
        self.assertEqual(prep_t2.dtype, np.uint8)
        print("Radiometric pre-processing completed successfully.")
        
        self.__class__.prep_t1 = prep_t1
        self.__class__.prep_t2 = prep_t2

    def test_03_engine_analysis(self):
        """Verifies Siamese model inference and spectral index fusion."""
        print("\n--- Testing AI Engine Analysis ---")
        engine = ChangeDetectionEngine()
        results = engine.analyze(self.prep_t1, self.prep_t2, sensitivity=0.5, min_confidence=0.55)
        
        self.assertIn("binary_mask", results)
        self.assertIn("class_map", results)
        self.assertIn("confidence_map", results)
        self.assertIn("spectral_shifts", results)
        
        # Verify shape integrity
        h, w = self.prep_t1.shape[:2]
        self.assertEqual(results["binary_mask"].shape, (h, w))
        self.assertEqual(results["class_map"].shape, (h, w))
        self.assertEqual(results["confidence_map"].shape, (h, w))
        
        # Verify that changes were detected
        changed_pixels = np.count_nonzero(results["binary_mask"])
        self.assertGreater(changed_pixels, 0, "No changes detected in Bengaluru preset")
        print(f"Detected {changed_pixels} changed pixels out of {h*w}.")
        
        self.__class__.analysis_results = results

    def test_04_vectorization(self):
        """Verifies raster change masks are converted to valid GeoJSON Features."""
        print("\n--- Testing Geospatial Vectorization ---")
        bounds = tuple(self.metadata["bounds"])
        gsd = self.metadata["gsd_meters"]
        
        geovect = GeospatialVectorization(bounds=bounds, gsd_meters=gsd)
        geojson = geovect.mask_to_geojson(
            self.analysis_results["class_map"],
            self.analysis_results["confidence_map"],
            self.analysis_results["classes_def"]
        )
        
        self.assertEqual(geojson["type"], "FeatureCollection")
        self.assertGreater(len(geojson["features"]), 0, "GeoJSON features list is empty")
        
        # Validate first feature shape and properties
        first_feat = geojson["features"][0]
        self.assertEqual(first_feat["type"], "Feature")
        self.assertIn("geometry", first_feat)
        self.assertIn("properties", first_feat)
        self.assertIn("category", first_feat["properties"])
        self.assertIn("area_sqm", first_feat["properties"])
        print(f"Generated {len(geojson['features'])} change vector polygons in GeoJSON format.")
        
        self.__class__.geojson_data = geojson

    def test_05_statistics_compilation(self):
        """Verifies aggregation of KPIs, hotspots, and AI BRIEFING."""
        print("\n--- Testing Statistics Compilation ---")
        h, w = self.img_t1.shape[:2]
        gsd = self.metadata["gsd_meters"]
        total_area = h * w * (gsd ** 2)
        
        stats = ActivityStatisticsEngine.calculate_statistics(
            self.geojson_data, total_area, self.analysis_results["spectral_shifts"], self.reg_score
        )
        
        self.assertIn("core_answers", stats)
        self.assertIn("ai_executive_briefing", stats)
        
        core = stats["core_answers"]
        self.assertIn("what", core)
        self.assertIn("where", core)
        self.assertIn("how_much", core)
        self.assertIn("confidence", core)
        
        # Validate specific metric structures
        self.assertGreater(core["how_much"]["total_changed_sqm"], 0.0)
        self.assertGreater(core["confidence"]["overall_confidence_pct"], 50.0)
        print("AI Briefing:")
        print(f" > {stats['ai_executive_briefing']}")
        
        self.__class__.stats = stats

    def test_06_pdf_report_generation(self):
        """Verifies ReportLab compiled PDF document."""
        print("\n--- Testing PDF Report Generation ---")
        outputs_dir = os.path.join(BASE_DIR, "outputs")
        pdf_path = os.path.join(outputs_dir, "test_audit_report.pdf")
        
        # Create dummy overlay
        overlay = self.img_t2.copy() # dummy
        
        report_file = PDFReportGenerator.generate_report(
            pdf_path, self.metadata, self.stats, self.img_t1, self.aligned_t2, overlay
        )
        
        self.assertTrue(os.path.exists(report_file), "PDF file was not created")
        self.assertGreater(os.path.getsize(report_file), 1000, "PDF file is too small / empty")
        print(f"PDF audit report successfully generated at {report_file}")
        
        # Cleanup test output PDF
        if os.path.exists(report_file):
            os.remove(report_file)
        # Cleanup temporary composite image
        temp_comp = os.path.join(outputs_dir, "temp_pdf_composite.jpg")
        if os.path.exists(temp_comp):
            os.remove(temp_comp)

if __name__ == "__main__":
    unittest.main()
