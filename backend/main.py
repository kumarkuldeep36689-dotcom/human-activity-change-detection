"""
FastAPI Backend Application
Exposes endpoints for listing presets, running the AI change detection pipeline,
and retrieving report and image outputs. Serves the interactive frontend.
"""

import os
import json
import uuid
import time
import cv2
import numpy as np
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Core pipeline imports
from backend.models.change_detector import ChangeDetectionEngine
from backend.core.preprocessing import RadiometricPreprocessor
from backend.core.registration import ImageRegistration
from backend.core.vectorization import GeospatialVectorization
from backend.core.statistics import ActivityStatisticsEngine
from backend.core.pdf_report import PDFReportGenerator
from backend.core.database import save_analysis_run_to_postgis # To be implemented

app = FastAPI(
    title="Human Activity Change Detection API",
    description="AI and Multispectral Fusion Satellite Image Change Detection Engine",
    version="1.0.0"
)

# Enable CORS for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Output directories setup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
IMAGES_DIR = os.path.join(OUTPUTS_DIR, "images")
GEOJSON_DIR = os.path.join(OUTPUTS_DIR, "geojson")
REPORTS_DIR = os.path.join(OUTPUTS_DIR, "reports")

for d in [OUTPUTS_DIR, IMAGES_DIR, GEOJSON_DIR, REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

# Mount outputs directory to serve images and reports
app.mount("/outputs", StaticFiles(directory=OUTPUTS_DIR), name="outputs")

# Initialize AI engine
print("Initializing Change Detection Engine (Siamese U-Net)...")
engine = ChangeDetectionEngine()
print("Engine initialized successfully.")

# Helper function to convert Hex color to BGR tuple
def hex_to_rgb(hex_str: str) -> tuple:
    hex_str = hex_str.lstrip('#')
    if len(hex_str) == 8: # RGBA
        hex_str = hex_str[:6]
    return tuple(int(hex_str[i:i+2], 16) for i in (0, 2, 4))

def create_change_overlay(img: np.ndarray, class_map: np.ndarray, classes_def: dict) -> np.ndarray:
    """Creates a beautiful semi-transparent overlay of the change categories on T2 image."""
    overlay = img.copy()
    for class_idx, class_info in classes_def.items():
        if class_idx == 0:
            continue
        mask = (class_map == class_idx)
        if not np.any(mask):
            continue
        color_rgb = hex_to_rgb(class_info["color"])
        # Draw on overlay (RGB format)
        overlay[mask] = color_rgb
    
    # Alpha blend: 60% original image, 40% color overlay
    blended = cv2.addWeighted(img, 0.6, overlay, 0.4, 0)
    return blended

@app.get("/api/health")
def health_check():
    return {"status": "healthy", "engine": "Siamese U-Net + Spectral Fusion", "device": str(engine.device)}

@app.get("/api/presets")
def get_presets():
    presets_dir = os.path.join(BASE_DIR, "backend", "data", "presets")
    if not os.path.exists(presets_dir):
        return []
    
    presets = []
    for d in os.listdir(presets_dir):
        meta_path = os.path.join(presets_dir, d, "metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                presets.append(json.load(f))
    return presets

@app.get("/api/presets/{preset_id}")
def get_preset_by_id(preset_id: str):
    presets_dir = os.path.join(BASE_DIR, "backend", "data", "presets", preset_id)
    if not os.path.exists(presets_dir):
        raise HTTPException(status_code=404, detail="Preset not found")
    
    meta_path = os.path.join(presets_dir, "metadata.json")
    if not os.path.exists(meta_path):
        raise HTTPException(status_code=404, detail="Preset metadata missing")
        
    with open(meta_path, "r") as f:
        meta = json.load(f)
        
    return {
        "metadata": meta,
        "t1_url": f"/api/presets/{preset_id}/t1",
        "t2_url": f"/api/presets/{preset_id}/t2"
    }

@app.get("/api/presets/{preset_id}/t1")
def get_preset_t1(preset_id: str):
    img_path = os.path.join(BASE_DIR, "backend", "data", "presets", preset_id, "t1.png")
    if not os.path.exists(img_path):
        raise HTTPException(status_code=404, detail="Preset T1 image missing")
    return FileResponse(img_path)

@app.get("/api/presets/{preset_id}/t2")
def get_preset_t2(preset_id: str):
    img_path = os.path.join(BASE_DIR, "backend", "data", "presets", preset_id, "t2.png")
    if not os.path.exists(img_path):
        raise HTTPException(status_code=404, detail="Preset T2 image missing")
    return FileResponse(img_path)

@app.post("/api/analyze")
async def analyze(
    preset_id: Optional[str] = Form(None),
    sensitivity: float = Form(0.5),
    min_confidence: float = Form(0.55),
    gsd_meters: float = Form(10.0),
    bounds: Optional[str] = Form(None), # JSON string of [min_lat, min_lon, max_lat, max_lon]
    image_t1: Optional[UploadFile] = File(None),
    image_t2: Optional[UploadFile] = File(None)
):
    try:
        run_id = str(uuid.uuid4())[:8]
        timestamp = int(time.time())
        metadata = {
            "name": "Custom Upload",
            "date_t1": "Past T1",
            "date_t2": "Present T2",
            "sensor": "High Resolution Sensor",
            "gsd_meters": gsd_meters,
            "bounds": [12.9200, 77.6200, 12.9800, 77.6900] # Default
        }

        # 1. Load Images (T1, T2)
        if preset_id:
            presets_dir = os.path.join(BASE_DIR, "backend", "data", "presets", preset_id)
            if not os.path.exists(presets_dir):
                raise HTTPException(status_code=400, detail=f"Preset {preset_id} does not exist.")
            
            with open(os.path.join(presets_dir, "metadata.json"), "r") as f:
                metadata = json.load(f)
                
            img_t1_path = os.path.join(presets_dir, "t1.png")
            img_t2_path = os.path.join(presets_dir, "t2.png")
            
            img_t1 = cv2.imread(img_t1_path)
            img_t2 = cv2.imread(img_t2_path)
            
            if img_t1 is None or img_t2 is None:
                raise HTTPException(status_code=500, detail="Failed to load preset images.")
                
            # Convert BGR from cv2.imread to RGB for the engine
            img_t1 = cv2.cvtColor(img_t1, cv2.COLOR_BGR2RGB)
            img_t2 = cv2.cvtColor(img_t2, cv2.COLOR_BGR2RGB)
            
            gsd_meters = metadata.get("gsd_meters", gsd_meters)
            bounds_list = metadata.get("bounds", metadata["bounds"])
            
        else:
            if not image_t1 or not image_t2:
                raise HTTPException(status_code=400, detail="Either preset_id or both image_t1 and image_t2 are required.")
            
            # Read files
            bytes_t1 = await image_t1.read()
            bytes_t2 = await image_t2.read()
            
            nparr_t1 = np.frombuffer(bytes_t1, np.uint8)
            nparr_t2 = np.frombuffer(bytes_t2, np.uint8)
            
            raw_t1 = cv2.imdecode(nparr_t1, cv2.IMREAD_COLOR)
            raw_t2 = cv2.imdecode(nparr_t2, cv2.IMREAD_COLOR)
            
            if raw_t1 is None or raw_t2 is None:
                raise HTTPException(status_code=400, detail="Invalid uploaded image files.")
                
            img_t1 = cv2.cvtColor(raw_t1, cv2.COLOR_BGR2RGB)
            img_t2 = cv2.cvtColor(raw_t2, cv2.COLOR_BGR2RGB)
            
            if bounds:
                bounds_list = json.loads(bounds)
            else:
                bounds_list = metadata["bounds"]
                
            metadata["bounds"] = bounds_list

        # 2. Image Registration (SIFT/ORB Spatial Co-Registration)
        print(f"[{run_id}] Performing sub-pixel image registration...")
        aligned_t2, H, reg_score = ImageRegistration.align_images(img_t1, img_t2)
        print(f"[{run_id}] Registration completed. Alignment Quality: {reg_score:.3f}")

        # 3. Radiometric Preprocessing (CLAHE + Histogram Matching)
        print(f"[{run_id}] Applying radiometric preprocessing...")
        prep_t1, prep_t2 = RadiometricPreprocessor.preprocess_pair(img_t1, aligned_t2)

        # 4. Run AI Change Detection Model
        print(f"[{run_id}] Executing AI change detection inference...")
        results = engine.analyze(prep_t1, prep_t2, sensitivity=sensitivity, min_confidence=min_confidence)
        
        class_map = results["class_map"]
        confidence_map = results["confidence_map"]
        classes_def = results["classes_def"]
        spectral_shifts = results["spectral_shifts"]

        # 5. Geospatial Vectorization (Raster Mask to GeoJSON)
        print(f"[{run_id}] Vectorizing detected change masks...")
        geovect = GeospatialVectorization(bounds=tuple(bounds_list), gsd_meters=gsd_meters)
        geojson_data = geovect.mask_to_geojson(class_map, confidence_map, classes_def)

        # 6. Calculate KPIs and Statistics
        print(f"[{run_id}] Compiling statistics...")
        img_h, img_w = img_t1.shape[:2]
        total_scene_area_sqm = img_h * img_w * (gsd_meters ** 2)
        stats = ActivityStatisticsEngine.calculate_statistics(
            geojson_data, total_scene_area_sqm, spectral_shifts, reg_score
        )

        # 7. Generate change overlay and save output images
        change_overlay = create_change_overlay(aligned_t2, class_map, classes_def)
        
        # Save files for serving (convert to BGR for cv2.imwrite)
        t1_save_name = f"t1_{run_id}_{timestamp}.png"
        t2_save_name = f"t2_{run_id}_{timestamp}.png"
        overlay_save_name = f"overlay_{run_id}_{timestamp}.png"
        geojson_save_name = f"changes_{run_id}_{timestamp}.geojson"
        report_save_name = f"report_{run_id}_{timestamp}.pdf"

        cv2.imwrite(os.path.join(IMAGES_DIR, t1_save_name), cv2.cvtColor(img_t1, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(IMAGES_DIR, t2_save_name), cv2.cvtColor(aligned_t2, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(IMAGES_DIR, overlay_save_name), cv2.cvtColor(change_overlay, cv2.COLOR_RGB2BGR))

        # Save GeoJSON
        geojson_path = os.path.join(GEOJSON_DIR, geojson_save_name)
        with open(geojson_path, "w") as f:
            json.dump(geojson_data, f, indent=4)

        # 8. Generate Audit PDF Report
        print(f"[{run_id}] Generating PDF Audit Report...")
        report_path = os.path.join(REPORTS_DIR, report_save_name)
        PDFReportGenerator.generate_report(
            report_path, metadata, stats, img_t1, aligned_t2, change_overlay
        )

        # Clean up temporary composite file created by PDFReportGenerator
        temp_comp = os.path.join(REPORTS_DIR, "temp_pdf_composite.jpg")
        if os.path.exists(temp_comp):
            os.remove(temp_comp)

        # 9. Save to Database (PostgreSQL/PostGIS) if configured
        save_msg = "Skipped (PostGIS not connected)"
        try:
            db_success = save_analysis_run_to_postgis(run_id, metadata, stats, geojson_data)
            if db_success:
                save_msg = "Successfully stored run and geometries"
        except Exception as db_err:
            save_msg = f"Failed: {str(db_err)}"

        print(f"[{run_id}] Pipeline completed successfully. Database Status: {save_msg}")

        return JSONResponse(content={
            "run_id": run_id,
            "metadata": metadata,
            "statistics": stats,
            "geojson": geojson_data,
            "image_t1_url": f"/outputs/images/{t1_save_name}",
            "image_t2_url": f"/outputs/images/{t2_save_name}",
            "change_overlay_url": f"/outputs/images/{overlay_save_name}",
            "geojson_url": f"/outputs/geojson/{geojson_save_name}",
            "report_url": f"/outputs/reports/{report_save_name}",
            "database_status": save_msg
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.get("/")
def get_dashboard():
    dashboard_path = os.path.join(BASE_DIR, "frontend", "index.html")
    if not os.path.exists(dashboard_path):
        return HTMLResponse("Frontend index.html not found.", status_code=404)
    return FileResponse(dashboard_path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
