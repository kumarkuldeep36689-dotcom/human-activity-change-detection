# 🛰️ Human Activity Change Detection

An AI-based satellite image analysis system designed to identify, classify, and quantify landscape modifications caused by human activities (anthropogenic transformation).

The system compares bi-temporal satellite images of the same geographical area captured at different times and uses deep learning + multispectral indices fusion to map and report changes.

---

## 🎯 Features

*   **Sub-Pixel Co-Registration**: Automated spatial alignment using SIFT/ORB feature matching and RANSAC homography estimation to eliminate sensor displacement noise.
*   **Radiometric Preprocessing**: Contrast Limited Adaptive Histogram Equalization (CLAHE) and histogram matching to normalize differences in solar illumination and sensor gains.
*   **Siamese U-Net Deep Learning Model**: A bi-temporal deep CNN extracting spatial-spectral embeddings to recognize structural modifications while ignoring seasonal or natural variations.
*   **Spectral Physics Fusion**: Computes change shifts in biophysical indexes:
    *   **NDVI** (Normalized Difference Vegetation Index) for canopy/vegetation loss.
    *   **NDBI** (Normalized Difference Built-up Index) for buildings, roads, and hardening.
    *   **BSI** (Bare Soil Index) for land excavation and mining.
*   **Geospatial Vectorization**: Converts raster changes directly to WGS84 GeoJSON polygons with real-world areas (in $m^2$, hectares, and $km^2$).
*   **Geospatial PDF Audit Certificates**: Generates publication-ready PDF reports with bi-temporal composite snapshots and tabular breakdowns of modifications.
*   **Database Integration**: Optional PostgreSQL + PostGIS integration for saving spatial vector geometries.

---

## 🛠️ Technology Stack

*   **Programming**: Python, React.js (CDN-loaded)
*   **AI/Deep Learning**: PyTorch, Siamese U-Net, Convolutional Attention
*   **Image Processing**: OpenCV, NumPy, SciPy, Scikit-Learn
*   **Geospatial**: Shapely, GeoJSON
*   **Reporting**: ReportLab
*   **Backend**: FastAPI, Uvicorn
*   **Frontend**: HTML5/CSS3/JavaScript (React, Tailwind CSS, Leaflet.js, Chart.js)
*   **Database (Optional)**: PostgreSQL + PostGIS

---

## 🚦 Quick Start Guide

### Prerequisites
Make sure Python 3.10+ is installed.

### Setup and Start
1.  **Clone the repository**:
    ```bash
    git clone https://github.com/kumarkuldeep36689-dotcom/human-activity-change-detection.git
    cd human-activity-change-detection
    ```
2.  **Start the server**:
    The root runner script will check/generate the synthetic preset datasets and start the FastAPI server:
    ```bash
    python run.py
    ```
3.  **Open the dashboard**:
    Navigate to [http://127.0.0.1:8000](http://127.0.0.1:8000) in your web browser.

---

## 🏞️ Included Scenario Presets

The platform includes three synthetic bi-temporal preset regions for immediate testing:
1.  **Bengaluru Urban Corridor (2020 → 2026)**: conversion of agricultural land into housing blocks, a warehouse district, and a new bypass highway.
2.  **Amazon Deforestation (2021 → 2026)**: illegal forest clearing branching off a new logging road.
3.  **Thar Desert Mining (2022 → 2026)**: excavation of open-cast quarry pits and bright waste dump piles.
