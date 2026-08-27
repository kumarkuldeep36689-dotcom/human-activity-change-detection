"""
Synthetic Satellite Imagery Preset Generator
Generates realistic, bi-temporal image pairs (T1 and T2) representing:
1. Bengaluru Urban Corridor (Urban sprawl, roads, new construction, vegetation loss)
2. Amazon Rainforest (Deforestation along logging roads)
3. Thar Desert (Mining excavations and dump zones)

Includes simulated registration offsets (rotation and translation) to test the alignment engine.
"""

import os
import json
import cv2
import numpy as np

def create_noise_texture(w, h, base_color, noise_std=15, blur_k=21):
    """Creates a textured background simulating terrain."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = base_color
    noise = np.random.normal(0, noise_std, (h, w, 3)).astype(np.float32)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (blur_k, blur_k), 0)
    return img

def introduce_misregistration(img, tx=3, ty=-2, angle=0.6):
    """Simulates satellite sensor translation and rotation offsets."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    M[0, 2] += tx
    M[1, 2] += ty
    warped = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return warped

def generate_bengaluru():
    """Generates Bengaluru urban sprawl preset."""
    print("Generating Bengaluru Urban Corridor preset...")
    w, h = 512, 512
    # T1 Base: Green vegetation background
    t1 = create_noise_texture(w, h, [46, 125, 50], noise_std=20, blur_k=31) # Rich green
    
    # Add minor T1 elements
    # Winding stream
    pts = np.array([[50, 0], [100, 120], [80, 250], [150, 380], [120, 512]], dtype=np.int32)
    cv2.polylines(t1, [pts], False, [25, 118, 210], 4) # Blue stream
    
    # Old roads
    cv2.line(t1, (0, 400), (512, 420), [120, 120, 120], 3)
    cv2.line(t1, (100, 0), (120, 512), [120, 120, 120], 2)
    
    # Tiny villages/farms
    for center in [(80, 100), (400, 150), (320, 380)]:
        cv2.circle(t1, center, 15, [180, 180, 170], -1)
        for i in range(3):
            rx = center[0] + np.random.randint(-15, 15)
            ry = center[1] + np.random.randint(-15, 15)
            cv2.rectangle(t1, (rx, ry), (rx+6, ry+6), [220, 220, 215], -1)

    # T2 Present: Copy T1, draw human-induced changes, and warp
    t2 = t1.copy()
    
    # 1. Road Development (Large bypass highway)
    cv2.line(t2, (0, 150), (512, 320), [80, 80, 80], 9) # Main asphalt
    cv2.line(t2, (0, 150), (512, 320), [245, 158, 11], 1) # Yellow center lane divider
    
    # 2. Industrial Expansion
    # Clear background vegetation first
    cv2.rectangle(t2, (260, 80), (450, 240), [141, 110, 99], -1) # Soil prep clearing (brown)
    # Add large warehouse structures
    cv2.rectangle(t2, (280, 100), (340, 150), [200, 200, 205], -1)
    cv2.rectangle(t2, (280, 100), (340, 150), [100, 100, 100], 1)
    cv2.rectangle(t2, (360, 110), (430, 160), [200, 200, 205], -1)
    cv2.rectangle(t2, (360, 110), (430, 160), [100, 100, 100], 1)
    cv2.rectangle(t2, (300, 170), (400, 220), [210, 210, 210], -1)
    cv2.rectangle(t2, (300, 170), (400, 220), [100, 100, 100], 1)
    
    # 3. New Buildings & Construction (Residential sprawl)
    # Clearing
    cv2.rectangle(t2, (50, 280), (180, 360), [160, 140, 115], -1) # Bare ground
    # Small concrete houses
    for x in range(60, 170, 22):
        for y in range(290, 350, 22):
            cv2.rectangle(t2, (x, y), (x+12, y+12), [240, 240, 240], -1)
            cv2.rectangle(t2, (x, y), (x+12, y+12), [120, 80, 80], 1) # reddish roofs
            
    # 4. Deforestation (Woodlands cut down for construction)
    # Cut down a circular forest zone on the left
    cv2.circle(t2, (100, 100), 40, [150, 110, 70], -1) # Deforested bare patch
    
    # Apply sensor shift/misregistration to T2
    t2_warped = introduce_misregistration(t2, tx=3, ty=-2, angle=0.6)
    
    return t1, t2_warped

def generate_amazon():
    """Generates Amazon canopy loss preset."""
    print("Generating Amazon Deforestation preset...")
    w, h = 512, 512
    # T1 Base: Dense rainforest canopy (Dark rich green)
    t1 = create_noise_texture(w, h, [27, 94, 32], noise_std=12, blur_k=25)
    
    # Large winding Amazonian river
    pts = np.array([[0, 80], [120, 100], [200, 200], [250, 350], [400, 420], [512, 450]], dtype=np.int32)
    cv2.polylines(t1, [pts], False, [13, 71, 161], 16) # Deep blue wide river
    cv2.polylines(t1, [pts], False, [21, 101, 192], 12)
    
    # T2 Present
    t2 = t1.copy()
    
    # 1. Logging Dirt Road (fishbone pattern starting)
    road_pts = np.array([[512, 50], [380, 120], [300, 250], [200, 450], [150, 512]], dtype=np.int32)
    cv2.polylines(t2, [road_pts], False, [141, 110, 99], 4) # Brown logging road
    
    # 2. Deforestation Patches (Fishbone layout clearings)
    # Clearing 1 (Large irregular patch)
    pts_clear1 = np.array([[380, 150], [450, 110], [480, 190], [410, 220], [360, 180]], dtype=np.int32)
    cv2.fillPoly(t2, [pts_clear1], [188, 170, 134]) # Dry soil / crop clearing
    
    # Clearing 2
    pts_clear2 = np.array([[260, 280], [210, 230], [150, 260], [200, 320]], dtype=np.int32)
    cv2.fillPoly(t2, [pts_clear2], [160, 130, 90]) # Deep mud soil bare ground
    
    # Clearing 3
    pts_clear3 = np.array([[220, 400], [260, 430], [240, 480], [180, 450]], dtype=np.int32)
    cv2.fillPoly(t2, [pts_clear3], [170, 140, 100])
    
    # Add a tiny farm/homestead in Clearing 1
    cv2.rectangle(t2, (410, 150), (420, 160), [230, 220, 210], -1)
    
    # Apply sensor shift/misregistration to T2
    t2_warped = introduce_misregistration(t2, tx=-2, ty=2, angle=-0.5)
    
    return t1, t2_warped

def generate_thar():
    """Generates Thar desert mining preset."""
    print("Generating Thar Desert Mining preset...")
    w, h = 512, 512
    # T1 Base: Sandy desert soil (Beige / sand color)
    t1 = create_noise_texture(w, h, [230, 200, 150], noise_std=10, blur_k=41)
    
    # Natural sand ridges
    for i in range(5):
        y = 50 + i * 100
        pts = np.array([[0, y], [150, y-20], [300, y+30], [512, y-10]], dtype=np.int32)
        cv2.polylines(t1, [pts], False, [210, 180, 130], 8) # slightly darker ridge
        
    t2 = t1.copy()
    
    # 1. Excavation Pit (Open cast mining quarry)
    # Draw oval steps of excavation
    center = (256, 256)
    for r in range(80, 20, -15):
        gray_val = 90 - r // 3
        # Concentric steps
        cv2.ellipse(t2, center, (r, int(r*0.75)), 30, 0, 360, [gray_val, gray_val, gray_val-10], -1)
        cv2.ellipse(t2, center, (r, int(r*0.75)), 30, 0, 360, [50, 50, 50], 1)
        
    # 2. Overburden Dump Site (Bright yellow/beige mineral stockpiles)
    pts_dump = np.array([[100, 120], [160, 100], [180, 160], [130, 190], [80, 150]], dtype=np.int32)
    cv2.fillPoly(t2, [pts_dump], [245, 222, 179]) # Wheat color pile
    cv2.polylines(t2, [pts_dump], True, [222, 184, 135], 2)
    
    # Dump 2
    pts_dump2 = np.array([[320, 350], [390, 320], [420, 390], [350, 420]], dtype=np.int32)
    cv2.fillPoly(t2, [pts_dump2], [244, 164, 96]) # Sandy brown dump pile
    
    # 3. Access tracks (Heavy truck tracks)
    cv2.line(t2, (512, 100), (256, 220), [180, 150, 110], 4)
    cv2.line(t2, (130, 150), (220, 240), [180, 150, 110], 3)
    
    # Apply sensor shift/misregistration to T2
    t2_warped = introduce_misregistration(t2, tx=1, ty=3, angle=0.4)
    
    return t1, t2_warped

def main():
    presets_dir = os.path.join(os.path.dirname(__file__), "presets")
    os.makedirs(presets_dir, exist_ok=True)
    
    presets_configs = [
        {
            "id": "bengaluru",
            "name": "Bengaluru Urban Corridor",
            "period": "2020 -> 2026",
            "date_t1": "2020-03-15",
            "date_t2": "2026-03-10",
            "bounds": [12.9200, 77.6200, 12.9800, 77.6900],
            "gsd_meters": 10.0,
            "sensor": "Sentinel-2 MSI",
            "description": "Rapid urban expansion, highway construction, and industrial development in the eastern IT corridor.",
            "generator": generate_bengaluru
        },
        {
            "id": "amazon",
            "name": "Amazon Deforestation",
            "period": "2021 -> 2026",
            "date_t1": "2021-07-22",
            "date_t2": "2026-08-05",
            "bounds": [-3.4200, -62.2500, -3.3600, -62.1800],
            "gsd_meters": 10.0,
            "sensor": "Sentinel-2 MSI",
            "description": "Rainforest canopy loss, logging roads, and illegal agricultural conversions in the Amazon basin.",
            "generator": generate_amazon
        },
        {
            "id": "thar",
            "name": "Thar Desert Mining",
            "period": "2022 -> 2026",
            "date_t1": "2022-10-05",
            "date_t2": "2026-04-18",
            "bounds": [26.2500, 72.6000, 26.3000, 72.6700],
            "gsd_meters": 5.0,
            "sensor": "Landsat-8 OLI",
            "description": "Open-cast mineral extraction, excavation pits, and dry waste dumps in the desert plains.",
            "generator": generate_thar
        }
    ]
    
    for config in presets_configs:
        preset_id = config["id"]
        target_dir = os.path.join(presets_dir, preset_id)
        os.makedirs(target_dir, exist_ok=True)
        
        # Run generator
        t1_img, t2_img = config["generator"]()
        
        # Save images
        cv2.imwrite(os.path.join(target_dir, "t1.png"), cv2.cvtColor(t1_img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(target_dir, "t2.png"), cv2.cvtColor(t2_img, cv2.COLOR_RGB2BGR))
        
        # Save metadata.json
        meta = {k: v for k, v in config.items() if k != "generator"}
        with open(os.path.join(target_dir, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=4)
            
        print(f"Preset '{preset_id}' saved successfully to {target_dir}.")
        
    print("\nAll presets generated successfully!")

if __name__ == "__main__":
    main()
