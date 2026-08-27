"""
PostgreSQL + PostGIS Database Connector
Provides optional database persistence for change detection runs and vector geometries.
Gracefully falls back if connection credentials are not provided or if connection fails.
"""

import os
import json
import logging
from typing import Optional

# Setup database logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("DatabaseConnector")

# Try to import psycopg2 for PostgreSQL connections
try:
    import psycopg2
    from psycopg2 import extras
    HAS_PSYCOPG2 = True
except ImportError:
    HAS_PSYCOPG2 = False
    logger.warning("psycopg2-binary not installed. PostgreSQL/PostGIS storage will be unavailable. To enable, install psycopg2-binary.")

# Database Configuration (can be overridden via environment variables)
DB_HOST = os.getenv("POSTGRES_HOST", "localhost")
DB_PORT = os.getenv("POSTGRES_PORT", "5432")
DB_NAME = os.getenv("POSTGRES_DB", "human_change_detection")
DB_USER = os.getenv("POSTGRES_USER", "postgres")
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD", "postgres")
DB_URL = os.getenv("DATABASE_URL", None) # Connection URI e.g. postgresql://user:pwd@host:5432/db

def get_connection():
    """Attempts to establish a connection to the PostgreSQL database."""
    if not HAS_PSYCOPG2:
        return None
        
    try:
        if DB_URL:
            conn = psycopg2.connect(DB_URL, connect_timeout=3)
        else:
            conn = psycopg2.connect(
                host=DB_HOST,
                port=DB_PORT,
                database=DB_NAME,
                user=DB_USER,
                password=DB_PASSWORD,
                connect_timeout=3
            )
        return conn
    except Exception as e:
        logger.debug(f"Failed to connect to PostgreSQL: {e}")
        return None

def init_database():
    """Initializes the database schema and enables PostGIS extension if available."""
    conn = get_connection()
    if conn is None:
        return False
        
    try:
        with conn.cursor() as cur:
            # 1. Enable PostGIS Extension
            try:
                cur.execute("CREATE EXTENSION IF NOT EXISTS postgis;")
            except Exception as ext_err:
                logger.warning(f"Could not enable PostGIS extension. Ensure PostGIS is installed on the server: {ext_err}")
                conn.rollback()
                return False
                
            # 2. Create Runs Table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS change_detection_runs (
                    run_id VARCHAR(36) PRIMARY KEY,
                    name VARCHAR(255) NOT NULL,
                    period VARCHAR(50),
                    sensor VARCHAR(100),
                    gsd_meters DOUBLE PRECISION,
                    bounds DOUBLE PRECISION[],
                    overall_confidence DOUBLE PRECISION,
                    changed_area_sqm DOUBLE PRECISION,
                    new_buildings_count INTEGER,
                    road_length_km DOUBLE PRECISION,
                    deforestation_ha DOUBLE PRECISION,
                    ai_briefing TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # 3. Create Detected Changes Table with Spatial Column
            cur.execute("""
                CREATE TABLE IF NOT EXISTS detected_changes (
                    id SERIAL PRIMARY KEY,
                    run_id VARCHAR(36) REFERENCES change_detection_runs(run_id) ON DELETE CASCADE,
                    category VARCHAR(100) NOT NULL,
                    category_code VARCHAR(50) NOT NULL,
                    area_sqm DOUBLE PRECISION,
                    area_ha DOUBLE PRECISION,
                    confidence_pct DOUBLE PRECISION,
                    risk_level VARCHAR(20),
                    geom GEOMETRY(Polygon, 4326)
                );
            """)
            
            # Create spatial index for fast geospatial querying
            cur.execute("CREATE INDEX IF NOT EXISTS idx_detected_changes_geom ON detected_changes USING GIST(geom);")
            
            conn.commit()
            logger.info("Database initialized with spatial schema successfully.")
            return True
    except Exception as e:
        logger.error(f"Failed to initialize schema: {e}")
        conn.rollback()
        return False
    finally:
        conn.close()

def save_analysis_run_to_postgis(run_id: str, metadata: dict, stats: dict, geojson_data: dict) -> bool:
    """
    Saves the run metadata and GeoJSON change polygons directly to the database.
    Leverages PostGIS ST_GeomFromGeoJSON to write geographic vectors natively.
    """
    conn = get_connection()
    if conn is None:
        return False

    try:
        # Initialize schema if it's the first time
        init_success = init_database()
        if not init_success:
            conn.close()
            return False
            
        conn = get_connection() # Reopen conn after init
        with conn.cursor() as cur:
            # 1. Insert Run details
            how_much = stats["core_answers"]["how_much"]
            confidence = stats["core_answers"]["confidence"]
            ai_briefing = stats.get("ai_executive_briefing", "")
            
            cur.execute("""
                INSERT INTO change_detection_runs (
                    run_id, name, period, sensor, gsd_meters, bounds, 
                    overall_confidence, changed_area_sqm, new_buildings_count, 
                    road_length_km, deforestation_ha, ai_briefing
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, (
                run_id,
                metadata.get("name", "Custom AOI"),
                f"{metadata.get('date_t1')} -> {metadata.get('date_t2')}",
                metadata.get("sensor", "Unknown"),
                metadata.get("gsd_meters", 10.0),
                list(metadata.get("bounds", [0.0, 0.0, 0.0, 0.0])),
                confidence.get("overall_confidence_pct", 90.0),
                how_much.get("total_changed_sqm", 0.0),
                how_much.get("new_buildings_count", 0),
                how_much.get("road_network_added_km", 0.0),
                how_much.get("deforestation_ha", 0.0),
                ai_briefing
            ))
            
            # 2. Insert features (polygons) using PostGIS conversion
            features = geojson_data.get("features", [])
            for feat in features:
                props = feat["properties"]
                geom_json = json.dumps(feat["geometry"])
                
                cur.execute("""
                    INSERT INTO detected_changes (
                        run_id, category, category_code, area_sqm, area_ha, 
                        confidence_pct, risk_level, geom
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, ST_GeomFromGeoJSON(%s))
                """, (
                    run_id,
                    props["category"],
                    props["category_code"],
                    props["area_sqm"],
                    props["area_ha"],
                    props["confidence_pct"],
                    props["risk_level"],
                    geom_json
                ))
            
            conn.commit()
            logger.info(f"Run {run_id} successfully saved with {len(features)} changes in PostGIS database.")
            return True
            
    except Exception as e:
        logger.error(f"Error saving run to database: {e}")
        conn.rollback()
        return False
    finally:
        conn.close()
