from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy.orm import Session
import models
import schemas
from database import get_db, SessionLocal, engine
from fastapi.middleware.cors import CORSMiddleware
import threading
import time
import numpy as np
import hdbscan
from sklearn.ensemble import IsolationForest
from contextlib import asynccontextmanager

models.Base.metadata.create_all(bind=engine)

# --- ANOMALY ENGINE CONFIG ---
MIN_SAMPLES = 2    # Min ships for a cluster

def background_anomaly_engine():
    """
    RESEARCH LAYER: Multi-Modal Anomaly Detection
    - Mode 1: HDBSCAN (Adaptive Spatial Density) -> Finds "Where" (Port vs Ocean)
    - Mode 2: Isolation Forest (Kinematic Behavior) -> Finds "How" (Zig-Zag vs Straight)
    """
    while True:
        db = SessionLocal() 
        try:
            # 1. FETCH ACTIVE SHIPS (Exclude resolved cases)
            ships = db.query(models.OilSpillAlert).filter(
                models.OilSpillAlert.status.notin_(["SAFE", "COMPLETED", "RESOLVED"])
            ).all()

            # HDBSCAN works best with slightly more data
            if len(ships) >= MIN_SAMPLES:
                
                # --- PREPARE DATA ---
                # Feature Set A: Spatial (Lat, Lon) -> For HDBSCAN
                # Note: HDBSCAN prefers radians for Haversine distance
                coords_rad = np.radians(np.array([[s.lat, s.lon] for s in ships]))
                
                # Feature Set B: Kinematic (Lat, Lon, Speed) -> For Isolation Forest
                features = np.array([
                    [s.lat, s.lon, s.speed or 0] 
                    for s in ships
                ])

                # --- MODEL 1: SPATIAL CONTEXT (HDBSCAN) ---
                # metric='haversine' is crucial for accurate Earth distances
                clusterer = hdbscan.HDBSCAN(
                    min_cluster_size=MIN_SAMPLES, 
                    metric='haversine', 
                    allow_single_cluster=True
                )
                hdbscan_labels = clusterer.fit_predict(coords_rad)
                
                # HDBSCAN also gives us probabilities (How sure is it?)
                # 0 = "I think it's noise", 1 = "Definite core member"
                probabilities = clusterer.probabilities_


                # --- MODEL 2: BEHAVIORAL ANOMALY (ISOLATION FOREST) ---
                iso_forest = IsolationForest(contamination=0.10, random_state=42)
                iso_labels = iso_forest.fit_predict(features) 


                # --- FUSION LAYER: COMBINE RESULTS ---
                updates = 0
                for i, ship in enumerate(ships):
                    
                    cluster_id = hdbscan_labels[i] # -1 means Noise (Alone)
                    prob = probabilities[i]        # Strength of cluster membership
                    iso_score = iso_labels[i]      # -1 means Anomaly
                    
                    current_status = ship.status
                    new_status = current_status
                    new_reason = ship.anomaly_reason

                    # --- LOGIC FLOW ---

                    # 1. CHECK HDBSCAN (The Context)
                    # Note: HDBSCAN handles noise differently. -1 is always noise.
                    
                    if cluster_id != -1:
                        # We are in a cluster. Is it a big safe one?
                        cluster_size = list(hdbscan_labels).count(cluster_id)
                        
                        if cluster_size > 5:
                            new_status = "SAFE"
                            new_reason = "DOCKED_IN_PORT_HDBSCAN"
                        
                        # Small Cluster = Suspicious (STS Transfer)
                        elif 2 <= cluster_size <= 5:
                            if current_status != "SAFE":
                                new_status = "PENDING_IMAGE"
                                new_reason = f"HDBSCAN_CLUSTER_SIZE_{cluster_size}"
                    
                    # 2. CHECK ISOLATION FOREST
                    if new_status != "SAFE":
                        if iso_score == -1:
                            if current_status == "UNPROCESSED":
                                new_status = "PENDING_IMAGE"
                                new_reason = "KINEMATIC_ANOMALY_ISO_FOREST"
                            elif current_status == "PENDING_IMAGE" and "HDBSCAN" in (ship.anomaly_reason or ""):
                                    # Only add it if it's not already there!
                                if "ISO_FOREST" not in str(ship.anomaly_reason):
                                    new_reason = f"{ship.anomaly_reason} + ISO_FOREST"
                                else:
                                    new_reason = ship.anomaly_reason # Keep it the same

                    # 3. CHECK LOITERING (The Loner Rule)
                    # HDBSCAN is stricter with Noise (-1). 
                    # If it says Noise (-1) AND Probability is low (<0.1), it's truly alone.
                    if cluster_id == -1: 
                        if (ship.speed or 0) < 1.0 and current_status == "UNPROCESSED":
                             new_status = "PENDING_IMAGE"
                             new_reason = "LOITERING_ALONE_HDBSCAN"

                    # --- APPLY UPDATE ---
                    if new_status != current_status or new_reason != ship.anomaly_reason:
                        ship.status = new_status
                        ship.anomaly_reason = new_reason
                        updates += 1

                if updates > 0:
                    db.commit()
                    print(f"🕵️‍♂️ Engine: Updated {updates} ships (HDBSCAN + IsoForest).")
            
        except Exception as e:
            print(f"❌ Engine Error: {e}")
        finally:
            db.close()
        
        time.sleep(10)


# --- LIFESPAN (The New Way to Start/Stop) ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 2. Startup Logic: Start the background thread
    print("🚀 System Startup: Launching Anomaly Engine...")
    thread = threading.Thread(target=background_anomaly_engine, daemon=True)
    thread.start()
    
    yield  # <-- The application runs here while we wait
    
    # 3. Shutdown Logic: (Optional cleanup)
    print("🛑 System Shutdown: Engine stopping...")


# --- INITIALIZE APP ---
# We pass the lifespan function to the app
app = FastAPI(lifespan=lifespan, title="SAR Oil Spill Watchdog")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

#The ship anomaly script (or you) sends a report. can be used for testing
@app.post("/report_anomaly", response_model= schemas.ShipAlertResponse)
def create_report(alert: schemas.ShipAlertCreate, db: Session = Depends(get_db)):
    print(f"Received alert for Ship: {alert.ship_id}")

    new_case = models.OilSpillAlert(
        ship_id = alert.ship_id,
        lat = alert.lat,
        lon = alert.lon,
        anomaly_type = alert.anomaly_type
    ) 
    
    db.add(new_case)
    db.commit()
    db.refresh(new_case)

    return new_case

#Can be used for testing to get info of any one ship
@app.get("/alert/{id}", response_model=schemas.ShipAlertResponse)
def get_alert_status(id: int, db: Session = Depends(get_db)):
    report = db.query(models.OilSpillAlert).filter(models.OilSpillAlert.id == id).first()

    if not report:
        raise HTTPException(status_code=404, detail="Alert not found")
    return report 

#used by map.jsx the frontend to display the alerts of suspicious ships on the map
#from the database
@app.get("/alerts")
def get_all_alerts(db: Session = Depends(get_db)):
    # 1. Query the database
    # We want everything that is NOT 'SAFE' (so only active/suspicious ships)
    alerts = db.query(models.OilSpillAlert).filter(
        models.OilSpillAlert.status != "SAFE"
    ).all()
    
    # 2. Return as JSON
    return alerts

# In main.py

# 1. FAST Endpoint (For Polling)
@app.get("/alerts/active")
def get_active_alerts(db: Session = Depends(get_db)):
    # Only return items that NEED attention
    return db.query(models.OilSpillAlert).filter(
        models.OilSpillAlert.status.notin_(["RESOLVED", "SAFE"])
    ).all()

# 2. HEAVY Endpoint (For History/Audit)
@app.get("/alerts/history")
def get_history_alerts(db: Session = Depends(get_db)):
    # Only return the old/finished stuff
    return db.query(models.OilSpillAlert).filter(
        models.OilSpillAlert.status.in_(["RESOLVED", "SAFE"])
    ).all()

#all the ship locations that come from the server through websocket then 
# listener.js converts it into an http post and is sent to "http://127.0.0.1:8000/ingest"
# is checked for anomaly and then written in the database
@app.post("/ingest")
async def ingest_ship_data(ship: schemas.RawShipData, db: Session = Depends(get_db)):
    # 1. Check if we already know this ship
    existing_ship = db.query(models.OilSpillAlert).filter(
        models.OilSpillAlert.ship_id == str(ship.mmsi)
    ).first()

    if existing_ship:
        # --- SCENARIO A: UPDATE (With Physics Checks) ---
        
        # 1. Calculate the Physics (History vs Now)
        # We use 'or 0' because speed might be None if it's the first reading
        old_speed = existing_ship.speed or 0
        new_speed = ship.speed
        speed_diff = new_speed - old_speed

        # Case A: The "Wake Up" Call(Leaving Port)
        # Logic: If I thought you were parked(SAFE), but you are moving faster than a drift(>1.0),
        # I dont't care about acceleration. I just know you are active now.
        if existing_ship.status == "SAFE" and new_speed > 1.0:
            print(f"⚓➡️🌊 Ship {ship.mmsi} Woke Up! Resetting to UNPROCESSED.")
            existing_ship.status = "UNPROCESSED"
            # We don't flag an anomaly yet. We just tell the engine: "Check this guy again."
        
        # Check B: Sudden Stop (Brakes)
        if speed_diff < -10:
             print(f"🚨 ANOMALY: Ship {ship.mmsi} sudden stop! ({old_speed} -> {new_speed})")
             existing_ship.anomaly_type = "SUDDEN_STOP"
             existing_ship.status = "UNPROCESSED" # Force Anomaly Engine to investigate

        # Check C: Sudden Speed Up (Getaway)
        elif speed_diff > 10:
             print(f"🚨 ANOMALY: Ship {ship.mmsi} sudden acceleration! ({old_speed} -> {new_speed})")
             existing_ship.anomaly_type = "SUDDEN_ACCEL"
             existing_ship.status = "UNPROCESSED" 
             
        # Check 3: Normal Movement
        else:
             # If the ship moves, we reset it to UNPROCESSED so DBSCAN checks the new location.
             # (A ship might move from a "Safe Port" to "Open Ocean")
             if existing_ship.status in ["UNPROCESSED"]:
                  existing_ship.status = "UNPROCESSED"
        
        # 2. The Overwrite (Save current state)
        existing_ship.lat = ship.lat
        existing_ship.lon = ship.lon
        existing_ship.speed = ship.speed  # Save new speed so we can compare next time!
        
        print(f"🔄 Updated Ship: {ship.mmsi}")
    
    else:
        # --- SCENARIO B: INSERT (New Ship) ---
        new_alert = models.OilSpillAlert(
            ship_id=str(ship.mmsi),
            lat=ship.lat,
            lon=ship.lon,
            speed=ship.speed, 
            anomaly_type="UNKNOWN",
            status="UNPROCESSED" 
        )
        db.add(new_alert)
        print(f"🆕 New Ship Added: {ship.mmsi}")

    db.commit()
    return {"status": "ok"}




# --- NEW: The Endpoint to Update Status --- used by frontend or user
@app.put("/alert/{id}/status")
def update_alert_status(id: int, update: schemas.StatusUpdate, db: Session = Depends(get_db)):
    alert = db.query(models.OilSpillAlert).filter(models.OilSpillAlert.id == id).first()
    
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    
    alert.status = update.status
    db.commit()
    db.refresh(alert)
    return alert
















# --- TEMPORARY TEST BUTTON ---
@app.post("/test/trigger_alarm")
def trigger_fake_alarm(db: Session = Depends(get_db)):
    """
    Clicking this button creates a FAKE 'Oil Detected' alert 
    off the coast of Mumbai so you can test the UI pulsing.
    """
    # 1. Create the fake data
    fake_alert = models.OilSpillAlert(
        ship_id="TEST-ALARM-001",
        lat=18.96, 
        lon=72.82,
        anomaly_type="STOPPED_AT_SEA",
        status="OIL_DETECTED",       # <--- This triggers the UI Pulse
        final_result="OIL_DETECTED", # <--- This ensures it stays Red/Black
        prediction_confidence=0.99,
        image_url="https://upload.wikimedia.org/wikipedia/commons/9/92/Oil_spill_texture.jpg"
    )
    
    # 2. Add to DB
    db.add(fake_alert)
    db.commit()
    return {"message": "🚨 Fake Alarm Triggered! Check the Map."}