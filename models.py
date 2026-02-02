from sqlalchemy import Column, Integer, String, Float, DateTime, Enum
from sqlalchemy.sql import func
import enum
from database import Base

# --- UPDATED STATUS LIST ---
class JobStatus(str, enum.Enum):
    # 1. New Data (The Listener just dropped it here)
    UNPROCESSED = "UNPROCESSED" 
    
    # 2. The Filter (Analysis decided these are safe/boring)
    # Indicates that the ships are in a port
    SAFE = "SAFE"
    
    # 3. The Suspects (DBSCAN/Physics found an issue, needs an image)
    PENDING_IMAGE = "PENDING_IMAGE"
    
    # 4. The Workflow (Watchdog is downloading/analyzing)
    SEARCHING_IMG = "SEARCHING_IMG"
    PROCESSING_IMG = "PROCESSING_IMG"
    ANALYZING = "ANALYZING"
    
    # 5. The Verdict (Final Outcomes)
    OIL_DETECTED = "OIL_DETECTED"         # 🚨 Alarm!
    COMPLETED = "COMPLETED"               # Clean image (No oil)
    FAILED = "FAILED"
    
    # 6. Human Actions
    RESPONSE_INITIATED = "RESPONSE_INITIATED"
    RESOLVED = "RESOLVED"

    #7. IF AI Analysis failed
    ERROR = "ERROR"

class OilSpillAlert(Base):
    __tablename__ = "oil_spill_alerts"

    # --Section A: The Case Info--
    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Default status is now UNPROCESSED so the Anomaly Engine picks it up
    status = Column(Enum(JobStatus), default=JobStatus.UNPROCESSED)

    # --Section B: The Trigger (From Ship Anomaly)--
    ship_id = Column(String)
    lat = Column(Float)
    lon = Column(Float)
    
    # 🚨 CRITICAL ADDITION: We need this to calculate "Sudden Stops"
    speed = Column(Float, nullable=True)

    # General category (e.g., "STOPPED")
    anomaly_type = Column(String) 
    
    # NEW FIELD: Specific reason (e.g., "DBSCAN_CLUSTER_SIZE_2", "DEEP_SEA_LOITERING")
    anomaly_reason = Column(String, default="UNKNOWN")

    # --Section C: The Investigation (From Satellite/ML)--
    granule_id = Column(String, nullable=True)
    image_url = Column(String, nullable=True)
    prediction_confidence = Column(Float, nullable=True)
    final_result = Column(String, nullable=True)