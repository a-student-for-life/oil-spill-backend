from pydantic import BaseModel
from datetime import datetime
from models import JobStatus
from typing import Optional

#The user provides this and the database table receives
#this data 
class ShipAlertCreate(BaseModel):
    ship_id: str
    lat: float
    lon: float
    anomaly_type: str

#After adding the listener the data is given like this
class RawShipData(BaseModel):
    mmsi: int
    lat: float
    lon: float
    speed: float

    
#The system sends the user all the above data along 
#with the system-generated fields
class ShipAlertResponse(ShipAlertCreate):
    id: int
    status: JobStatus
    created_at: datetime

    granule_id: Optional[str] = None
    image_url: Optional[str] = None
    prediction_confidence: Optional[float] = None
    final_result: Optional[str] = None

    #This tells pydantic its ok to read data from
    #a database object (orm), not just a dictionary
    class Config:
        from_attributes = True    

class StatusUpdate(BaseModel):
    status: str
