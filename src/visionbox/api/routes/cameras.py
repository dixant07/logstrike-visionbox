"""
Camera Management Routes
"""

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from datetime import datetime
import io

from visionbox.db import DatabaseSession, Camera, Zone, CameraStatus

router = APIRouter()


# =============================================================================
# SCHEMAS
# =============================================================================

class CameraCredentials(BaseModel):
    username: Optional[str] = None
    password: Optional[str] = None


class CameraLocation(BaseModel):
    site: Optional[str] = None
    area: Optional[str] = None
    position: Optional[str] = None


class CameraCreate(BaseModel):
    name: str
    uri: str
    type: str = "rtsp"
    credentials: Optional[CameraCredentials] = None
    resolution: Optional[List[int]] = None
    fps: int = 15
    location: Optional[CameraLocation] = None


class CameraResponse(BaseModel):
    id: str
    name: str
    type: str
    uri: str
    status: str
    resolution_width: Optional[int]
    resolution_height: Optional[int]
    fps: int
    site: Optional[str]
    area: Optional[str]
    position: Optional[str]
    last_connected_at: Optional[datetime]
    last_frame_at: Optional[datetime]
    created_at: datetime
    updated_at: datetime
    
    class Config:
        from_attributes = True


class CameraListResponse(BaseModel):
    items: List[CameraResponse]
    total_count: int


class ZonePoint(BaseModel):
    x: float
    y: float


class ZoneCreate(BaseModel):
    name: str
    type: str = "roi"
    polygon: List[ZonePoint]
    direction: Optional[str] = None
    max_count: Optional[int] = None
    max_dwell_seconds: Optional[int] = None


class ZoneResponse(BaseModel):
    id: str
    name: str
    type: str
    polygon: List[Dict[str, float]]
    direction: Optional[str]
    max_count: Optional[int]
    max_dwell_seconds: Optional[int]
    is_active: bool
    current_count: int
    
    class Config:
        from_attributes = True


class CalibrationData(BaseModel):
    homography_matrix: Optional[List[List[float]]] = None
    intrinsic_matrix: Optional[List[List[float]]] = None
    distortion_coeffs: Optional[List[float]] = None
    ground_plane: Optional[Dict[str, Any]] = None


# =============================================================================
# ROUTES
# =============================================================================

@router.get("", response_model=CameraListResponse)
async def list_cameras(status_filter: Optional[str] = None):
    """List all cameras."""
    with DatabaseSession() as session:
        query = session.query(Camera)
        
        if status_filter and status_filter != "all":
            query = query.filter(Camera.status == status_filter)
        
        cameras = query.all()
        
        return CameraListResponse(
            items=[CameraResponse.model_validate(c) for c in cameras],
            total_count=len(cameras),
        )


@router.post("", response_model=CameraResponse, status_code=status.HTTP_201_CREATED)
async def create_camera(camera: CameraCreate):
    """Register a new camera."""
    with DatabaseSession() as session:
        db_camera = Camera(
            name=camera.name,
            uri=camera.uri,
            type=camera.type,
            fps=camera.fps,
        )
        
        if camera.credentials:
            db_camera.username = camera.credentials.username
            db_camera.password = camera.credentials.password
        
        if camera.resolution and len(camera.resolution) == 2:
            db_camera.resolution_width = camera.resolution[0]
            db_camera.resolution_height = camera.resolution[1]
        
        if camera.location:
            db_camera.site = camera.location.site
            db_camera.area = camera.location.area
            db_camera.position = camera.location.position
        
        session.add(db_camera)
        session.commit()
        session.refresh(db_camera)
        
        return CameraResponse.model_validate(db_camera)


@router.get("/{camera_id}", response_model=CameraResponse)
async def get_camera(camera_id: str):
    """Get camera details."""
    with DatabaseSession() as session:
        camera = session.query(Camera).filter(
            (Camera.id == camera_id) | (Camera.name == camera_id)
        ).first()
        
        if not camera:
            raise HTTPException(status_code=404, detail="Camera not found")
        
        return CameraResponse.model_validate(camera)


@router.put("/{camera_id}", response_model=CameraResponse)
async def update_camera(camera_id: str, camera: CameraCreate):
    """Update camera configuration."""
    with DatabaseSession() as session:
        db_camera = session.query(Camera).filter(
            (Camera.id == camera_id) | (Camera.name == camera_id)
        ).first()
        
        if not db_camera:
            raise HTTPException(status_code=404, detail="Camera not found")
        
        db_camera.name = camera.name
        db_camera.uri = camera.uri
        db_camera.type = camera.type
        db_camera.fps = camera.fps
        
        if camera.credentials:
            db_camera.username = camera.credentials.username
            db_camera.password = camera.credentials.password
        
        if camera.resolution and len(camera.resolution) == 2:
            db_camera.resolution_width = camera.resolution[0]
            db_camera.resolution_height = camera.resolution[1]
        
        if camera.location:
            db_camera.site = camera.location.site
            db_camera.area = camera.location.area
            db_camera.position = camera.location.position
        
        session.commit()
        session.refresh(db_camera)
        
        return CameraResponse.model_validate(db_camera)


@router.delete("/{camera_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_camera(camera_id: str):
    """Remove a camera."""
    with DatabaseSession() as session:
        camera = session.query(Camera).filter(
            (Camera.id == camera_id) | (Camera.name == camera_id)
        ).first()
        
        if not camera:
            raise HTTPException(status_code=404, detail="Camera not found")
        
        session.delete(camera)
        session.commit()


@router.get("/{camera_id}/snapshot")
async def get_camera_snapshot(camera_id: str):
    """Get current frame snapshot."""
    # TODO: Actually capture frame from camera stream
    # For now, return a placeholder
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Camera snapshot not implemented yet"
    )


@router.get("/{camera_id}/calibration", response_model=CalibrationData)
async def get_camera_calibration(camera_id: str):
    """Get camera calibration data."""
    with DatabaseSession() as session:
        camera = session.query(Camera).filter(
            (Camera.id == camera_id) | (Camera.name == camera_id)
        ).first()
        
        if not camera:
            raise HTTPException(status_code=404, detail="Camera not found")
        
        calibration = camera.calibration or {}
        return CalibrationData(**calibration)


@router.put("/{camera_id}/calibration", response_model=CalibrationData)
async def update_camera_calibration(camera_id: str, calibration: CalibrationData):
    """Update camera calibration."""
    with DatabaseSession() as session:
        camera = session.query(Camera).filter(
            (Camera.id == camera_id) | (Camera.name == camera_id)
        ).first()
        
        if not camera:
            raise HTTPException(status_code=404, detail="Camera not found")
        
        camera.calibration = calibration.model_dump(exclude_none=True)
        session.commit()
        
        return calibration


@router.get("/{camera_id}/zones", response_model=List[ZoneResponse])
async def get_camera_zones(camera_id: str):
    """Get monitoring zones for camera."""
    with DatabaseSession() as session:
        zones = session.query(Zone).filter(Zone.camera_id == camera_id).all()
        return [ZoneResponse.model_validate(z) for z in zones]


@router.put("/{camera_id}/zones", response_model=List[ZoneResponse])
async def update_camera_zones(camera_id: str, zones: List[ZoneCreate]):
    """Update monitoring zones."""
    with DatabaseSession() as session:
        # Verify camera exists
        camera = session.query(Camera).filter(
            (Camera.id == camera_id) | (Camera.name == camera_id)
        ).first()
        
        if not camera:
            raise HTTPException(status_code=404, detail="Camera not found")
        
        # Delete existing zones
        session.query(Zone).filter(Zone.camera_id == camera.id).delete()
        
        # Create new zones
        db_zones = []
        for zone in zones:
            db_zone = Zone(
                camera_id=camera.id,
                name=zone.name,
                type=zone.type,
                polygon=[p.model_dump() for p in zone.polygon],
                direction=zone.direction,
                max_count=zone.max_count,
                max_dwell_seconds=zone.max_dwell_seconds,
            )
            session.add(db_zone)
            db_zones.append(db_zone)
        
        session.commit()
        
        return [ZoneResponse.model_validate(z) for z in db_zones]
