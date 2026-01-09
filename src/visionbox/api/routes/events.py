"""
Events and Alerts Routes
"""

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from datetime import datetime
import asyncio
import json

from visionbox.db import DatabaseSession, Event, AlertRule, EventSeverity

router = APIRouter()


# =============================================================================
# SCHEMAS
# =============================================================================

class EventResponse(BaseModel):
    id: str
    type: str
    timestamp: datetime
    camera_id: Optional[str]
    zone_id: Optional[str]
    severity: str
    payload: Optional[Dict[str, Any]]
    thumbnail_url: Optional[str]
    clip_url: Optional[str]
    is_acknowledged: bool
    acknowledged_by: Optional[str]
    acknowledged_at: Optional[datetime]
    
    class Config:
        from_attributes = True


class EventListResponse(BaseModel):
    items: List[EventResponse]
    next_page_token: Optional[str] = None
    total_count: int


class AlertAction(BaseModel):
    type: str  # webhook, email, sms, mqtt
    target: str


class AlertCondition(BaseModel):
    event_type: Optional[str] = None
    zone_id: Optional[str] = None
    threshold: Optional[float] = None
    duration_seconds: Optional[int] = None


class AlertRuleCreate(BaseModel):
    name: str
    enabled: bool = True
    condition: AlertCondition
    actions: List[AlertAction]
    cooldown_seconds: int = 60


class AlertRuleResponse(BaseModel):
    id: str
    name: str
    is_enabled: bool
    event_type: Optional[str]
    zone_id: Optional[str]
    condition_expression: Optional[str]
    actions: List[Dict[str, Any]]
    cooldown_seconds: int
    last_triggered_at: Optional[datetime]
    trigger_count: int
    
    class Config:
        from_attributes = True


# =============================================================================
# ROUTES
# =============================================================================

@router.get("", response_model=EventListResponse)
async def query_events(
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
    event_type: Optional[List[str]] = Query(None),
    camera_id: Optional[str] = None,
    severity: Optional[str] = None,
    page_size: int = 50,
    page_token: Optional[str] = None,
):
    """Query events."""
    with DatabaseSession() as session:
        query = session.query(Event)
        
        if start_time:
            query = query.filter(Event.timestamp >= start_time)
        if end_time:
            query = query.filter(Event.timestamp <= end_time)
        if event_type:
            query = query.filter(Event.type.in_(event_type))
        if camera_id:
            query = query.filter(Event.camera_id == camera_id)
        if severity:
            query = query.filter(Event.severity == severity)
        
        query = query.order_by(Event.timestamp.desc())
        
        total = query.count()
        events = query.limit(page_size).all()
        
        return EventListResponse(
            items=[EventResponse.model_validate(e) for e in events],
            total_count=total,
        )


@router.get("/{event_id}", response_model=EventResponse)
async def get_event(event_id: str):
    """Get event details."""
    with DatabaseSession() as session:
        event = session.query(Event).filter(Event.id == event_id).first()
        
        if not event:
            raise HTTPException(status_code=404, detail="Event not found")
        
        return EventResponse.model_validate(event)


@router.get("/{event_id}/media")
async def get_event_media(event_id: str):
    """Get event media (image/video clip)."""
    with DatabaseSession() as session:
        event = session.query(Event).filter(Event.id == event_id).first()
        
        if not event:
            raise HTTPException(status_code=404, detail="Event not found")
        
        if not event.thumbnail_path and not event.clip_path:
            raise HTTPException(status_code=404, detail="No media available for this event")
        
        # TODO: Return actual media file
        raise HTTPException(status_code=501, detail="Media retrieval not implemented")


@router.post("/{event_id}/acknowledge")
async def acknowledge_event(event_id: str, user: str = "system"):
    """Acknowledge an event."""
    with DatabaseSession() as session:
        event = session.query(Event).filter(Event.id == event_id).first()
        
        if not event:
            raise HTTPException(status_code=404, detail="Event not found")
        
        event.is_acknowledged = True
        event.acknowledged_by = user
        event.acknowledged_at = datetime.utcnow()
        session.commit()
        
        return {"message": "Event acknowledged", "event_id": event_id}


@router.get("/stream", response_class=StreamingResponse)
async def stream_events(
    event_types: Optional[List[str]] = Query(None),
    cameras: Optional[List[str]] = Query(None),
):
    """Stream events via Server-Sent Events (SSE)."""
    async def event_generator():
        while True:
            # TODO: Actually subscribe to event bus
            # For now, send a heartbeat every 30 seconds
            yield f"data: {json.dumps({'type': 'heartbeat', 'timestamp': datetime.utcnow().isoformat()})}\n\n"
            await asyncio.sleep(30)
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )


# =============================================================================
# ALERT RULES
# =============================================================================

@router.get("/alerts/rules", response_model=List[AlertRuleResponse])
async def list_alert_rules():
    """List alert rules."""
    with DatabaseSession() as session:
        rules = session.query(AlertRule).all()
        return [AlertRuleResponse.model_validate(r) for r in rules]


@router.post("/alerts/rules", response_model=AlertRuleResponse, status_code=201)
async def create_alert_rule(rule: AlertRuleCreate):
    """Create alert rule."""
    with DatabaseSession() as session:
        db_rule = AlertRule(
            name=rule.name,
            is_enabled=rule.enabled,
            event_type=rule.condition.event_type,
            zone_id=rule.condition.zone_id,
            actions=[a.model_dump() for a in rule.actions],
            cooldown_seconds=rule.cooldown_seconds,
        )
        
        if rule.condition.threshold or rule.condition.duration_seconds:
            conditions = []
            if rule.condition.threshold:
                conditions.append(f"value > {rule.condition.threshold}")
            if rule.condition.duration_seconds:
                conditions.append(f"duration > {rule.condition.duration_seconds}")
            db_rule.condition_expression = " AND ".join(conditions)
        
        session.add(db_rule)
        session.commit()
        session.refresh(db_rule)
        
        return AlertRuleResponse.model_validate(db_rule)


@router.delete("/alerts/rules/{rule_id}", status_code=204)
async def delete_alert_rule(rule_id: str):
    """Delete alert rule."""
    with DatabaseSession() as session:
        rule = session.query(AlertRule).filter(AlertRule.id == rule_id).first()
        
        if not rule:
            raise HTTPException(status_code=404, detail="Alert rule not found")
        
        session.delete(rule)
        session.commit()
