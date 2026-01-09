"""
VisionBox Workers - Analytics Tasks

Background tasks for analytics aggregation and maintenance.
"""

from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List
import structlog

from visionbox.workers.celery_app import celery_app

logger = structlog.get_logger(__name__)


@celery_app.task(name="analytics_tasks.aggregate_hourly")
def aggregate_hourly() -> Dict[str, Any]:
    """
    Aggregate hourly analytics for all pipelines.
    
    Scheduled to run every hour.
    """
    from visionbox.db import DatabaseSession, Pipeline, Event
    from sqlalchemy import func
    
    logger.info("Running hourly analytics aggregation")
    
    now = datetime.utcnow()
    hour_ago = now - timedelta(hours=1)
    
    aggregations = []
    
    with DatabaseSession() as session:
        # Get event counts by pipeline
        results = session.query(
            Event.pipeline_id,
            Event.event_type,
            func.count(Event.id).label("count"),
        ).filter(
            Event.created_at >= hour_ago,
            Event.created_at < now,
        ).group_by(
            Event.pipeline_id,
            Event.event_type,
        ).all()
        
        for pipeline_id, event_type, count in results:
            aggregations.append({
                "pipeline_id": pipeline_id,
                "event_type": event_type,
                "count": count,
                "hour": hour_ago.isoformat(),
            })
    
    logger.info(f"Aggregated {len(aggregations)} metrics")
    
    return {
        "status": "completed",
        "timestamp": now.isoformat(),
        "aggregations": aggregations,
    }


@celery_app.task(name="analytics_tasks.cleanup_old_events")
def cleanup_old_events(retention_days: int = 30) -> Dict[str, Any]:
    """
    Clean up old events beyond retention period.
    
    Scheduled to run daily.
    """
    from visionbox.db import DatabaseSession, Event
    
    logger.info(f"Cleaning up events older than {retention_days} days")
    
    cutoff = datetime.utcnow() - timedelta(days=retention_days)
    
    with DatabaseSession() as session:
        deleted = session.query(Event).filter(
            Event.created_at < cutoff
        ).delete(synchronize_session=False)
        
        session.commit()
    
    logger.info(f"Deleted {deleted} old events")
    
    return {
        "status": "completed",
        "deleted_count": deleted,
        "cutoff_date": cutoff.isoformat(),
    }


@celery_app.task(bind=True, name="analytics_tasks.generate_report")
def generate_report(
    self,
    pipeline_id: str,
    start_date: str,
    end_date: str,
    report_type: str = "summary",
) -> Dict[str, Any]:
    """
    Generate analytics report for a pipeline.
    
    Args:
        pipeline_id: Pipeline ID
        start_date: Start date (ISO format)
        end_date: End date (ISO format)
        report_type: Type of report (summary, detailed, events)
    
    Returns:
        Generated report data
    """
    from visionbox.db import DatabaseSession, Pipeline, Event
    from sqlalchemy import func
    
    logger.info(f"Generating {report_type} report for pipeline {pipeline_id}")
    
    self.update_state(state="GENERATING", meta={"stage": "querying"})
    
    start = datetime.fromisoformat(start_date)
    end = datetime.fromisoformat(end_date)
    
    with DatabaseSession() as session:
        pipeline = session.query(Pipeline).filter(
            Pipeline.id == pipeline_id
        ).first()
        
        if not pipeline:
            return {"status": "failed", "error": "Pipeline not found"}
        
        # Base query
        events_query = session.query(Event).filter(
            Event.pipeline_id == pipeline_id,
            Event.created_at >= start,
            Event.created_at <= end,
        )
        
        total_events = events_query.count()
        
        # Event breakdown by type
        self.update_state(state="GENERATING", meta={"stage": "aggregating"})
        
        event_types = session.query(
            Event.event_type,
            func.count(Event.id).label("count"),
        ).filter(
            Event.pipeline_id == pipeline_id,
            Event.created_at >= start,
            Event.created_at <= end,
        ).group_by(Event.event_type).all()
        
        events_by_type = {et: count for et, count in event_types}
        
        # Severity breakdown
        severity_counts = session.query(
            Event.severity,
            func.count(Event.id).label("count"),
        ).filter(
            Event.pipeline_id == pipeline_id,
            Event.created_at >= start,
            Event.created_at <= end,
        ).group_by(Event.severity).all()
        
        events_by_severity = {sev.value if hasattr(sev, 'value') else str(sev): count 
                             for sev, count in severity_counts}
        
        report = {
            "status": "completed",
            "report_type": report_type,
            "pipeline_id": pipeline_id,
            "pipeline_name": pipeline.name,
            "period": {
                "start": start_date,
                "end": end_date,
                "days": (end - start).days,
            },
            "summary": {
                "total_events": total_events,
                "events_by_type": events_by_type,
                "events_by_severity": events_by_severity,
            },
        }
        
        if report_type == "detailed":
            # Add more detailed metrics
            report["details"] = {
                "frames_processed": pipeline.frames_processed or 0,
                "avg_fps": pipeline.current_fps or 0,
            }
        
        return report


@celery_app.task(bind=True, name="analytics_tasks.export_data")
def export_data(
    self,
    pipeline_id: Optional[str] = None,
    export_format: str = "csv",
    data_type: str = "events",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Export analytics data to file.
    
    Args:
        pipeline_id: Optional pipeline filter
        export_format: Output format (csv, json)
        data_type: Type of data to export (events, analytics)
        start_date: Optional start date
        end_date: Optional end date
    
    Returns:
        Export result with file path
    """
    from visionbox.db import DatabaseSession, Event
    from visionbox.core import get_settings
    import json
    import csv
    from io import StringIO
    
    logger.info(f"Exporting {data_type} data as {export_format}")
    
    self.update_state(state="EXPORTING", meta={"stage": "querying"})
    
    settings = get_settings()
    export_dir = settings.data_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    filename = f"{data_type}_{timestamp}.{export_format}"
    filepath = export_dir / filename
    
    with DatabaseSession() as session:
        query = session.query(Event)
        
        if pipeline_id:
            query = query.filter(Event.pipeline_id == pipeline_id)
        
        if start_date:
            query = query.filter(Event.created_at >= datetime.fromisoformat(start_date))
        
        if end_date:
            query = query.filter(Event.created_at <= datetime.fromisoformat(end_date))
        
        events = query.all()
        
        self.update_state(
            state="EXPORTING",
            meta={"stage": "writing", "count": len(events)},
        )
        
        if export_format == "json":
            data = [
                {
                    "id": e.id,
                    "pipeline_id": e.pipeline_id,
                    "event_type": e.event_type,
                    "severity": e.severity.value if hasattr(e.severity, 'value') else str(e.severity),
                    "created_at": e.created_at.isoformat(),
                    "data": e.event_data,
                }
                for e in events
            ]
            
            with open(filepath, "w") as f:
                json.dump(data, f, indent=2)
                
        elif export_format == "csv":
            with open(filepath, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["id", "pipeline_id", "event_type", "severity", "created_at"])
                
                for e in events:
                    writer.writerow([
                        e.id,
                        e.pipeline_id,
                        e.event_type,
                        e.severity.value if hasattr(e.severity, 'value') else str(e.severity),
                        e.created_at.isoformat(),
                    ])
    
    return {
        "status": "completed",
        "format": export_format,
        "filepath": str(filepath),
        "record_count": len(events),
    }


@celery_app.task(name="analytics_tasks.compute_trends")
def compute_trends(
    pipeline_id: str,
    metric: str = "event_count",
    period_days: int = 7,
) -> Dict[str, Any]:
    """
    Compute trend analysis for a metric.
    
    Args:
        pipeline_id: Pipeline ID
        metric: Metric to analyze
        period_days: Number of days to analyze
    
    Returns:
        Trend data with daily values
    """
    from visionbox.db import DatabaseSession, Event
    from sqlalchemy import func
    
    logger.info(f"Computing trends for {pipeline_id}: {metric}")
    
    end_date = datetime.utcnow()
    start_date = end_date - timedelta(days=period_days)
    
    with DatabaseSession() as session:
        # Daily event counts
        daily_counts = session.query(
            func.date(Event.created_at).label("date"),
            func.count(Event.id).label("count"),
        ).filter(
            Event.pipeline_id == pipeline_id,
            Event.created_at >= start_date,
            Event.created_at <= end_date,
        ).group_by(
            func.date(Event.created_at)
        ).order_by("date").all()
        
        data_points = [
            {"date": str(d), "value": count}
            for d, count in daily_counts
        ]
        
        values = [p["value"] for p in data_points]
        
        if len(values) >= 2:
            trend = "increasing" if values[-1] > values[0] else "decreasing"
            if abs(values[-1] - values[0]) / max(values[0], 1) < 0.1:
                trend = "stable"
        else:
            trend = "insufficient_data"
        
        return {
            "status": "completed",
            "pipeline_id": pipeline_id,
            "metric": metric,
            "period_days": period_days,
            "trend": trend,
            "data_points": data_points,
            "summary": {
                "min": min(values) if values else 0,
                "max": max(values) if values else 0,
                "avg": sum(values) / len(values) if values else 0,
                "total": sum(values),
            },
        }
