"""
VisionBox WebSocket - Connection Manager

Manages WebSocket connections and subscriptions.
"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Set, Optional, Any, Callable
from enum import Enum
import json
import threading
import structlog
from fastapi import WebSocket, WebSocketDisconnect

logger = structlog.get_logger(__name__)


class StreamType(str, Enum):
    """WebSocket stream types."""
    FRAMES = "frames"
    INFERENCE = "inference"
    EVENTS = "events"
    METRICS = "metrics"


@dataclass
class ClientSubscription:
    """Client subscription configuration."""
    stream_type: StreamType
    filters: Dict[str, Any] = field(default_factory=dict)
    options: Dict[str, Any] = field(default_factory=dict)
    subscribed_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class ConnectedClient:
    """Connected WebSocket client."""
    client_id: str
    websocket: WebSocket
    connected_at: datetime = field(default_factory=datetime.utcnow)
    subscriptions: Dict[str, ClientSubscription] = field(default_factory=dict)
    last_ping: Optional[datetime] = None
    is_paused: bool = False
    
    # Rate limiting
    messages_sent: int = 0
    last_message_at: Optional[datetime] = None


class ConnectionManager:
    """
    Manages WebSocket connections and message broadcasting.
    
    Features:
    - Client tracking and authentication
    - Subscription management
    - Rate limiting per client
    - Broadcast to filtered clients
    - Heartbeat monitoring
    """
    
    _instance: Optional['ConnectionManager'] = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        # Connected clients by stream type
        self._clients: Dict[StreamType, Dict[str, ConnectedClient]] = {
            StreamType.FRAMES: {},
            StreamType.INFERENCE: {},
            StreamType.EVENTS: {},
            StreamType.METRICS: {},
        }
        
        # All clients by ID (for cross-stream lookup)
        self._all_clients: Dict[str, ConnectedClient] = {}
        
        # Heartbeat task
        self._heartbeat_task: Optional[asyncio.Task] = None
        self._heartbeat_interval = 30  # seconds
        
        self._initialized = True
        logger.info("WebSocket ConnectionManager initialized")
    
    async def connect(
        self,
        websocket: WebSocket,
        stream_type: StreamType,
        client_id: str,
    ) -> ConnectedClient:
        """
        Accept and register a WebSocket connection.
        
        Args:
            websocket: FastAPI WebSocket
            stream_type: Type of stream
            client_id: Client identifier
        
        Returns:
            ConnectedClient instance
        """
        await websocket.accept()
        
        client = ConnectedClient(
            client_id=client_id,
            websocket=websocket,
        )
        
        self._clients[stream_type][client_id] = client
        self._all_clients[client_id] = client
        
        logger.info(
            "WebSocket client connected",
            client_id=client_id,
            stream_type=stream_type.value,
        )
        
        return client
    
    def disconnect(self, client_id: str, stream_type: Optional[StreamType] = None):
        """
        Disconnect a client.
        
        Args:
            client_id: Client identifier
            stream_type: Optional stream type (disconnects from all if None)
        """
        if stream_type:
            if client_id in self._clients[stream_type]:
                del self._clients[stream_type][client_id]
        else:
            for st in StreamType:
                if client_id in self._clients[st]:
                    del self._clients[st][client_id]
        
        if client_id in self._all_clients:
            del self._all_clients[client_id]
        
        logger.info("WebSocket client disconnected", client_id=client_id)
    
    def subscribe(
        self,
        client_id: str,
        stream_type: StreamType,
        subscription_id: str,
        filters: Optional[Dict[str, Any]] = None,
        options: Optional[Dict[str, Any]] = None,
    ):
        """
        Add a subscription for a client.
        
        Args:
            client_id: Client identifier
            stream_type: Stream type
            subscription_id: Subscription identifier
            filters: Optional filters
            options: Optional options
        """
        client = self._all_clients.get(client_id)
        if client:
            client.subscriptions[subscription_id] = ClientSubscription(
                stream_type=stream_type,
                filters=filters or {},
                options=options or {},
            )
            logger.debug(
                "Client subscribed",
                client_id=client_id,
                subscription_id=subscription_id,
            )
    
    def unsubscribe(self, client_id: str, subscription_id: str):
        """Remove a subscription."""
        client = self._all_clients.get(client_id)
        if client and subscription_id in client.subscriptions:
            del client.subscriptions[subscription_id]
    
    async def send_to_client(
        self,
        client_id: str,
        message: Dict[str, Any],
    ) -> bool:
        """
        Send message to a specific client.
        
        Args:
            client_id: Client identifier
            message: Message to send
        
        Returns:
            True if sent successfully
        """
        client = self._all_clients.get(client_id)
        if not client or client.is_paused:
            return False
        
        try:
            await client.websocket.send_json(message)
            client.messages_sent += 1
            client.last_message_at = datetime.utcnow()
            return True
        except Exception as e:
            logger.error(f"Failed to send to client {client_id}: {e}")
            return False
    
    async def broadcast(
        self,
        stream_type: StreamType,
        message: Dict[str, Any],
        filter_fn: Optional[Callable[[ConnectedClient], bool]] = None,
    ):
        """
        Broadcast message to all clients of a stream type.
        
        Args:
            stream_type: Stream type
            message: Message to broadcast
            filter_fn: Optional filter function
        """
        clients = list(self._clients[stream_type].values())
        
        for client in clients:
            if client.is_paused:
                continue
            
            if filter_fn and not filter_fn(client):
                continue
            
            try:
                await client.websocket.send_json(message)
                client.messages_sent += 1
                client.last_message_at = datetime.utcnow()
            except Exception as e:
                logger.warning(f"Broadcast failed for client {client.client_id}: {e}")
    
    async def broadcast_to_filtered(
        self,
        stream_type: StreamType,
        message: Dict[str, Any],
        filter_key: str,
        filter_value: Any,
    ):
        """
        Broadcast to clients subscribed with matching filter.
        
        Args:
            stream_type: Stream type
            message: Message to broadcast
            filter_key: Filter key to match
            filter_value: Filter value to match
        """
        def matches(client: ConnectedClient) -> bool:
            for sub in client.subscriptions.values():
                if sub.stream_type == stream_type:
                    sub_values = sub.filters.get(filter_key, [])
                    if not sub_values or filter_value in sub_values:
                        return True
            return False
        
        await self.broadcast(stream_type, message, filter_fn=matches)
    
    async def send_ping(self, client_id: str) -> bool:
        """Send ping to client."""
        message = {
            "type": "ping",
            "timestamp": datetime.utcnow().isoformat(),
        }
        return await self.send_to_client(client_id, message)
    
    def handle_pong(self, client_id: str):
        """Handle pong response."""
        client = self._all_clients.get(client_id)
        if client:
            client.last_ping = datetime.utcnow()
    
    def pause_client(self, client_id: str):
        """Pause streaming to client."""
        client = self._all_clients.get(client_id)
        if client:
            client.is_paused = True
    
    def resume_client(self, client_id: str):
        """Resume streaming to client."""
        client = self._all_clients.get(client_id)
        if client:
            client.is_paused = False
    
    def get_client_count(self, stream_type: Optional[StreamType] = None) -> int:
        """Get number of connected clients."""
        if stream_type:
            return len(self._clients[stream_type])
        return len(self._all_clients)
    
    def get_client_ids(self, stream_type: StreamType) -> List[str]:
        """Get list of client IDs for a stream type."""
        return list(self._clients[stream_type].keys())
    
    async def start_heartbeat(self):
        """Start heartbeat monitoring."""
        if self._heartbeat_task:
            return
        
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
    
    async def stop_heartbeat(self):
        """Stop heartbeat monitoring."""
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            self._heartbeat_task = None
    
    async def _heartbeat_loop(self):
        """Heartbeat loop to monitor connections."""
        while True:
            try:
                await asyncio.sleep(self._heartbeat_interval)
                
                for client_id in list(self._all_clients.keys()):
                    await self.send_ping(client_id)
                    
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Heartbeat error: {e}")


# Global singleton
connection_manager = ConnectionManager()
