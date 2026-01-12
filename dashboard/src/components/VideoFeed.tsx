import { useRef, useState } from 'react';
import { useWebSocket } from '../hooks/useWebSocket';

interface Camera {
    id: string;
    name: string;
    location: string;
    status: 'running' | 'stopped' | 'error';
    fps: number;
    detections: number;
}

interface VideoFeedProps {
    camera: Camera;
    wsUrl: string;
}

export const VideoFeed = ({ camera, wsUrl }: VideoFeedProps) => {
    const imgRef = useRef<HTMLImageElement>(null);
    const [fps, setFps] = useState(0);

    const { isConnected } = useWebSocket(wsUrl, {
        onMessage: (data) => {
            if (data.type === 'frame' && data.image && imgRef.current) {
                imgRef.current.src = `data:image/jpeg;base64,${data.image}`;
                if (data.fps) setFps(data.fps);
            }
        },
        reconnectInterval: 3000,
    });

    return (
        <div className="video-feed">
            <div className="video-container">
                {/* Placeholder shown when not connected */}
                {!isConnected && (
                    <div className="video-placeholder">
                        <div className="video-placeholder-icon">📷</div>
                        <div>{camera.name}</div>
                        <div style={{ fontSize: '0.8rem', marginTop: '0.5rem', opacity: 0.7 }}>
                            Connecting...
                        </div>
                    </div>
                )}

                {/* Image element for frame streaming */}
                <img
                    ref={imgRef}
                    style={{
                        width: '100%',
                        height: '100%',
                        objectFit: 'contain',
                        display: isConnected ? 'block' : 'none'
                    }}
                    alt={camera.name}
                />

                {isConnected && (
                    <div className="video-overlay">
                        <div className="video-badge">
                            <span className="live-indicator"></span>
                            LIVE
                        </div>
                        <div className="video-badge">
                            {fps.toFixed(1)} FPS
                        </div>
                    </div>
                )}
            </div>
            <div className="video-info">
                <div>
                    <div className="video-title">{camera.name}</div>
                    <div className="video-meta">{camera.location}</div>
                </div>
                <div className="video-stats">
                    <span>👤 {camera.detections} detected</span>
                    <span className={`status-badge ${camera.status}`}>
                        <span className="status-dot"></span>
                        {camera.status}
                    </span>
                </div>
            </div>
        </div>
    );
};
