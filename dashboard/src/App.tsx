import { useState, useEffect } from 'react'
import './App.css'
import { useWebSocket } from './hooks/useWebSocket'
import { VideoFeed } from './components/VideoFeed'

// Types
interface Alert {
  id: string;
  type: 'high' | 'medium' | 'low';
  title: string;
  description: string;
  time: string;
  camera: string;
}

interface CameraFeed {
  id: string;
  name: string;
  location: string;
  status: 'running' | 'stopped' | 'error';
  fps: number;
  detections: number;
}

interface Stats {
  visitors: number;
  visitorsChange: number;
  activeAlerts: number;
  alertsChange: number;
  avgDwellTime: string;
  dwellChange: number;
  conversionRate: number;
  conversionChange: number;
}

// Mock data
const mockAlerts: Alert[] = [
  { id: '1', type: 'high', title: 'Suspicious Activity', description: 'Unusual behavior detected in Electronics section', time: '2 min ago', camera: 'CAM-03' },
  { id: '2', type: 'medium', title: 'Queue Threshold', description: 'Checkout queue exceeded 8 customers', time: '5 min ago', camera: 'CAM-07' },
  { id: '3', type: 'low', title: 'Staff Required', description: 'Customer waiting in Fitting Room area', time: '8 min ago', camera: 'CAM-12' },
  { id: '4', type: 'high', title: 'Zone Intrusion', description: 'Person detected in restricted storage area', time: '12 min ago', camera: 'CAM-15' },
  { id: '5', type: 'medium', title: 'Crowd Density', description: 'High traffic near promotional display', time: '15 min ago', camera: 'CAM-04' },
];

const mockCameras: CameraFeed[] = [
  { id: 'cam-01', name: 'Main Entrance', location: 'Floor 1', status: 'running', fps: 15, detections: 24 },
  { id: 'cam-02', name: 'Checkout Area', location: 'Floor 1', status: 'running', fps: 15, detections: 18 },
  { id: 'cam-03', name: 'Electronics', location: 'Floor 2', status: 'running', fps: 14, detections: 12 },
  { id: 'cam-04', name: 'Apparel', location: 'Floor 2', status: 'running', fps: 15, detections: 31 },
];

const mockStats: Stats = {
  visitors: 1247,
  visitorsChange: 12.5,
  activeAlerts: 8,
  alertsChange: -23,
  avgDwellTime: '4:32',
  dwellChange: 8.2,
  conversionRate: 23.8,
  conversionChange: 5.1,
};

const WS_BASE_URL = 'ws://localhost:8000/api/v1';

function App() {
  const [currentTime, setCurrentTime] = useState(new Date());
  const [activeNav, setActiveNav] = useState('dashboard');

  // State for real-time data
  const [stats, setStats] = useState<Stats>(mockStats);
  const [alerts, setAlerts] = useState<Alert[]>(mockAlerts);
  const [cameras, setCameras] = useState<CameraFeed[]>(mockCameras);
  const [systemMetrics, setSystemMetrics] = useState<any>(null);

  // WebSocket connections
  const { isConnected: isMetricsConnected } = useWebSocket(`${WS_BASE_URL}/metrics`, {
    onMessage: (data) => {
      if (data.type === 'metrics') {
        const metrics = data as any;
        // Update cameras based on pipelines
        if (metrics.pipelines) {
          setCameras(prev => prev.map(cam => {
            const pipeline = metrics.pipelines.find((p: any) => p.pipeline_id === cam.id);
            if (pipeline) {
              return { ...cam, fps: pipeline.fps, status: pipeline.status };
            }
            return cam;
          }));
        }
        setSystemMetrics(metrics.system);
      }
    },
    reconnectInterval: 5000,
  });

  const { isConnected: isEventsConnected } = useWebSocket(`${WS_BASE_URL}/events`, {
    onMessage: (data) => {
      if (data.type === 'event') {
        const newAlert: Alert = {
          id: Date.now().toString(),
          type: (data.severity as any) || 'medium',
          title: data.event_type || 'New Event',
          description: JSON.stringify(data.payload),
          time: 'Just now',
          camera: data.camera_id || 'Unknown',
        };
        setAlerts(prev => [newAlert, ...prev].slice(0, 50)); // Keep last 50

        // Update stats
        setStats(prev => ({
          ...prev,
          activeAlerts: prev.activeAlerts + 1,
        }));
      }
    },
    reconnectInterval: 5000,
  });

  useEffect(() => {
    const timer = setInterval(() => setCurrentTime(new Date()), 1000);
    return () => clearInterval(timer);
  }, []);

  return (
    <div className="app-container">
      {/* Sidebar */}
      <aside className="sidebar">
        <div className="sidebar-header">
          <div className="logo">
            <div className="logo-icon">👁️</div>
            <div>
              <div className="logo-text">VisionBox</div>
              <div className="logo-subtitle">Retail Analytics</div>
            </div>
          </div>
        </div>

        <nav className="nav-section">
          <div className="nav-section-title">Main</div>
          <div className={`nav-item ${activeNav === 'dashboard' ? 'active' : ''}`} onClick={() => setActiveNav('dashboard')}>
            <span className="nav-icon">📊</span>
            <span>Dashboard</span>
          </div>
          <div className={`nav-item ${activeNav === 'cameras' ? 'active' : ''}`} onClick={() => setActiveNav('cameras')}>
            <span className="nav-icon">📹</span>
            <span>Live Cameras</span>
          </div>
          <div className={`nav-item ${activeNav === 'analytics' ? 'active' : ''}`} onClick={() => setActiveNav('analytics')}>
            <span className="nav-icon">📈</span>
            <span>Analytics</span>
          </div>
          <div className={`nav-item ${activeNav === 'events' ? 'active' : ''}`} onClick={() => setActiveNav('events')}>
            <span className="nav-icon">🔔</span>
            <span>Events</span>
          </div>
        </nav>

        <nav className="nav-section">
          <div className="nav-section-title">Configuration</div>
          <div className={`nav-item ${activeNav === 'zones' ? 'active' : ''}`} onClick={() => setActiveNav('zones')}>
            <span className="nav-icon">🗺️</span>
            <span>Zones</span>
          </div>
          <div className={`nav-item ${activeNav === 'pipelines' ? 'active' : ''}`} onClick={() => setActiveNav('pipelines')}>
            <span className="nav-icon">⚙️</span>
            <span>Pipelines</span>
          </div>
          <div className={`nav-item ${activeNav === 'settings' ? 'active' : ''}`} onClick={() => setActiveNav('settings')}>
            <span className="nav-icon">🔧</span>
            <span>Settings</span>
          </div>
        </nav>

        <div className="sidebar-footer">
          <div className={`status-badge ${isMetricsConnected && isEventsConnected ? 'running' : 'error'}`}>
            <span className="status-dot"></span>
            {isMetricsConnected && isEventsConnected ? 'System Online' : 'Connecting...'}
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="main-content">
        <header className="page-header">
          <div>
            <h1 className="page-title">Retail Dashboard</h1>
            <p className="page-subtitle">
              {currentTime.toLocaleDateString('en-US', { weekday: 'long', year: 'numeric', month: 'long', day: 'numeric' })}
              {' • '}
              {currentTime.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit', second: '2-digit' })}
            </p>
          </div>
          <div className="header-actions">
            <button className="btn btn-secondary">
              📥 Export Report
            </button>
            <button className="btn btn-primary">
              ➕ Add Camera
            </button>
          </div>
        </header>

        {/* Stats Grid */}
        <div className="stats-grid">
          <div className="stat-card info">
            <div className="stat-icon">👥</div>
            <div className="card-title">Today's Visitors</div>
            <div className="card-value">{stats.visitors.toLocaleString()}</div>
            <div className={`card-trend ${stats.visitorsChange >= 0 ? 'up' : 'down'}`}>
              {stats.visitorsChange >= 0 ? '↑' : '↓'} {Math.abs(stats.visitorsChange)}% vs yesterday
            </div>
          </div>

          <div className="stat-card danger">
            <div className="stat-icon">⚠️</div>
            <div className="card-title">Active Alerts</div>
            <div className="card-value">{stats.activeAlerts}</div>
            <div className={`card-trend ${stats.alertsChange <= 0 ? 'up' : 'down'}`}>
              {stats.alertsChange <= 0 ? '↓' : '↑'} {Math.abs(stats.alertsChange)}% vs yesterday
            </div>
          </div>

          <div className="stat-card success">
            <div className="stat-icon">⏱️</div>
            <div className="card-title">Avg. Dwell Time</div>
            <div className="card-value">{stats.avgDwellTime}</div>
            <div className={`card-trend ${stats.dwellChange >= 0 ? 'up' : 'down'}`}>
              {stats.dwellChange >= 0 ? '↑' : '↓'} {Math.abs(stats.dwellChange)}% vs yesterday
            </div>
          </div>

          <div className="stat-card warning">
            <div className="stat-icon">💰</div>
            <div className="card-title">Conversion Rate</div>
            <div className="card-value">{stats.conversionRate}%</div>
            <div className={`card-trend ${stats.conversionChange >= 0 ? 'up' : 'down'}`}>
              {stats.conversionChange >= 0 ? '↑' : '↓'} {Math.abs(stats.conversionChange)}% vs yesterday
            </div>
          </div>
        </div>

        {/* Main Dashboard Grid */}
        <div className="dashboard-grid">
          {/* Video Feeds */}
          <div>
            <div className="card-header" style={{ marginBottom: '1rem' }}>
              <h2 style={{ fontSize: '1.1rem', fontWeight: 600 }}>📹 Live Camera Feeds</h2>
            </div>
            <div className="video-grid">
              {cameras.map(camera => (
                <VideoFeed
                  key={camera.id}
                  camera={camera}
                  wsUrl={`${WS_BASE_URL}/frames/${camera.id}`}
                />
              ))}
            </div>
          </div>

          {/* Alerts Panel */}
          <div className="alerts-panel">
            <div className="panel-header">
              <div className="panel-title">
                🔔 Recent Alerts
                <span className="alert-count">{alerts.length}</span>
              </div>
              <button className="btn btn-secondary" style={{ padding: '0.25rem 0.75rem', fontSize: '0.8rem' }}>
                View All
              </button>
            </div>
            <div className="alerts-list">
              {alerts.map(alert => (
                <div key={alert.id} className="alert-item">
                  <div className={`alert-icon ${alert.type}`}>
                    {alert.type === 'high' ? '🚨' : alert.type === 'medium' ? '⚠️' : 'ℹ️'}
                  </div>
                  <div className="alert-content">
                    <div className="alert-title">{alert.title}</div>
                    <div className="alert-description">{alert.description}</div>
                    <div className="alert-description" style={{ marginTop: '4px' }}>
                      📹 {alert.camera}
                    </div>
                  </div>
                  <div className="alert-time">{alert.time}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </main>
    </div>
  )
}

export default App
