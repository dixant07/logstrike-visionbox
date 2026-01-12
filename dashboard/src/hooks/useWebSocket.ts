import { useState, useEffect, useCallback, useRef } from 'react';

// Message types
type MessageType =
    | 'connected'
    | 'frame'
    | 'inference'
    | 'event'
    | 'metrics'
    | 'error'
    | 'pong'
    | 'subscribed'
    | 'unsubscribed';

interface WebSocketMessage {
    type: MessageType;
    [key: string]: any;
}

interface WebSocketOptions {
    onMessage?: (data: WebSocketMessage) => void;
    onConnect?: () => void;
    onDisconnect?: () => void;
    onError?: (error: Event) => void;
    reconnectInterval?: number;
    autoConnect?: boolean;
}

export const useWebSocket = (url: string, options: WebSocketOptions = {}) => {
    const [isConnected, setIsConnected] = useState(false);
    const [lastMessage, setLastMessage] = useState<WebSocketMessage | null>(null);
    const ws = useRef<WebSocket | null>(null);
    const reconnectTimeout = useRef<number | null>(null);

    const connect = useCallback(() => {
        try {
            if (ws.current?.readyState === WebSocket.OPEN) return;

            // Close existing connection if any
            if (ws.current) {
                ws.current.close();
            }

            console.log(`Connecting to WebSocket: ${url}`);
            const socket = new WebSocket(url);

            socket.onopen = () => {
                console.log('WebSocket Connected');
                setIsConnected(true);
                options.onConnect?.();

                // Clear any reconnection timeout
                if (reconnectTimeout.current) {
                    window.clearTimeout(reconnectTimeout.current);
                    reconnectTimeout.current = null;
                }
            };

            socket.onclose = () => {
                console.log('WebSocket Disconnected');
                setIsConnected(false);
                options.onDisconnect?.();
                ws.current = null;

                // Attempt reconnection
                if (options.reconnectInterval !== 0) {
                    const interval = options.reconnectInterval || 3000;
                    console.log(`Reconnecting in ${interval}ms...`);
                    reconnectTimeout.current = window.setTimeout(connect, interval);
                }
            };

            socket.onerror = (error) => {
                console.error('WebSocket Error:', error);
                options.onError?.(error);
            };

            socket.onmessage = (event) => {
                try {
                    const data = JSON.parse(event.data);
                    setLastMessage(data);
                    options.onMessage?.(data);
                } catch (e) {
                    console.error('Failed to parse WebSocket message:', e);
                }
            };

            ws.current = socket;
        } catch (error) {
            console.error('Connection failed:', error);
            // Retry connection on failure
            const interval = options.reconnectInterval || 3000;
            reconnectTimeout.current = window.setTimeout(connect, interval);
        }
    }, [url, options]);

    const disconnect = useCallback(() => {
        if (reconnectTimeout.current) {
            window.clearTimeout(reconnectTimeout.current);
            reconnectTimeout.current = null;
        }

        if (ws.current) {
            ws.current.close();
            ws.current = null;
        }
        setIsConnected(false);
    }, []);

    const send = useCallback((data: any) => {
        if (ws.current && ws.current.readyState === WebSocket.OPEN) {
            ws.current.send(JSON.stringify(data));
            return true;
        }
        return false;
    }, []);

    // Initial connection
    useEffect(() => {
        if (options.autoConnect !== false) {
            connect();
        }

        return () => {
            disconnect();
        };
    }, [connect, disconnect, options.autoConnect]);

    return {
        isConnected,
        lastMessage,
        send,
        connect,
        disconnect,
    };
};
