import { useState, useRef, useEffect, useCallback } from 'react';
import { Terminal as TerminalIcon, Plus, Trash2, Send, ShieldAlert, Monitor, CheckCircle } from 'lucide-react';
import { Terminal } from 'xterm';
import { FitAddon } from 'xterm-addon-fit';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import './ROSPage.css';

const _API = import.meta.env.VITE_API_URL || 'http://localhost:8000';
const WS_URL = _API.replace(/^http/, 'ws') + '/ws/ros';

/* ── Detect OS ── */
function detectOS() {
  const ua = navigator.userAgent.toLowerCase();
  if (ua.includes('linux')) return 'Linux';
  if (ua.includes('win')) return 'Windows / WSL2';
  if (ua.includes('mac')) return 'macOS';
  return 'Unknown';
}

export default function ROSPage() {
  const [messages, setMessages] = useState([]);
  const [inputValue, setInputValue] = useState('');
  const [isConnected, setIsConnected] = useState(false);
  const [isAgentRunning, setIsAgentRunning] = useState(false);
  const [pendingPermission, setPendingPermission] = useState(null);
  const [waitingForConfirmation, setWaitingForConfirmation] = useState(false);

  const termRef = useRef(null);          // DOM container
  const xtermRef = useRef(null);         // Terminal instance
  const fitAddonRef = useRef(null);      // FitAddon instance
  const wsRef = useRef(null);            // WebSocket
  const messagesEndRef = useRef(null);   // auto-scroll anchor
  const reconnectTimer = useRef(null);

  const osName = detectOS();

  /* ════════════════════════════════════════════
     xterm.js initialization
     ════════════════════════════════════════════ */
  useEffect(() => {
    if (!termRef.current) return;

    const term = new Terminal({
      cursorBlink: true,
      fontFamily: '"Fira Code", "Cascadia Code", "Consolas", monospace',
      fontSize: 13,
      lineHeight: 1.4,
      theme: {
        background: '#0d1117',
        foreground: '#c9d1d9',
        cursor: '#58a6ff',
        selectionBackground: 'rgba(37,99,235,0.3)',
        black: '#0d1117',
        red: '#f85149',
        green: '#3fb950',
        yellow: '#d29922',
        blue: '#58a6ff',
        magenta: '#bc8cff',
        cyan: '#39d2c0',
        white: '#c9d1d9',
      },
      scrollback: 5000,
      convertEol: true,
    });

    const fitAddon = new FitAddon();
    term.loadAddon(fitAddon);
    term.open(termRef.current);

    // Delay fit to ensure container has rendered
    requestAnimationFrame(() => {
      try { fitAddon.fit(); } catch { /* ignore */ }
    });

    // Welcome message
    term.writeln('\x1b[1;34m╔══════════════════════════════════════════╗\x1b[0m');
    term.writeln('\x1b[1;34m║\x1b[0m  \x1b[1;37mRovix ROS Agent\x1b[0m                         \x1b[1;34m║\x1b[0m');
    term.writeln('\x1b[1;34m╚══════════════════════════════════════════╝\x1b[0m');
    term.writeln('');
    term.writeln('\x1b[90mDescribe your ROS task in the chat panel →\x1b[0m');
    term.writeln('');

    xtermRef.current = term;
    fitAddonRef.current = fitAddon;

    // Resize observer
    const ro = new ResizeObserver(() => {
      try { fitAddon.fit(); } catch { /* ignore */ }
    });
    ro.observe(termRef.current);

    return () => {
      ro.disconnect();
      term.dispose();
      xtermRef.current = null;
      fitAddonRef.current = null;
    };
  }, []);

  /* ════════════════════════════════════════════
     WebSocket connection
     ════════════════════════════════════════════ */
  const connectWS = useCallback(() => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) return;

    try {
      const ws = new WebSocket(WS_URL);

      ws.onopen = () => {
        setIsConnected(true);
        if (reconnectTimer.current) {
          clearTimeout(reconnectTimer.current);
          reconnectTimer.current = null;
        }
      };

      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);

          switch (data.type) {
            case 'terminal_output':
              if (xtermRef.current && data.data) {
                xtermRef.current.write(data.data);
              }
              break;

            case 'agent_message':
              setMessages(prev => [...prev, {
                type: 'agent',
                content: data.content || '',
                style: data.style || 'status',
                timestamp: Date.now(),
              }]);
              if (data.style === 'plan') {
                setWaitingForConfirmation(true);
              }
              break;

            case 'permission_request':
              setPendingPermission({
                command: data.command || '',
                reason: data.reason || '',
              });
              break;

            case 'agent_done':
              setIsAgentRunning(false);
              setWaitingForConfirmation(false);
              setMessages(prev => [...prev, {
                type: 'agent',
                content: '✅ Task complete',
                style: 'done',
                timestamp: Date.now(),
              }]);
              break;

            default:
              break;
          }
        } catch {
          // skip malformed JSON
        }
      };

      ws.onclose = () => {
        setIsConnected(false);
        wsRef.current = null;
        // Auto reconnect after 3s
        reconnectTimer.current = setTimeout(connectWS, 3000);
      };

      ws.onerror = () => {
        setIsConnected(false);
      };

      wsRef.current = ws;
    } catch {
      setIsConnected(false);
    }
  }, []);

  useEffect(() => {
    connectWS();
    return () => {
      if (reconnectTimer.current) clearTimeout(reconnectTimer.current);
      if (wsRef.current) {
        wsRef.current.onclose = null; // prevent reconnect on unmount
        wsRef.current.close();
      }
    };
  }, [connectWS]);

  /* ════════════════════════════════════════════
     Auto-scroll agent messages
     ════════════════════════════════════════════ */
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  /* ════════════════════════════════════════════
     Send message
     ════════════════════════════════════════════ */
  const handleSend = useCallback(() => {
    const text = inputValue.trim();
    if (!text) return;

    // Add user message to agent panel
    setMessages(prev => [...prev, {
      type: 'user',
      content: text,
      style: 'user',
      timestamp: Date.now(),
    }]);

    // Send via WebSocket
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({
        type: 'user_message',
        content: text,
      }));
      setIsAgentRunning(true);
      setWaitingForConfirmation(false);
    }

    setInputValue('');
  }, [inputValue]);

  const handleKeyDown = useCallback((e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  }, [handleSend]);

  /* ════════════════════════════════════════════
     Permission dialog handlers
     ════════════════════════════════════════════ */
  const handlePermission = useCallback((granted) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({
        type: granted ? 'permission_granted' : 'permission_denied',
      }));
    }
    setPendingPermission(null);
  }, []);

  const handleProceed = useCallback(() => {
    setMessages(prev => [...prev, {
      type: 'user',
      content: 'proceed',
      style: 'user',
      timestamp: Date.now(),
    }]);
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({
        type: 'user_message',
        content: 'proceed',
      }));
    }
    setWaitingForConfirmation(false);
    setIsAgentRunning(true);
  }, []);

  /* ════════════════════════════════════════════
     Top bar actions
     ════════════════════════════════════════════ */
  const handleNewSession = useCallback(() => {
    setMessages([]);
    setIsAgentRunning(false);
    setWaitingForConfirmation(false);
    setPendingPermission(null);
    if (xtermRef.current) {
      xtermRef.current.clear();
      xtermRef.current.writeln('\x1b[90m— New session started —\x1b[0m');
      xtermRef.current.writeln('');
    }
  }, []);

  const handleClearTerminal = useCallback(() => {
    if (xtermRef.current) {
      xtermRef.current.clear();
    }
  }, []);

  /* ════════════════════════════════════════════
     Render
     ════════════════════════════════════════════ */
  return (
    <div className="ros-page">
      {/* ── Top bar ── */}
      <div className="ros-topbar">
        <div className="ros-topbar-left">
          <div className="ros-topbar-icon">
            <TerminalIcon size={18} color="#2563EB" strokeWidth={1.8} />
          </div>
          <h1 className="ros-topbar-title">ROS Workspace</h1>
        </div>

        <div className="ros-topbar-center">
          {/* OS badge */}
          <span className="ros-badge">
            <Monitor size={12} />
            {osName}
          </span>

          {/* Connection status */}
          <span className="ros-badge">
            <span className={`ros-status-dot ${isConnected ? 'online' : 'offline'}`} />
            {isConnected ? 'Agent Ready' : 'Agent Offline'}
          </span>
        </div>

        <div className="ros-topbar-right">
          <button className="ros-btn" onClick={handleNewSession}>
            <Plus size={14} />
            New Session
          </button>
          <button className="ros-btn" onClick={handleClearTerminal}>
            <Trash2 size={14} />
            Clear Terminal
          </button>
        </div>
      </div>

      {/* ── Main panels ── */}
      <div className="ros-panels">
        {/* Terminal panel (left 60%) */}
        <div className="ros-terminal-panel">
          <div className="ros-terminal-container" ref={termRef} />
        </div>

        {/* Agent panel (right 40%) */}
        <div className="ros-agent-panel">
          {/* Messages area (top 60%) */}
          <div className="ros-agent-messages">
            {messages.length === 0 ? (
              <div className="ros-msg-empty">
                Agent messages will appear here…
              </div>
            ) : (
              messages.map((msg, i) => (
                <div key={i} className={`ros-msg ${msg.style || ''}`}>
                  {msg.type === 'user' && (
                    <div style={{ fontSize: 10, color: '#484f58', marginBottom: 4, fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                      You
                    </div>
                  )}
                  {msg.type === 'agent' && msg.style === 'plan' ? (
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>
                      {msg.content}
                    </ReactMarkdown>
                  ) : (
                    <span>{msg.content}</span>
                  )}
                </div>
              ))
            )}
            <div ref={messagesEndRef} />
          </div>

          {/* Chat input (bottom 40%) */}
          <div className="ros-chat-input-area">
            {waitingForConfirmation && (
              <button className="ros-proceed-btn" onClick={handleProceed}>
                <CheckCircle size={16} />
                Proceed with Plan
              </button>
            )}
            <textarea
              className="ros-chat-textarea"
              placeholder={waitingForConfirmation ? 'Type "proceed" or click the button above…' : 'Describe your ROS task...'}
              value={inputValue}
              onChange={e => setInputValue(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={isAgentRunning && !waitingForConfirmation}
              rows={4}
            />
            <button
              className="ros-send-btn"
              onClick={handleSend}
              disabled={(isAgentRunning && !waitingForConfirmation) || !inputValue.trim()}
            >
              <Send size={16} />
              {isAgentRunning && !waitingForConfirmation ? 'Agent Running…' : 'Send'}
            </button>
          </div>
        </div>
      </div>

      {/* ── Permission Modal ── */}
      {pendingPermission && (
        <div className="ros-modal-overlay" onClick={() => setPendingPermission(null)}>
          <div className="ros-modal" onClick={e => e.stopPropagation()}>
            <h2>
              <ShieldAlert size={20} color="#d29922" />
              Agent needs permission
            </h2>
            <div className="ros-modal-command">
              {pendingPermission.command}
            </div>
            <p className="ros-modal-reason">
              {pendingPermission.reason}
            </p>
            <div className="ros-modal-actions">
              <button className="ros-modal-deny" onClick={() => handlePermission(false)}>
                Deny
              </button>
              <button className="ros-modal-allow" onClick={() => handlePermission(true)}>
                Allow
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
