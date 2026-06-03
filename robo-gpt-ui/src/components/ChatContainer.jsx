import { useEffect, useRef, useState, memo, useCallback } from 'react';
import { Bot, Cpu, Cog, CircuitBoard, Wifi } from 'lucide-react';
import InputBox from './InputBox';
import MessageBubble from './MessageBubble';
import TypingIndicator from './chat/TypingIndicator';
import FileDropZone from './FileDropZone';

/* ===== Animated SVG Ring Logo ===== */
const ICONS = [Bot, Cpu, Cog, CircuitBoard, Wifi];

function LogoRing() {
    const [iconIdx, setIconIdx] = useState(0);
    const [fading, setFading] = useState(false);

    useEffect(() => {
        const t = setInterval(() => {
            setFading(true);
            setTimeout(() => { setIconIdx(i => (i + 1) % ICONS.length); setFading(false); }, 350);
        }, 2800);
        return () => clearInterval(t);
    }, []);

    const Icon = ICONS[iconIdx];

    return (
        <div className="logo-float-wrap logo-ring-wrap" style={{ position: 'relative', width: 96, height: 96, marginBottom: 24 }}>
            {/* SVG ring with animated arcs */}
            <svg
                className="logo-svg"
                viewBox="0 0 96 96"
                style={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }}
            >
                {/* Static outer track */}
                <circle cx="48" cy="48" r="44" fill="none" stroke="#1e3a6e" strokeWidth="1" opacity="0.5" />
                {/* Static inner track */}
                <circle cx="48" cy="48" r="34" fill="none" stroke="#1e3a6e" strokeWidth="0.75" opacity="0.35" />

                {/* Rotating arc 1 — clockwise */}
                <circle
                    className="arc-cw"
                    cx="48" cy="48" r="44"
                    fill="none"
                    stroke="#2563EB"
                    strokeWidth="2.5"
                    strokeDasharray="55 221"
                    strokeLinecap="round"
                    opacity="0.95"
                />

                {/* Rotating arc 2 — counter-clockwise */}
                <circle
                    className="arc-ccw"
                    cx="48" cy="48" r="34"
                    fill="none"
                    stroke="#3b82f6"
                    strokeWidth="1.5"
                    strokeDasharray="35 179"
                    strokeLinecap="round"
                    opacity="0.6"
                />

                {/* Tick marks on outer ring */}
                {[0, 60, 120, 180, 240, 300].map((deg) => {
                    const r = (deg * Math.PI) / 180;
                    return (
                        <line
                            key={deg}
                            x1={48 + 44 * Math.cos(r)} y1={48 + 44 * Math.sin(r)}
                            x2={48 + 39 * Math.cos(r)} y2={48 + 39 * Math.sin(r)}
                            stroke="#2563EB" strokeWidth="1.5" opacity="0.35"
                        />
                    );
                })}

                {/* Inner fill */}
                <circle cx="48" cy="48" r="24" fill="#0d1117" stroke="#21262d" strokeWidth="1" />

                {/* Pulsing center dot */}
                <circle cx="48" cy="48" r="3.5" fill="#2563EB">
                    <animate attributeName="r" values="3;5;3" dur="2.5s" repeatCount="indefinite" />
                    <animate attributeName="opacity" values="1;0.5;1" dur="2.5s" repeatCount="indefinite" />
                </circle>
            </svg>

            {/* Center icon — fades between robotics icons */}
            <div style={{
                position: 'absolute', inset: 0, display: 'flex', alignItems: 'center', justifyContent: 'center',
                transition: 'opacity 350ms ease, transform 350ms ease',
                opacity: fading ? 0 : 1,
                transform: fading ? 'scale(0.75)' : 'scale(1)',
            }}>
                <Icon size={20} color="#2563EB" strokeWidth={1.75} />
            </div>
        </div>
    );
}

/* ===== Suggestion Chips ===== */
const CHIPS = [
    'Explain inverse kinematics',
    'Tune a PID controller',
    'ROS2 node setup guide',
    'STM32 PWM configuration',
];

/* ===== Landing Hero ===== */
function LandingHero({ onSend }) {
    return (
        <div
            className="hero-grid"
            style={{
                flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center',
                justifyContent: 'center', padding: '0 20px',
                position: 'relative',
            }}
        >
            {/* Radial gradient glow behind logo only */}
            <div style={{
                position: 'absolute',
                width: 320, height: 320,
                background: 'radial-gradient(circle, rgba(37,99,235,0.10) 0%, transparent 70%)',
                borderRadius: '50%',
                pointerEvents: 'none',
            }} />

            <div style={{ position: 'relative', zIndex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', width: '100%', maxWidth: 640, padding: '0 16px', textAlign: 'center' }}>
                <LogoRing />

                <h1 className="heading hero-title" style={{
                    fontFamily: 'var(--font-head)', fontSize: 36, fontWeight: 700,
                    color: '#f0f6fc', letterSpacing: '-0.03em', marginBottom: 8,
                }}>Rovix</h1>

                <p className="hero-sub" style={{ fontSize: 14, color: '#484f58', marginBottom: 36, letterSpacing: '0.02em' }}>
                    Robotics Intelligence System
                </p>

                {/* Input */}
                <div style={{ width: '100%', maxWidth: 640, marginBottom: 16 }}>
                    <InputBox onSend={onSend} disabled={false} />
                </div>

                {/* Suggestion chips */}
                <div className="chips-row" style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'center', gap: 8 }}>
                    {CHIPS.map(chip => (
                        <button
                            key={chip}
                            onClick={() => onSend(chip)}
                            className="chip"
                            style={{
                                padding: '7px 14px', borderRadius: 20,
                                border: '1px solid #21262d',
                                background: '#0d1117',
                                fontSize: 12, color: '#8b949e', cursor: 'pointer',
                                transition: 'all 150ms',
                                fontFamily: 'var(--font-body)',
                            }}
                            onMouseEnter={e => { e.currentTarget.style.borderColor = 'rgba(37,99,235,0.4)'; e.currentTarget.style.color = '#f0f6fc'; e.currentTarget.style.background = 'rgba(37,99,235,0.07)'; }}
                            onMouseLeave={e => { e.currentTarget.style.borderColor = '#21262d'; e.currentTarget.style.color = '#8b949e'; e.currentTarget.style.background = '#0d1117'; }}
                        >
                            {chip}
                        </button>
                    ))}
                </div>

                <p style={{ marginTop: 20, fontSize: 11, color: '#484f58' }}>
                    Rovix can make mistakes. Verify critical calculations.
                </p>
            </div>
        </div>
    );
}

/* ===== Chat Feed ===== */
function ChatFeed({ messages, isTyping }) {
    const bottomRef = useRef(null);

    useEffect(() => {
        bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
    }, [messages, isTyping]);

    return (
        <div style={{ flex: 1, overflowY: 'auto', minHeight: 0 }}>
            <div style={{ maxWidth: 768, margin: '0 auto', padding: '32px 24px', display: 'flex', flexDirection: 'column', gap: 28 }}>
                {messages
                    .filter(msg => msg != null)
                    .map((msg, i) => <MessageBubble key={i} message={msg} />)}
                {isTyping && <TypingIndicator status={typeof isTyping === 'string' ? isTyping : undefined} />}
                <div ref={bottomRef} style={{ height: 4 }} />
            </div>
        </div>
    );
}

/* ===== Main Container ===== */
const ChatContainer = memo(function ChatContainer({ messages, isTyping, onSend }) {
    if (messages.length === 0) return <LandingHero onSend={onSend} />;

    /**
     * Send a file to the backend /api/upload endpoint.
     * On success/failure, inject a message into the chat via onSend.
     */
    const handleFileUpload = useCallback(async (file) => {
        if (!file) return;

        const formData = new FormData();
        formData.append('file', file);

        try {
            const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000';
            const response = await fetch(`${API_BASE}/api/upload`, {
                method: 'POST',
                body: formData,
            });

            if (!response.ok) {
                const err = await response.json().catch(() => ({ detail: response.statusText }));
                onSend(`[SYSTEM] ❌ Upload failed for "${file.name}": ${err.detail || response.statusText}`);
                return;
            }

            const result = await response.json();
            console.log('[FileUpload] Upload result:', result);
            onSend(
                `[SYSTEM] 📎 File uploaded: **${result.filename}** ` +
                `— type \`summarize ${result.saved_to}\` to analyse it.`
            );
        } catch (err) {
            console.error('[FileUpload] Network error:', err);
            onSend(`[SYSTEM] ❌ Network error uploading "${file.name}": ${err.message}`);
        }
    }, [onSend]);

    return (
        <>
            <ChatFeed messages={messages} isTyping={isTyping} />
            <div style={{ flexShrink: 0, background: 'rgba(8,9,10,0.95)', borderTop: '1px solid #21262d', backdropFilter: 'blur(12px)' }}>
                <div style={{ maxWidth: 768, margin: '0 auto', padding: '12px 24px 16px' }}>
                    <InputBox onSend={onSend} disabled={isTyping} />
                    <FileDropZone onFile={handleFileUpload} />
                    <p style={{ textAlign: 'center', fontSize: 11, color: '#484f58', marginTop: 8 }}>
                        Rovix can make mistakes. Verify critical calculations.
                    </p>
                </div>
            </div>
        </>
    );
});

export default ChatContainer;
