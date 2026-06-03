import { PanelLeft } from 'lucide-react';

export default function Topbar({ onToggleSidebar, sidebarOpen }) {
    return (
        <header style={{
            height: 48, flexShrink: 0, display: 'flex', alignItems: 'center',
            background: 'rgba(8,9,10,0.95)', borderBottom: '1px solid #21262d',
            backdropFilter: 'blur(12px)', position: 'relative', zIndex: 10,
            padding: '0 16px',
        }}>
            <button
                onClick={onToggleSidebar}
                style={{
                    width: 32, height: 32, display: 'flex', alignItems: 'center', justifyContent: 'center',
                    borderRadius: 8, border: 'none', background: 'transparent', color: '#8b949e',
                    cursor: 'pointer', transition: 'all 150ms', marginRight: 12,
                }}
                onMouseEnter={e => { e.currentTarget.style.background = '#161b22'; e.currentTarget.style.color = '#f0f6fc'; }}
                onMouseLeave={e => { e.currentTarget.style.background = 'transparent'; e.currentTarget.style.color = '#8b949e'; }}
            >
                <PanelLeft size={17} />
            </button>

            {/* Centered heading */}
            <div style={{ position: 'absolute', left: '50%', transform: 'translateX(-50%)', display: 'flex', alignItems: 'center', gap: 8 }}>
                <span style={{ fontFamily: 'var(--font-head)', fontWeight: 700, fontSize: 15, color: '#f0f6fc', letterSpacing: '-0.01em' }}>
                    Rovix R1
                </span>
            </div>
        </header>
    );
}
