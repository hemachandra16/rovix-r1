import { useState } from 'react';
import { Plus, MessageSquare, Settings, PanelLeftClose, Cpu, ChevronRight, LogOut, Terminal, Box } from 'lucide-react';

const TOOLS = [
    { id: 'ros', label: 'ROS Workspace', Icon: Terminal },
    { id: 'cad', label: 'CAD Generator', Icon: Box },
    { id: 'sim', label: 'Simulation',    Icon: Cpu },
];

export default function Sidebar({ isOpen, onToggle, onNewChat, user, onSignOut, conversations, currentChatId, onSelectChat, activeMode, onModeChange }) {
    const [userMenuOpen, setUserMenuOpen] = useState(false);

    const userInitial = user?.displayName ? user.displayName.charAt(0).toUpperCase() : (user?.email ? user.email.charAt(0).toUpperCase() : 'U');
    const userName = user?.displayName || 'User';
    const userEmail = user?.email || 'No email';

    return (
        <>
            {isOpen && (
                <div
                    className="fixed inset-0 z-40 lg:hidden"
                    style={{ background: 'rgba(8,9,10,0.7)', backdropFilter: 'blur(4px)' }}
                    onClick={onToggle}
                />
            )}

            <aside
                style={{
                    width: 'min(260px, 85vw)',
                    background: 'rgba(13,17,23,0.96)',
                    backdropFilter: 'blur(16px)',
                    borderRight: '1px solid #21262d',
                    zIndex: 50,
                    transform: isOpen ? 'translateX(0)' : 'translateX(-100%)',
                    transition: 'transform 300ms cubic-bezier(0.4,0,0.2,1)',
                }}
                className="fixed top-0 left-0 h-full lg:relative lg:z-auto flex flex-col shrink-0"
            >
                {/* Brand row — its own section with clear bottom border */}
                <div style={{ padding: '16px 16px 14px', borderBottom: '1px solid #21262d', flexShrink: 0 }}>
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                            <div style={{
                                width: 28, height: 28, borderRadius: 8,
                                background: 'linear-gradient(135deg, #1d4ed8, #2563EB)',
                                display: 'flex', alignItems: 'center', justifyContent: 'center',
                                boxShadow: '0 0 12px rgba(37,99,235,0.4)', flexShrink: 0,
                            }}>
                                <Cpu size={14} color="#fff" strokeWidth={2} />
                            </div>
                            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                                <span style={{ fontFamily: 'var(--font-head)', fontWeight: 700, fontSize: 15, color: '#f0f6fc', letterSpacing: '-0.01em' }}>Rovix R1</span>
                            </div>
                        </div>
                        <button
                            onClick={onToggle}
                            style={{ color: '#484f58', padding: 6, borderRadius: 6, cursor: 'pointer', border: 'none', background: 'transparent', flexShrink: 0 }}
                            onMouseEnter={e => e.currentTarget.style.background = '#161b22'}
                            onMouseLeave={e => e.currentTarget.style.background = 'transparent'}
                        >
                            <PanelLeftClose size={15} />
                        </button>
                    </div>
                </div>

                {/* New Conversation — clearly separate section below brand */}
                <div style={{ padding: '14px 12px 10px', borderBottom: '1px solid #21262d', flexShrink: 0 }}>
                    <button
                        onClick={() => {
                            onNewChat();
                            onModeChange('chat');
                            if (window.innerWidth < 1024) onToggle();
                        }}
                        style={{
                            width: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center',
                            gap: 8, padding: '10px 14px', borderRadius: 10,
                            border: '1px solid rgba(37,99,235,0.35)',
                            color: '#2563EB', fontSize: 13, fontWeight: 500, cursor: 'pointer',
                            background: 'rgba(37,99,235,0.06)',
                            transition: 'all 200ms',
                        }}
                        onMouseEnter={e => { e.currentTarget.style.background = 'rgba(37,99,235,0.12)'; e.currentTarget.style.borderColor = 'rgba(37,99,235,0.6)'; }}
                        onMouseLeave={e => { e.currentTarget.style.background = 'rgba(37,99,235,0.06)'; e.currentTarget.style.borderColor = 'rgba(37,99,235,0.35)'; }}
                    >
                        <Plus size={14} strokeWidth={2.5} />
                        New Conversation
                    </button>
                </div>

                {/* History */}
                <div style={{ flex: 1, overflowY: 'auto', padding: '10px 8px' }}>
                    <p style={{ padding: '6px 10px', fontSize: 10, fontWeight: 600, color: '#484f58', letterSpacing: '0.1em', textTransform: 'uppercase' }}>
                        Recent
                    </p>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 2, marginTop: 4 }}>
                        {conversations && conversations.map((chat) => {
                            const active = (chat.id === currentChatId);
                            let timeStr = '';
                            if (chat.createdAt && chat.createdAt.seconds) {
                                const diff = Date.now() - chat.createdAt.seconds * 1000;
                                const hrs = Math.floor(diff / (1000 * 60 * 60));
                                if (hrs < 1) timeStr = 'Just now';
                                else if (hrs < 24) timeStr = `${hrs}h ago`;
                                else timeStr = `${Math.floor(hrs / 24)}d ago`;
                            }
                            return (
                                <button
                                    key={chat.id}
                                    onClick={() => {
                                        onSelectChat(chat.id);
                                        onModeChange('chat');
                                        if (window.innerWidth < 1024) onToggle();
                                    }}
                                    style={{
                                        width: '100%', textAlign: 'left',
                                        padding: '9px 10px', borderRadius: 8, cursor: 'pointer',
                                        display: 'flex', alignItems: 'flex-start', gap: 9,
                                        background: active ? 'rgba(37,99,235,0.1)' : 'transparent',
                                        border: 'none',
                                        borderLeft: active ? '2px solid #2563EB' : '2px solid transparent',
                                        transition: 'all 150ms',
                                    }}
                                    onMouseEnter={e => { if (!active) e.currentTarget.style.background = '#161b22'; }}
                                    onMouseLeave={e => { if (!active) e.currentTarget.style.background = 'transparent'; }}
                                >
                                    <MessageSquare size={13} style={{ color: active ? '#2563EB' : '#484f58', marginTop: 2, flexShrink: 0 }} />
                                    <div style={{ minWidth: 0, flex: 1 }}>
                                        <div style={{ fontSize: 13, color: active ? '#f0f6fc' : '#8b949e', fontWeight: active ? 500 : 400, whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                                            {chat.title || 'Untitled'}
                                        </div>
                                        <div style={{ fontSize: 10, color: '#484f58', marginTop: 1 }}>{timeStr}</div>
                                    </div>
                                </button>
                            )
                        })}
                    </div>
                </div>

                {/* Tools */}
                <div style={{ padding: '10px 8px', borderTop: '1px solid #21262d', flexShrink: 0 }}>
                    <p style={{ padding: '6px 10px', fontSize: 10, fontWeight: 600, color: '#484f58', letterSpacing: '0.1em', textTransform: 'uppercase' }}>
                        Tools
                    </p>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 2, marginTop: 4 }}>
                        {TOOLS.map(({ id, label, Icon }) => {
                            const active = activeMode === id;
                            return (
                                <button
                                    key={id}
                                    onClick={() => {
                                        onModeChange(id);
                                        if (window.innerWidth < 1024) onToggle();
                                    }}
                                    style={{
                                        width: '100%', textAlign: 'left',
                                        padding: '9px 10px', borderRadius: 8, cursor: 'pointer',
                                        display: 'flex', alignItems: 'center', gap: 9,
                                        background: active ? 'rgba(37,99,235,0.1)' : 'transparent',
                                        border: 'none',
                                        borderLeft: active ? '2px solid #2563EB' : '2px solid transparent',
                                        transition: 'all 150ms',
                                    }}
                                    onMouseEnter={e => { if (!active) e.currentTarget.style.background = '#161b22'; }}
                                    onMouseLeave={e => { if (!active) e.currentTarget.style.background = active ? 'rgba(37,99,235,0.1)' : 'transparent'; }}
                                >
                                    <Icon size={14} style={{ color: active ? '#2563EB' : '#484f58', flexShrink: 0 }} />
                                    <span style={{ fontSize: 13, color: active ? '#f0f6fc' : '#8b949e', fontWeight: active ? 500 : 400 }}>
                                        {label}
                                    </span>
                                </button>
                            );
                        })}
                    </div>
                </div>

                {/* Bottom */}
                <div style={{ padding: '8px', borderTop: '1px solid #21262d', position: 'relative' }}>
                    {userMenuOpen && (
                        <div style={{
                            position: 'absolute', bottom: 'calc(100% + 4px)', left: 8, right: 8,
                            background: '#161b22', border: '1px solid #30363d', borderRadius: 8,
                            padding: 4, zIndex: 60, boxShadow: '0 4px 12px rgba(0,0,0,0.5)',
                        }}>
                            <button
                                onClick={onSignOut}
                                style={{
                                    width: '100%', display: 'flex', alignItems: 'center', gap: 8, padding: '8px 10px',
                                    borderRadius: 6, background: 'transparent', border: 'none', cursor: 'pointer',
                                    color: '#f85149', fontSize: 13, fontWeight: 500, transition: 'all 150ms',
                                    textAlign: 'left'
                                }}
                                onMouseEnter={e => e.currentTarget.style.background = 'rgba(248,81,73,0.1)'}
                                onMouseLeave={e => e.currentTarget.style.background = 'transparent'}
                            >
                                <LogOut size={14} />
                                Sign out
                            </button>
                        </div>
                    )}

                    <button
                        style={{ width: '100%', display: 'flex', alignItems: 'center', gap: 9, padding: '9px 10px', borderRadius: 8, background: 'transparent', border: 'none', cursor: 'pointer', color: '#8b949e', fontSize: 13, transition: 'all 150ms' }}
                        onMouseEnter={e => { e.currentTarget.style.background = '#161b22'; e.currentTarget.style.color = '#f0f6fc'; }}
                        onMouseLeave={e => { e.currentTarget.style.background = 'transparent'; e.currentTarget.style.color = '#8b949e'; }}
                    >
                        <Settings size={15} style={{ flexShrink: 0 }} />
                        Settings
                    </button>
                    <button
                        onClick={() => setUserMenuOpen(!userMenuOpen)}
                        style={{ width: '100%', display: 'flex', alignItems: 'center', gap: 9, padding: '9px 10px', borderRadius: 8, background: 'transparent', border: 'none', cursor: 'pointer', transition: 'all 150ms', marginTop: 2 }}
                        onMouseEnter={e => e.currentTarget.style.background = '#161b22'}
                        onMouseLeave={e => e.currentTarget.style.background = 'transparent'}
                    >
                        <div style={{
                            width: 30, height: 30, borderRadius: '50%', flexShrink: 0,
                            background: 'linear-gradient(135deg, #1d4ed8, #7c3aed)',
                            display: 'flex', alignItems: 'center', justifyContent: 'center',
                            fontSize: 12, fontWeight: 700, color: '#fff',
                        }}>{userInitial}</div>
                        <div style={{ minWidth: 0, flex: 1, textAlign: 'left' }}>
                            <div style={{ fontSize: 13, color: '#f0f6fc', fontWeight: 500, whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>{userName}</div>
                            <div style={{ fontSize: 10, color: '#484f58', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>{userEmail}</div>
                        </div>
                        <ChevronRight size={13} style={{ color: '#484f58', flexShrink: 0 }} />
                    </button>
                </div>
            </aside>
        </>
    );
}
