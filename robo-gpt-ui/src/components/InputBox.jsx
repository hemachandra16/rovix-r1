import { useState, useRef, useEffect } from 'react';
import { ArrowUp } from 'lucide-react';

export default function InputBox({ onSend, disabled }) {
    const [input, setInput] = useState('');
    const ref = useRef(null);

    useEffect(() => {
        if (!ref.current) return;
        ref.current.style.height = '24px';
        ref.current.style.height = Math.min(ref.current.scrollHeight, 180) + 'px';
    }, [input]);

    const handleSend = () => {
        if (!input.trim() || disabled) return;
        onSend(input.trim());
        setInput('');
    };

    const handleKey = (e) => {
        if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleSend(); }
    };

    return (
        <div
            className="input-wrap"
            style={{
                display: 'flex', alignItems: 'flex-end', gap: 8,
                background: '#0d1117', border: '1px solid #21262d',
                borderRadius: 14, padding: '10px 12px',
                transition: 'all 200ms',
            }}
        >
            <textarea
                ref={ref}
                value={input}
                onChange={e => setInput(e.target.value)}
                onKeyDown={handleKey}
                rows={1}
                placeholder="Message Rovix..."
                style={{
                    flex: 1, background: 'transparent', border: 'none', outline: 'none', resize: 'none',
                    color: '#f0f6fc', fontSize: 14, lineHeight: '24px',
                    fontFamily: 'var(--font-body)', minHeight: 24, maxHeight: 180,
                }}
            />

            <button
                onClick={handleSend}
                disabled={!input.trim() || disabled}
                style={{
                    width: 32, height: 32, display: 'flex', alignItems: 'center', justifyContent: 'center',
                    borderRadius: 9, border: 'none', cursor: input.trim() && !disabled ? 'pointer' : 'default',
                    flexShrink: 0, marginBottom: 2, transition: 'all 150ms',
                    background: input.trim() && !disabled ? '#2563EB' : '#161b22',
                    color: input.trim() && !disabled ? '#fff' : '#484f58',
                    boxShadow: input.trim() && !disabled ? '0 0 12px rgba(37,99,235,0.4)' : 'none',
                }}
            >
                <ArrowUp size={16} strokeWidth={2.5} />
            </button>
        </div>
    );
}
