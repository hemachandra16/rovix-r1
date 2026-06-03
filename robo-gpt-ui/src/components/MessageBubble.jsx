import { useState } from 'react';
import { Copy, Check, User } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import 'katex/dist/katex.min.css';
import { Prism as SyntaxHighlighter } from 'react-syntax-highlighter';

// Custom dark theme matching the HMI palette
const hmDark = {
    'pre[class*="language-"]': { background: '#08090a', margin: 0, padding: 0 },
    'code[class*="language-"]': { background: '#08090a', color: '#e6edf3', fontSize: 13, fontFamily: 'var(--font-code)' },
    'token.comment': { color: '#484f58' },
    'token.keyword': { color: '#ff7b72' },
    'token.string': { color: '#a5d6ff' },
    'token.function': { color: '#d2a8ff' },
    'token.number': { color: '#79c0ff' },
    'token.operator': { color: '#79c0ff' },
    'token.class-name': { color: '#ffa657' },
    'token.punctuation': { color: '#8b949e' },
};

function CodeBlock({ inline, className, children, ...props }) {
    const match = /language-(\w+)/.exec(className || '');
    const [copied, setCopied] = useState(false);

    const handleCopy = () => {
        navigator.clipboard.writeText(String(children).replace(/\n$/, ''));
        setCopied(true);
        setTimeout(() => setCopied(false), 2000);
    };

    if (!inline && match) {
        return (
            <div style={{ margin: '12px 0', borderRadius: 12, overflow: 'hidden', border: '1px solid #21262d', background: '#08090a' }}>
                <div style={{
                    display: 'flex', alignItems: 'center', justifyContent: 'space-between',
                    padding: '8px 16px', background: '#0d1117', borderBottom: '1px solid #21262d',
                }}>
                    <span style={{ fontSize: 11, color: '#484f58', fontFamily: 'var(--font-code)', letterSpacing: '0.05em' }}>{match[1]}</span>
                    <button
                        onClick={handleCopy}
                        style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 11, color: copied ? '#2563EB' : '#484f58', background: 'transparent', border: 'none', cursor: 'pointer', transition: 'color 150ms', fontFamily: 'var(--font-body)' }}
                    >
                        {copied ? <Check size={11} /> : <Copy size={11} />}
                        {copied ? 'Copied!' : 'Copy'}
                    </button>
                </div>
                <div style={{ overflowX: 'auto', padding: '14px 16px' }}>
                    <SyntaxHighlighter
                        {...props}
                        style={hmDark}
                        language={match[1]}
                        PreTag="div"
                        customStyle={{ margin: 0, padding: 0, background: 'transparent', fontSize: 13, lineHeight: 1.7 }}
                        codeTagProps={{ style: { fontFamily: 'var(--font-code)' } }}
                    >
                        {String(children).replace(/\n$/, '')}
                    </SyntaxHighlighter>
                </div>
            </div>
        );
    }

    return (
        <code style={{
            background: 'rgba(37,99,235,0.1)', border: '1px solid rgba(37,99,235,0.2)',
            color: '#79c0ff', padding: '1px 6px', borderRadius: 5, fontSize: 13,
            fontFamily: 'var(--font-code)',
        }}>
            {children}
        </code>
    );
}

const mdComponents = {
    code: CodeBlock,
    p: ({ children }) => <p style={{ marginBottom: 12, lineHeight: 1.7 }}>{children}</p>,
    ul: ({ children }) => <ul style={{ paddingLeft: 20, marginBottom: 12, lineHeight: 1.7 }}>{children}</ul>,
    ol: ({ children }) => <ol style={{ paddingLeft: 20, marginBottom: 12, lineHeight: 1.7 }}>{children}</ol>,
    li: ({ children }) => <li style={{ marginBottom: 4 }}>{children}</li>,
    h1: ({ children }) => <h1 style={{ fontFamily: 'var(--font-head)', fontSize: 20, fontWeight: 700, margin: '18px 0 10px', color: '#f0f6fc' }}>{children}</h1>,
    h2: ({ children }) => <h2 style={{ fontFamily: 'var(--font-head)', fontSize: 17, fontWeight: 600, margin: '16px 0 8px', color: '#f0f6fc' }}>{children}</h2>,
    h3: ({ children }) => <h3 style={{ fontFamily: 'var(--font-head)', fontSize: 15, fontWeight: 600, margin: '12px 0 6px', color: '#e6edf3' }}>{children}</h3>,
    strong: ({ children }) => <strong style={{ fontWeight: 600, color: '#f0f6fc' }}>{children}</strong>,
    em: ({ children }) => <em style={{ color: '#8b949e', fontStyle: 'italic' }}>{children}</em>,
    a: ({ children, href }) => <a href={href} style={{ color: '#2563EB', textDecoration: 'underline', textDecorationColor: 'rgba(37,99,235,0.4)' }} target="_blank" rel="noopener noreferrer">{children}</a>,
    blockquote: ({ children }) => (
        <blockquote style={{ borderLeft: '3px solid #2563EB', paddingLeft: 14, margin: '12px 0', color: '#8b949e', fontStyle: 'italic' }}>
            {children}
        </blockquote>
    ),
    hr: () => <hr style={{ border: 'none', borderTop: '1px solid #21262d', margin: '16px 0' }} />,
};

export default function MessageBubble({ message }) {
    // Defensive guard — never crash on null/undefined messages
    if (!message) return null;

    const role = message.role ?? 'assistant';
    const content = message.content ?? '';
    const isUser = role === 'user';

    if (isUser) {
        return (
            <div style={{ display: 'flex', justifyContent: 'flex-end', width: '100%' }}>
                <div style={{
                    maxWidth: '72%', padding: '10px 16px',
                    background: 'linear-gradient(135deg, #1d3461, #1e40af)',
                    border: '1px solid rgba(37,99,235,0.3)',
                    borderRadius: '16px 16px 4px 16px',
                    color: '#e6edf3', fontSize: 14, lineHeight: 1.65,
                    boxShadow: '0 2px 12px rgba(37,99,235,0.15)',
                }}>
                    <p style={{ margin: 0, whiteSpace: 'pre-wrap', wordBreak: 'break-word' }}>{content}</p>
                </div>
            </div>
        );
    }

    return (
        <div style={{ display: 'flex', gap: 12, width: '100%' }}>
            {/* Avatar */}
            <div style={{
                width: 28, height: 28, borderRadius: 8, flexShrink: 0, marginTop: 2,
                background: 'linear-gradient(135deg, #1d4ed8, #2563EB)',
                display: 'flex', alignItems: 'center', justifyContent: 'center',
                boxShadow: '0 0 8px rgba(37,99,235,0.3)',
            }}>
                <span style={{ fontSize: 10, fontWeight: 700, color: '#fff', fontFamily: 'var(--font-head)' }}>R</span>
            </div>

            {/* Content */}
            <div style={{ flex: 1, minWidth: 0, fontSize: 14, color: '#e6edf3', lineHeight: 1.7 }}>
                <ReactMarkdown
                    remarkPlugins={[remarkGfm, remarkMath]}
                    rehypePlugins={[rehypeKatex]}
                    components={mdComponents}
                >
                    {content}
                </ReactMarkdown>
            </div>
        </div>
    );
}
