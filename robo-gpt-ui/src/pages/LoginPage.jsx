import { useState } from 'react';
import { auth } from '../firebase/config';
import {
    signInWithEmailAndPassword,
    createUserWithEmailAndPassword,
    signInWithPopup,
    GoogleAuthProvider
} from 'firebase/auth';
import { Cpu, Mail, Lock, Loader2 } from 'lucide-react';

export default function LoginPage() {
    const [isLogin, setIsLogin] = useState(true);
    const [email, setEmail] = useState('');
    const [password, setPassword] = useState('');
    const [error, setError] = useState('');
    const [loading, setLoading] = useState(false);

    const handleEmailAuth = async (e) => {
        e.preventDefault();
        setError('');
        setLoading(true);
        try {
            if (isLogin) {
                await signInWithEmailAndPassword(auth, email, password);
            } else {
                await createUserWithEmailAndPassword(auth, email, password);
            }
        } catch (err) {
            setError(err.message);
        } finally {
            setLoading(false);
        }
    };

    const handleGoogleAuth = async () => {
        setError('');
        try {
            const provider = new GoogleAuthProvider();
            await signInWithPopup(auth, provider);
        } catch (err) {
            setError(err.message);
        }
    };

    return (
        <div style={{ display: 'flex', minHeight: '100dvh', background: '#08090a', color: '#f0f6fc', alignItems: 'center', justifyContent: 'center', padding: 20 }}>
            <div style={{ width: '100%', maxWidth: 400 }}>
                {/* Brand */}
                <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', marginBottom: 40 }}>
                    <div style={{
                        width: 48, height: 48, borderRadius: 12,
                        background: 'linear-gradient(135deg, #1d4ed8, #2563EB)',
                        display: 'flex', alignItems: 'center', justifyContent: 'center',
                        boxShadow: '0 0 20px rgba(37,99,235,0.4)', marginBottom: 16
                    }}>
                        <Cpu size={24} color="#fff" strokeWidth={2} />
                    </div>
                    <h1 style={{ fontFamily: 'var(--font-head)', fontSize: 24, fontWeight: 700, margin: 0, letterSpacing: '-0.02em' }}>
                        Welcome to Rovix R1
                    </h1>
                    <p style={{ color: '#8b949e', fontSize: 14, marginTop: 8 }}>
                        {isLogin ? 'Sign in to your account' : 'Create a new account'}
                    </p>
                </div>

                <div style={{ background: 'rgba(13,17,23,0.8)', padding: 32, borderRadius: 16, border: '1px solid #21262d', backdropFilter: 'blur(16px)' }}>
                    {error && (
                        <div style={{ background: 'rgba(239,68,68,0.1)', color: '#ef4444', padding: 12, borderRadius: 8, fontSize: 13, marginBottom: 20, border: '1px solid rgba(239,68,68,0.2)' }}>
                            {error}
                        </div>
                    )}

                    <form onSubmit={handleEmailAuth} style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
                        <div>
                            <label style={{ display: 'block', fontSize: 13, fontWeight: 500, color: '#c9d1d9', marginBottom: 6 }}>Email</label>
                            <div style={{ position: 'relative' }}>
                                <Mail size={16} color="#8b949e" style={{ position: 'absolute', left: 12, top: 12 }} />
                                <input
                                    type="email"
                                    required
                                    value={email}
                                    onChange={e => setEmail(e.target.value)}
                                    placeholder="your@email.com"
                                    style={{
                                        width: '100%', padding: '10px 12px 10px 38px', borderRadius: 8,
                                        background: '#0d1117', border: '1px solid #30363d',
                                        color: '#f0f6fc', fontSize: 14, outline: 'none', transition: 'border-color 200ms'
                                    }}
                                    onFocus={e => e.currentTarget.style.borderColor = '#2563EB'}
                                    onBlur={e => e.currentTarget.style.borderColor = '#30363d'}
                                />
                            </div>
                        </div>
                        <div>
                            <label style={{ display: 'block', fontSize: 13, fontWeight: 500, color: '#c9d1d9', marginBottom: 6 }}>Password</label>
                            <div style={{ position: 'relative' }}>
                                <Lock size={16} color="#8b949e" style={{ position: 'absolute', left: 12, top: 12 }} />
                                <input
                                    type="password"
                                    required
                                    value={password}
                                    onChange={e => setPassword(e.target.value)}
                                    placeholder="••••••••"
                                    style={{
                                        width: '100%', padding: '10px 12px 10px 38px', borderRadius: 8,
                                        background: '#0d1117', border: '1px solid #30363d',
                                        color: '#f0f6fc', fontSize: 14, outline: 'none', transition: 'border-color 200ms'
                                    }}
                                    onFocus={e => e.currentTarget.style.borderColor = '#2563EB'}
                                    onBlur={e => e.currentTarget.style.borderColor = '#30363d'}
                                />
                            </div>
                        </div>

                        <button
                            type="submit"
                            disabled={loading}
                            style={{
                                width: '100%', padding: 12, borderRadius: 8, marginTop: 8,
                                background: '#2563EB', color: '#fff', fontSize: 14, fontWeight: 600,
                                border: 'none', cursor: loading ? 'not-allowed' : 'pointer',
                                display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8,
                                transition: 'background 200ms', opacity: loading ? 0.7 : 1
                            }}
                            onMouseEnter={e => { if (!loading) e.currentTarget.style.background = '#1d4ed8' }}
                            onMouseLeave={e => { if (!loading) e.currentTarget.style.background = '#2563EB' }}
                        >
                            {loading ? <Loader2 size={16} className="animate-spin" /> : (isLogin ? 'Sign In' : 'Create Account')}
                        </button>
                    </form>

                    <div style={{ display: 'flex', alignItems: 'center', margin: '24px 0' }}>
                        <div style={{ flex: 1, height: 1, background: '#21262d' }}></div>
                        <span style={{ padding: '0 12px', fontSize: 12, color: '#8b949e' }}>OR</span>
                        <div style={{ flex: 1, height: 1, background: '#21262d' }}></div>
                    </div>

                    <button
                        onClick={handleGoogleAuth}
                        style={{
                            width: '100%', padding: 12, borderRadius: 8,
                            background: '#161b22', color: '#c9d1d9', fontSize: 14, fontWeight: 500,
                            border: '1px solid #30363d', cursor: 'pointer',
                            display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 10,
                            transition: 'all 200ms'
                        }}
                        onMouseEnter={e => { e.currentTarget.style.background = '#21262d' }}
                        onMouseLeave={e => { e.currentTarget.style.background = '#161b22' }}
                    >
                        <svg width="18" height="18" viewBox="0 0 24 24">
                        <path fill="#4285F4" d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"/>
                        <path fill="#34A853" d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"/>
                        <path fill="#FBBC05" d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l3.66-2.84z"/>
                        <path fill="#EA4335" d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z"/>
                    </svg>
                        Continue with Google
                    </button>
                </div>

                <div style={{ marginTop: 24, textAlign: 'center' }}>
                    <button
                        onClick={() => { setIsLogin(!isLogin); setError(''); }}
                        style={{ background: 'transparent', border: 'none', color: '#8b949e', fontSize: 14, cursor: 'pointer' }}
                        onMouseEnter={e => e.currentTarget.style.color = '#c9d1d9'}
                        onMouseLeave={e => e.currentTarget.style.color = '#8b949e'}
                    >
                        {isLogin ? "Don't have an account? Sign up" : 'Already have an account? Sign in'}
                    </button>
                </div>
            </div>
        </div>
    );
}
