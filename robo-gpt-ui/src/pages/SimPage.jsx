import { Cpu } from 'lucide-react';

const cardStyle = {
  maxWidth: 480,
  width: '100%',
  border: '1px solid #21262d',
  borderRadius: 16,
  padding: 48,
  display: 'flex',
  flexDirection: 'column',
  alignItems: 'center',
  textAlign: 'center',
  gap: 16,
};

export default function SimPage() {
  return (
    <div style={{
      flex: 1,
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'center',
      background: '#08090a',
      padding: 24,
    }}>
      <div style={cardStyle}>
        <div style={{
          width: 56, height: 56, borderRadius: 14,
          background: 'rgba(37,99,235,0.12)',
          display: 'flex', alignItems: 'center', justifyContent: 'center',
        }}>
          <Cpu size={28} color="#2563EB" strokeWidth={1.8} />
        </div>

        <h1 style={{
          fontSize: 22, fontWeight: 700, color: '#f0f6fc',
          margin: 0, letterSpacing: '-0.01em',
        }}>
          Physics Simulation
        </h1>

        <p style={{
          fontSize: 14, color: '#8b949e', lineHeight: 1.6,
          margin: 0, maxWidth: 360,
        }}>
          Upload a URDF, STL, or STEP file and run real-time physics simulation directly in your browser.
        </p>

        <button
          disabled
          style={{
            marginTop: 8,
            padding: '10px 28px',
            borderRadius: 10,
            border: '1px solid #21262d',
            background: '#161b22',
            color: '#484f58',
            fontSize: 13,
            fontWeight: 500,
            cursor: 'not-allowed',
          }}
        >
          Coming Soon
        </button>

        <span style={{ fontSize: 11, color: '#484f58' }}>
          Browser-based simulation launching soon
        </span>
      </div>
    </div>
  );
}
