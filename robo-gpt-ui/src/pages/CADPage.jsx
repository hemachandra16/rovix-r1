import { useState, useRef, useEffect, useCallback } from 'react';
import { Box, Download, Loader2 } from 'lucide-react';
import * as THREE from 'three';
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000';

/* ── Shared Styles ── */
const pageStyle = {
  flex: 1, display: 'flex', flexDirection: 'column',
  background: '#08090a', padding: '24px 24px 32px',
  overflowY: 'auto',
};

const containerStyle = {
  maxWidth: 720, width: '100%', margin: '0 auto',
  display: 'flex', flexDirection: 'column', gap: 20,
};

const headerStyle = {
  display: 'flex', alignItems: 'center', gap: 12, marginBottom: 4,
};

const textareaStyle = {
  width: '100%', minHeight: 96, padding: '12px 14px',
  borderRadius: 12, border: '1px solid #21262d',
  background: '#0d1117', color: '#f0f6fc',
  fontSize: 14, fontFamily: 'inherit', resize: 'vertical',
  outline: 'none', lineHeight: 1.5,
};

const btnPrimary = {
  display: 'flex', alignItems: 'center', justifyContent: 'center',
  gap: 8, padding: '11px 24px', borderRadius: 10,
  border: 'none', fontWeight: 600, fontSize: 14,
  cursor: 'pointer', transition: 'all 200ms',
};

const codeBlockStyle = {
  background: '#161b22', border: '1px solid #21262d',
  borderRadius: 10, padding: '14px 16px',
  fontFamily: '"Fira Code", "Cascadia Code", "Consolas", monospace',
  fontSize: 12.5, color: '#c9d1d9', lineHeight: 1.6,
  maxHeight: 300, overflowY: 'auto', whiteSpace: 'pre-wrap',
  wordBreak: 'break-word',
};

const downloadBtnStyle = {
  flex: 1, display: 'flex', alignItems: 'center', justifyContent: 'center',
  gap: 6, padding: '10px 16px', borderRadius: 10,
  border: '1px solid #21262d', background: '#161b22',
  color: '#f0f6fc', fontSize: 13, fontWeight: 500,
  cursor: 'pointer', textDecoration: 'none', transition: 'all 150ms',
};

export default function CADPage() {
  const [description, setDescription] = useState('');
  const [generating, setGenerating] = useState(false);
  const [code, setCode] = useState('');
  const [status, setStatus] = useState('');
  const [downloads, setDownloads] = useState(null);
  const [error, setError] = useState('');

  const codeRef = useRef(null);
  const viewerRef = useRef(null);
  const rendererRef = useRef(null);
  const animFrameRef = useRef(null);

  /* ── Auto-scroll code block ── */
  useEffect(() => {
    if (codeRef.current) {
      codeRef.current.scrollTop = codeRef.current.scrollHeight;
    }
  }, [code]);

  /* ── Cleanup Three.js on unmount ── */
  useEffect(() => {
    return () => {
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
      if (rendererRef.current) {
        rendererRef.current.dispose();
        rendererRef.current = null;
      }
    };
  }, []);

  /* ── Three.js STL Viewer ── */
  const viewerCleanupRef = useRef(null);

  const initViewer = useCallback((stlUrl) => {
    const container = viewerRef.current;
    if (!container) return;

    // Clean previous viewer (including resize listener)
    if (viewerCleanupRef.current) {
      viewerCleanupRef.current();
      viewerCleanupRef.current = null;
    }
    if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
    if (rendererRef.current) {
      rendererRef.current.dispose();
      rendererRef.current = null;
    }
    container.innerHTML = '';

    const width = container.clientWidth;
    const height = 360;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#08090a');

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 2000);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(window.devicePixelRatio);
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.autoRotate = true;
    controls.autoRotateSpeed = 1.5;

    // Lighting
    scene.add(new THREE.AmbientLight(0xffffff, 0.6));
    const dirLight = new THREE.DirectionalLight(0xffffff, 0.8);
    dirLight.position.set(5, 10, 7);
    scene.add(dirLight);

    // Grid
    const grid = new THREE.GridHelper(200, 40, 0x21262d, 0x161b22);
    scene.add(grid);

    // Load STL
    const loader = new STLLoader();
    loader.load(stlUrl, (geometry) => {
      geometry.computeVertexNormals();
      geometry.center();

      const material = new THREE.MeshPhongMaterial({
        color: 0x8b949e,
        specular: 0x2563EB,
        shininess: 60,
      });
      const mesh = new THREE.Mesh(geometry, material);
      scene.add(mesh);

      // Fit camera
      const box = new THREE.Box3().setFromObject(mesh);
      const size = box.getSize(new THREE.Vector3()).length();
      camera.position.set(size, size * 0.8, size);
      controls.target.set(0, 0, 0);
      controls.update();
    });

    // Animate
    const animate = () => {
      animFrameRef.current = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    // Handle resize
    const onResize = () => {
      const w = container.clientWidth;
      camera.aspect = w / height;
      camera.updateProjectionMatrix();
      renderer.setSize(w, height);
    };
    window.addEventListener('resize', onResize);

    // Store cleanup so it can be called on unmount or re-init
    viewerCleanupRef.current = () => window.removeEventListener('resize', onResize);
  }, []);

  /* ── Handle Generate ── */
  const handleGenerate = useCallback(async () => {
    if (!description.trim() || generating) return;

    setGenerating(true);
    setCode('');
    setStatus('');
    setDownloads(null);
    setError('');

    try {
      const res = await fetch(`${API_BASE}/api/cad/generate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ description }),
      });

      if (!res.ok) throw new Error(`Server error: ${res.status}`);

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';

        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          const jsonStr = line.slice(6).trim();
          if (!jsonStr) continue;

          try {
            const evt = JSON.parse(jsonStr);

            switch (evt.type) {
              case 'token':
                setCode(prev => prev + evt.content);
                break;
              case 'code_complete':
                setStatus('Code generation complete');
                break;
              case 'status':
                setStatus(evt.message);
                break;
              case 'complete':
                setStatus('Done!');
                setDownloads(evt.downloads);
                // Init 3D viewer with STL
                if (evt.downloads?.stl) {
                  setTimeout(() => initViewer(`${API_BASE}${evt.downloads.stl}`), 100);
                }
                break;
              case 'error':
                setError(evt.message);
                break;
            }
          } catch {
            // skip malformed JSON
          }
        }
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setGenerating(false);
    }
  }, [description, generating, initViewer]);

  return (
    <div style={pageStyle}>
      <div style={containerStyle}>
        {/* Header */}
        <div style={headerStyle}>
          <div style={{
            width: 40, height: 40, borderRadius: 12,
            background: 'rgba(37,99,235,0.12)',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
          }}>
            <Box size={22} color="#2563EB" strokeWidth={1.8} />
          </div>
          <div>
            <h1 style={{ fontSize: 20, fontWeight: 700, color: '#f0f6fc', margin: 0 }}>
              CAD Generator
            </h1>
            <p style={{ fontSize: 13, color: '#8b949e', margin: 0, marginTop: 2 }}>
              Describe any robot part in plain text and get a downloadable STEP, STL and URDF file
            </p>
          </div>
        </div>

        {/* Textarea */}
        <textarea
          style={textareaStyle}
          rows={4}
          placeholder="e.g. A 6-hole circular mounting bracket, 40mm diameter, 3mm thickness, M3 bolt holes"
          value={description}
          onChange={e => setDescription(e.target.value)}
          disabled={generating}
          onFocus={e => e.target.style.borderColor = '#2563EB'}
          onBlur={e => e.target.style.borderColor = '#21262d'}
        />

        {/* Generate Button */}
        <button
          onClick={handleGenerate}
          disabled={generating || !description.trim()}
          style={{
            ...btnPrimary,
            background: generating || !description.trim() ? '#161b22' : '#2563EB',
            color: generating || !description.trim() ? '#484f58' : '#fff',
            cursor: generating || !description.trim() ? 'not-allowed' : 'pointer',
          }}
        >
          {generating && <Loader2 size={16} style={{ animation: 'spin 1s linear infinite' }} />}
          {generating ? 'Generating...' : 'Generate CAD'}
        </button>

        {/* Error */}
        {error && (
          <div style={{
            padding: '12px 16px', borderRadius: 10,
            background: 'rgba(248,81,73,0.08)', border: '1px solid rgba(248,81,73,0.3)',
            color: '#f85149', fontSize: 13,
          }}>
            ⚠️ {error}
          </div>
        )}

        {/* Streaming Code Block */}
        {code && (
          <div>
            <p style={{ fontSize: 11, color: '#484f58', marginBottom: 6, fontWeight: 600, letterSpacing: '0.05em', textTransform: 'uppercase' }}>
              Generated CadQuery Code
            </p>
            <div ref={codeRef} style={codeBlockStyle}>
              {code}
            </div>
          </div>
        )}

        {/* Status */}
        {status && !error && (
          <div style={{
            display: 'flex', alignItems: 'center', gap: 8,
            padding: '10px 14px', borderRadius: 10,
            background: 'rgba(37,99,235,0.06)', border: '1px solid rgba(37,99,235,0.2)',
            color: '#8b949e', fontSize: 13,
          }}>
            {generating && <Loader2 size={14} color="#2563EB" style={{ animation: 'spin 1s linear infinite' }} />}
            {status}
          </div>
        )}

        {/* 3D Viewer */}
        {downloads?.stl && (
          <div>
            <p style={{ fontSize: 11, color: '#484f58', marginBottom: 6, fontWeight: 600, letterSpacing: '0.05em', textTransform: 'uppercase' }}>
              3D Preview
            </p>
            <div
              ref={viewerRef}
              style={{
                width: '100%', height: 360, borderRadius: 12,
                border: '1px solid #21262d', overflow: 'hidden',
                background: '#08090a',
              }}
            />
          </div>
        )}

        {/* Download Buttons */}
        {downloads && (
          <div style={{ display: 'flex', gap: 10 }}>
            {downloads.step && (
              <a href={`${API_BASE}${downloads.step}`} download style={downloadBtnStyle}
                onMouseEnter={e => { e.currentTarget.style.background = 'rgba(37,99,235,0.1)'; e.currentTarget.style.borderColor = '#2563EB'; }}
                onMouseLeave={e => { e.currentTarget.style.background = '#161b22'; e.currentTarget.style.borderColor = '#21262d'; }}
              >
                <Download size={14} /> Download STEP
              </a>
            )}
            {downloads.stl && (
              <a href={`${API_BASE}${downloads.stl}`} download style={downloadBtnStyle}
                onMouseEnter={e => { e.currentTarget.style.background = 'rgba(37,99,235,0.1)'; e.currentTarget.style.borderColor = '#2563EB'; }}
                onMouseLeave={e => { e.currentTarget.style.background = '#161b22'; e.currentTarget.style.borderColor = '#21262d'; }}
              >
                <Download size={14} /> Download STL
              </a>
            )}
            {downloads.urdf && (
              <a href={`${API_BASE}${downloads.urdf}`} download style={downloadBtnStyle}
                onMouseEnter={e => { e.currentTarget.style.background = 'rgba(37,99,235,0.1)'; e.currentTarget.style.borderColor = '#2563EB'; }}
                onMouseLeave={e => { e.currentTarget.style.background = '#161b22'; e.currentTarget.style.borderColor = '#21262d'; }}
              >
                <Download size={14} /> Download URDF
              </a>
            )}
          </div>
        )}
      </div>

      {/* Spinner animation */}
      <style>{`
        @keyframes spin {
          from { transform: rotate(0deg); }
          to { transform: rotate(360deg); }
        }
      `}</style>
    </div>
  );
}
