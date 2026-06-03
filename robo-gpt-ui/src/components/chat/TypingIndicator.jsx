import { motion, AnimatePresence } from 'framer-motion';
import { useState, useEffect } from 'react';

const PHASES = [
    'Rovix is thinking...',
    'Searching sources...',
    'Analyzing context...',
    'Computing result...',
    'Generating answer...',
];

export default function TypingIndicator({ status }) {
    const [phaseIndex, setPhaseIndex] = useState(0);

    // Cycle through phases every 2.2s unless a specific string status is provided
    useEffect(() => {
        if (typeof status === 'string') return;
        const id = setInterval(() => {
            setPhaseIndex((i) => (i + 1) % PHASES.length);
        }, 2200);
        return () => clearInterval(id);
    }, [status]);

    const label = typeof status === 'string' ? status : PHASES[phaseIndex];

    return (
        <motion.div
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            transition={{ duration: 0.22 }}
            className="flex justify-start mb-4 px-1"
        >
            <div className="flex items-center gap-2.5 py-2 px-3 rounded-2xl bg-[#1f2937]/40 border border-[#374151]/60">
                {/* Pulsing dot */}
                <span className="relative flex h-2 w-2 shrink-0">
                    <span className="animate-ping absolute inline-flex h-full w-full rounded-full opacity-60" style={{ background: '#2563EB' }} />
                    <span className="relative inline-flex rounded-full h-2 w-2" style={{ background: '#2563EB' }} />
                </span>

                {/* Animated text */}
                <AnimatePresence mode="wait">
                    <motion.span
                        key={label}
                        initial={{ opacity: 0, x: -4 }}
                        animate={{ opacity: 1, x: 0 }}
                        exit={{ opacity: 0, x: 4 }}
                        transition={{ duration: 0.18 }}
                        className="text-[13px] text-[#9ca3af] font-medium tracking-wide"
                    >
                        {label}
                    </motion.span>
                </AnimatePresence>
            </div>
        </motion.div>
    );
}
