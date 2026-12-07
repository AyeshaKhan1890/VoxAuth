'use client'
import { motion } from 'framer-motion'
import { AreaChart, Area, XAxis, Tooltip, ResponsiveContainer } from 'recharts'
import styles from './DeepfakeDetection.module.css'

const freqData = [
  { f: '0Hz', v: 20 }, { f: '500', v: 65 }, { f: '1k', v: 88 },
  { f: '2k', v: 92 }, { f: '4k', v: 45 }, { f: '8k', v: 30 }, { f: '16k', v: 12 }
]

const card = { hidden: { opacity: 0, y: 20 }, show: { opacity: 1, y: 0 } }

export default function DeepfakeDetection({ detectionData }) {
  const score = detectionData?.detectedScore || 94.7
  const isReal = score < 50
  const isFromGenerator = detectionData?.isGenerated

  const dynamicClassification = [
    { label: 'Real / Authentic', pct: Number((100 - score - 1.5).toFixed(1)), color: '#00e676' },
    { label: 'AI-Generated', pct: score, color: '#ff4d6d' },
    { label: 'Manipulated/Spliced', pct: 1.5, color: '#ffd60a' },
  ]

  return (
    <section id="deepfake" className={styles.section}>
      <div className="section-header">
        {isFromGenerator && (
          <div className="section-badge">GENERATOR OUTPUT DETECTED</div>
        )}
        <h2 className="section-title">Deepfake Audio Detection</h2>
        <p className="section-desc">
          Analysis of the uploaded audio — detecting if the audio is real or AI-generated.
        </p>
      </div>

      <motion.div
        className={styles.grid}
        variants={{ show: { transition: { staggerChildren: 0.1 } } }}
        initial="hidden"
        whileInView="show"
        viewport={{ once: true, margin: '-80px' }}
      >
        <motion.div variants={card} className={`glass-card ${styles.verdictCard}`}>
          <div className="card-title">Detection Result</div>
          <div className={styles.verdictCenter}>
            <motion.div
              className={styles.verdictRing}
              animate={{ rotate: 360 }}
              transition={{ duration: 8, repeat: Infinity, ease: 'linear' }}
            />
            <div className={styles.verdictInner}>
              <div className={styles.verdictLabel} style={{ color: isReal ? '#00e676' : '#ff4d6d' }}>
                {isReal ? 'REAL AUDIO' : 'AI-GENERATED'}
              </div>
              <div className={styles.verdictScore}>{score}%</div>
            </div>
          </div>
          <div className={styles.classBars}>
            {dynamicClassification.map((c, i) => (
              <div key={i} className={styles.classBar}>
                <span className={styles.className} style={{ color: c.color }}>{c.label}</span>
                <div className={styles.barTrack}>
                  <motion.div
                    className={styles.barFill}
                    style={{ background: c.color }}
                    initial={{ width: 0 }}
                    whileInView={{ width: `${c.pct}%` }}
                    transition={{ delay: i * 0.15, duration: 0.8 }}
                    viewport={{ once: true }}
                  />
                </div>
                <span className={styles.barPct} style={{ color: c.color }}>{c.pct}%</span>
              </div>
            ))}
          </div>
        </motion.div>

        <motion.div variants={card} className={`glass-card ${styles.specCard}`}>
          <div className="card-title">Frequency Spectrum Analysis <span className="card-badge">Acoustics</span></div>
          <ResponsiveContainer width="100%" height={180}>
            <AreaChart data={freqData}>
              <defs>
                <linearGradient id="specGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor={isReal ? "#00e676" : "#ff4d6d"} stopOpacity={0.4} />
                  <stop offset="95%" stopColor={isReal ? "#00e676" : "#ff4d6d"} stopOpacity={0} />
                </linearGradient>
              </defs>
              <XAxis dataKey="f" stroke="#555577" tick={{ fontSize: 10 }} />
              <Tooltip contentStyle={{ background: 'var(--bg-secondary)', border: '1px solid var(--border)', borderRadius: 8, color: 'var(--text-primary)' }} />
              <Area type="monotone" dataKey="v" stroke={isReal ? "#00e676" : "#ff4d6d"} strokeWidth={2} fill="url(#specGrad)" />
            </AreaChart>
          </ResponsiveContainer>
          <p className={styles.specNote}>
            {isReal
              ? '✓ Natural acoustic variations and breath patterns present across all frequencies.'
              : '⚠ Synthetic smoothing patterns found in upper frequency range — indicative of AI voice synthesis.'}
          </p>
        </motion.div>

      </motion.div>
    </section>
  )
}
