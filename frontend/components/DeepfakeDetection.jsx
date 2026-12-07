'use client'
import { motion } from 'framer-motion'
import styles from './DeepfakeDetection.module.css'
import { VERDICT_LABELS, VERDICT_COLORS, formatTime } from '../lib/verdicts'
import WindowTimeline from './WindowTimeline'

const card = { hidden: { opacity: 0, y: 20 }, show: { opacity: 1, y: 0 } }

export default function DeepfakeDetection({ detectionData }) {
  const hasResult = Boolean(detectionData?.verdict && detectionData?.windows)
  const isFromGenerator = detectionData?.isGenerated

  const header = (
    <div className="section-header">
      {isFromGenerator && <div className="section-badge">GENERATOR OUTPUT</div>}
      <h2 className="section-title">Deepfake Audio Detection</h2>
      <p className="section-desc">
        The clip is checked in overlapping 4-second windows, so you can see which parts look synthetic, not only the clip as a whole.
      </p>
    </div>
  )

  if (!hasResult) {
    return (
      <section id="deepfake" className={styles.section}>
        {header}
        <div className="glass-card" style={{ padding: 24, textAlign: 'center', color: 'var(--text-secondary)' }}>
          {isFromGenerator
            ? 'This audio came from the generator and has not been run through the detector yet.'
            : 'No detection result yet. Upload or record Urdu audio above and run the analysis.'}
        </div>
      </section>
    )
  }

  const { verdict, detectedScore, maxScore, fakeShare, windows, fakeSegments, audioUrl } = detectionData
  const color = VERDICT_COLORS[verdict] || '#ff4d6d'
  const bars = [
    { label: 'Average fake score', pct: detectedScore },
    { label: 'Highest window', pct: maxScore },
    { label: 'Windows flagged', pct: fakeShare },
  ]

  return (
    <section id="deepfake" className={styles.section}>
      {header}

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
              <div className={styles.verdictLabel} style={{ color }}>{VERDICT_LABELS[verdict]}</div>
              <div className={styles.verdictScore}>{detectedScore}%</div>
              <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>average fake score</div>
            </div>
          </div>

          <div className={styles.classBars}>
            {bars.map((b, i) => (
              <div key={i} className={styles.classBar}>
                <span className={styles.className} style={{ color }}>{b.label}</span>
                <div className={styles.barTrack}>
                  <motion.div
                    className={styles.barFill}
                    style={{ background: color }}
                    initial={{ width: 0 }}
                    whileInView={{ width: `${b.pct}%` }}
                    transition={{ delay: i * 0.15, duration: 0.8 }}
                    viewport={{ once: true }}
                  />
                </div>
                <span className={styles.barPct} style={{ color }}>{b.pct}%</span>
              </div>
            ))}
          </div>

          <p style={{ fontSize: 12, color: 'var(--text-secondary)', lineHeight: 1.6, marginTop: 12 }}>
            Confidence: {detectionData.confidenceLevel}. Clip length {formatTime(detectionData.durationSeconds)}
            {detectionData.truncated ? `, only the first ${formatTime(detectionData.analysedSeconds)} analysed` : ''}.
            {' '}{windows.length} window{windows.length === 1 ? '' : 's'} of {detectionData.windowSeconds}s, moving
            every {detectionData.hopSeconds}s. Model: AASIST-L. Rules: {detectionData.configVersion}.
          </p>
        </motion.div>

        <motion.div variants={card} className={`glass-card ${styles.specCard}`}>
          <div className="card-title">Where it happens <span className="card-badge">Windows</span></div>
          <WindowTimeline windows={windows} fakeSegments={fakeSegments} audioUrl={audioUrl} />
        </motion.div>
      </motion.div>
    </section>
  )
}