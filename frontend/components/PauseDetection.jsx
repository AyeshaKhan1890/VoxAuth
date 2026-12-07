'use client'
import { motion } from 'framer-motion'
import styles from './PauseDetection.module.css'

const pauses = [
  { time: '0:42', type: 'Natural pause', dur: '1.1s', sev: 'normal' },
  { time: '0:58', type: 'Hesitation cluster', dur: '3.4s', sev: 'warning' },
  { time: '1:22', type: 'Deliberate pause (peak)', dur: '6.8s', sev: 'danger' },
  { time: '1:45', type: 'Natural pause', dur: '0.9s', sev: 'normal' },
  { time: '2:01', type: 'Filler + hesitation', dur: '2.7s', sev: 'warning' },
]

const sevConfig = {
  normal: { color: '#00e676', label: 'Normal', bg: 'rgba(0,230,118,0.08)', border: 'rgba(0,230,118,0.2)' },
  warning: { color: '#ffd60a', label: 'Suspicious', bg: 'rgba(255,214,10,0.08)', border: 'rgba(255,214,10,0.25)' },
  danger: { color: '#ff4d6d', label: 'Abnormal', bg: 'rgba(255,77,109,0.08)', border: 'rgba(255,77,109,0.3)' },
}

// Pause positions as % of total duration
const pauseMarkers = [
  { left: 27.5, width: 0.7, sev: 'normal' },
  { left: 38.1, width: 2.2, sev: 'warning' },
  { left: 53.2, width: 4.4, sev: 'danger' },
  { left: 70.1, width: 0.6, sev: 'normal' },
  { left: 78.3, width: 1.7, sev: 'warning' },
]

const stats = [
  { val: '7', label: 'Total Pauses', color: 'var(--text-primary)' },
  { val: '3', label: 'Abnormal Pauses', color: '#ff4d6d' },
  { val: '2.3s', label: 'Avg Duration', color: 'var(--text-primary)' },
  { val: '6.8s', label: 'Longest Pause', color: '#ff4d6d' },
]

const card = { hidden: { opacity: 0, y: 20 }, show: { opacity: 1, y: 0 } }

export default function PauseDetection() {
  return (
    <section id="pauses" className={styles.section}>
      <div className="section-header">
        <h2 className="section-title">Intentional Pause Detection</h2>
        <p className="section-desc">Detects unusual pauses, hesitation patterns, and deliberate silences — key behavioral indicators of stress or deception.</p>
      </div>

      <motion.div
        className={styles.grid}
        variants={{ show: { transition: { staggerChildren: 0.1 } } }}
        initial="hidden"
        whileInView="show"
        viewport={{ once: true, margin: '-80px' }}
      >
        {/* Timeline */}
        <motion.div variants={card} className={`glass-card full-width ${styles.timelineCard}`}>
          <div className="card-title">Pause Detection Timeline</div>
          <div className={styles.waveRow}>
            {Array.from({ length: 120 }).map((_, i) => {
              const isPaused = pauseMarkers.some(m => i / 120 * 100 >= m.left && i / 120 * 100 <= m.left + m.width * 5)
              const sev = isPaused ? (pauseMarkers.find(m => i / 120 * 100 >= m.left && i / 120 * 100 <= m.left + m.width * 5)?.sev) : null
              return (
                <motion.div
                  key={i}
                  className={styles.waveTick}
                  style={{
                    background: sev ? sevConfig[sev].color : 'rgba(108,99,255,0.4)',
                    boxShadow: sev ? `0 0 6px ${sevConfig[sev].color}` : 'none',
                  }}
                  animate={{ height: isPaused ? [4, 4] : [4, Math.random() * 40 + 8, 4] }}
                  transition={{ duration: 1 + Math.random(), repeat: Infinity, delay: i * 0.01 }}
                />
              )
            })}
          </div>
          <div className={styles.ruler}>
            {['0:00', '0:30', '1:00', '1:30', '2:00', '2:34'].map(t => <span key={t}>{t}</span>)}
          </div>
          <div className={styles.tlLegend}>
            <span style={{ color: '#6c63ff' }}>■ Speech</span>
            <span style={{ color: '#00e676' }}>■ Normal Pause</span>
            <span style={{ color: '#ffd60a' }}>■ Suspicious</span>
            <span style={{ color: '#ff4d6d' }}>■ Abnormal</span>
          </div>
        </motion.div>

        {/* Stats */}
        <motion.div variants={card} className={`glass-card ${styles.statsCard}`}>
          <div className="card-title">Pause Statistics</div>
          <div className={styles.statsGrid}>
            {stats.map((s, i) => (
              <div key={i} className={styles.statBox}>
                <div className={styles.statVal} style={{ color: s.color }}>{s.val}</div>
                <div className={styles.statLabel}>{s.label}</div>
              </div>
            ))}
          </div>
        </motion.div>

        {/* Events */}
        <motion.div variants={card} className={`glass-card ${styles.eventsCard}`}>
          <div className="card-title">Detected Pause Events</div>
          <div className={styles.eventList}>
            {pauses.map((p, i) => (
              <motion.div
                key={i}
                className={styles.event}
                style={{ background: sevConfig[p.sev].bg, border: `1px solid ${sevConfig[p.sev].border}` }}
                initial={{ opacity: 0, x: -15 }}
                whileInView={{ opacity: 1, x: 0 }}
                transition={{ delay: i * 0.08 }}
                viewport={{ once: true }}
              >
                <span className={styles.evTime}>{p.time}</span>
                <span className={styles.evType}>{p.type}</span>
                <span className={styles.evDur} style={{ color: sevConfig[p.sev].color }}>{p.dur}</span>
                <span className={styles.evSev} style={{ color: sevConfig[p.sev].color, borderColor: sevConfig[p.sev].border }}>
                  {sevConfig[p.sev].label}
                </span>
              </motion.div>
            ))}
          </div>
        </motion.div>
      </motion.div>
    </section>
  )
}
