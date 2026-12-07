'use client'
import { useEffect, useRef } from 'react'
import { motion } from 'framer-motion'
import styles from './ConfidenceReport.module.css'

const modules = [
  { icon: '🛡️', name: 'Deepfake Detection', conf: 94.7 },
  { icon: '📝', name: 'Audio Summarization', conf: 91.2 },
  { icon: '🌐', name: 'Translation', conf: 94.1 },
  { icon: '🔊', name: 'Noise Detection', conf: 97.3 },
  { icon: '🗣️', name: 'Speaker Recognition', conf: 85.6 },
  { icon: '👤', name: 'Speaker Biography', conf: 82.1 },
  { icon: '🔍', name: 'Info Extraction', conf: 93.8 },
  { icon: '⏸️', name: 'Pause Detection', conf: 88.4 },
  { icon: '😊', name: 'Emotion Analysis', conf: 86.9 },
]

const reports = [
  { icon: '🚨', title: 'DEEPFAKE DETECTED', text: 'Audio is classified as AI-Generated with 94.7% confidence. Multiple GAN artifacts detected in spectral analysis.', sev: 'danger' },
  { icon: '⚠️', title: 'SUSPICIOUS BEHAVIOR', text: 'Speaker 2 shows elevated stress (fear/anxiety 28%) and 3 abnormal pauses including a 6.8-second deliberate silence.', sev: 'warning' },
  { icon: '💡', title: 'KEY INTELLIGENCE', text: 'Discussion involves PKR 2,50,000 transfer, meeting at Karachi office tomorrow at 5 PM. 2 individuals identified.', sev: 'info' },
  { icon: '✅', title: 'AUDIO QUALITY', text: 'SNR 18.4 dB — adequate for analysis. Translation accuracy 94.1%. All 10 modules completed successfully.', sev: 'safe' },
]

const sevStyle = {
  danger: { border: 'rgba(255,77,109,0.3)', bg: 'rgba(255,77,109,0.06)', iconColor: '#ff4d6d' },
  warning: { border: 'rgba(255,214,10,0.3)', bg: 'rgba(255,214,10,0.06)', iconColor: '#ffd60a' },
  info: { border: 'rgba(108,99,255,0.3)', bg: 'rgba(108,99,255,0.06)', iconColor: '#6c63ff' },
  safe: { border: 'rgba(0,230,118,0.3)', bg: 'rgba(0,230,118,0.06)', iconColor: '#00e676' },
}

const card = { hidden: { opacity: 0, y: 20 }, show: { opacity: 1, y: 0 } }

export default function ConfidenceReport() {
  const gaugeRef = useRef(null)

  useEffect(() => {
    const canvas = gaugeRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    const w = canvas.width, h = canvas.height
    const cx = w / 2, cy = h - 20
    const r = Math.min(w, h) * 0.72

    let angle = 0
    const target = (94.7 / 100) * Math.PI

    const draw = () => {
      ctx.clearRect(0, 0, w, h)

      // Background arc
      ctx.beginPath()
      ctx.arc(cx, cy, r, Math.PI, 0)
      ctx.lineWidth = 16
      ctx.strokeStyle = 'rgba(255,255,255,0.06)'
      ctx.stroke()

      // Gradient fill
      const grad = ctx.createLinearGradient(cx - r, 0, cx + r, 0)
      grad.addColorStop(0, '#6c63ff')
      grad.addColorStop(0.5, '#00f5ff')
      grad.addColorStop(1, '#00e676')

      ctx.beginPath()
      ctx.arc(cx, cy, r, Math.PI, Math.PI + angle)
      ctx.lineWidth = 16
      ctx.strokeStyle = grad
      ctx.lineCap = 'round'
      ctx.shadowBlur = 20
      ctx.shadowColor = '#00f5ff'
      ctx.stroke()
      ctx.shadowBlur = 0

      // Tick marks
      for (let i = 0; i <= 10; i++) {
        const a = Math.PI + (i / 10) * Math.PI
        const x1 = cx + (r - 20) * Math.cos(a)
        const y1 = cy + (r - 20) * Math.sin(a)
        const x2 = cx + (r + 4) * Math.cos(a)
        const y2 = cy + (r + 4) * Math.sin(a)
        ctx.beginPath()
        ctx.moveTo(x1, y1); ctx.lineTo(x2, y2)
        ctx.strokeStyle = 'rgba(255,255,255,0.15)'
        ctx.lineWidth = 1; ctx.stroke()
      }

      if (angle < target) {
        angle += 0.02
        requestAnimationFrame(draw)
      }
    }
    draw()
  }, [])

  return (
    <section id="confidence" className={styles.section}>
      <div className="section-header">
        <div className="section-badge">MODULE 10</div>
        <h2 className="section-title">📊 Confidence & Analysis Report</h2>
        <p className="section-desc">System confidence scores and forensic summary for the complete 10-module audio analysis pipeline.</p>
      </div>

      <motion.div
        className={styles.grid}
        variants={{ show: { transition: { staggerChildren: 0.1 } } }}
        initial="hidden"
        whileInView="show"
        viewport={{ once: true, margin: '-80px' }}
      >
        {/* Gauge */}
        <motion.div variants={card} className={`glass-card ${styles.gaugeCard}`}>
          <div className="card-title">Overall System Confidence</div>
          <div className={styles.gaugeWrap}>
            <canvas ref={gaugeRef} width={260} height={150} />
            <div className={styles.gaugeVal}>94.7%</div>
            <div className={styles.gaugeLabel}>HIGH CONFIDENCE</div>
          </div>
        </motion.div>

        {/* Per module */}
        <motion.div variants={card} className={`glass-card ${styles.modulesCard}`}>
          <div className="card-title">Per-Module Confidence</div>
          <div className={styles.moduleList}>
            {modules.map((m, i) => (
              <div key={i} className={styles.modItem}>
                <span className={styles.modIcon}>{m.icon}</span>
                <span className={styles.modName}>{m.name}</span>
                <div className={styles.modBarWrap}>
                  <motion.div
                    className={styles.modBar}
                    initial={{ width: 0 }}
                    whileInView={{ width: `${m.conf}%` }}
                    transition={{ delay: i * 0.06, duration: 0.6 }}
                    viewport={{ once: true }}
                  />
                </div>
                <span className={styles.modPct}>{m.conf}%</span>
              </div>
            ))}
          </div>
        </motion.div>

        {/* Forensic report */}
        <motion.div variants={card} className={`glass-card full-width ${styles.reportCard}`}>
          <div className="card-title">🔎 Forensic Summary Report</div>
          <div className={styles.reports}>
            {reports.map((r, i) => (
              <motion.div
                key={i}
                className={styles.reportItem}
                style={{ background: sevStyle[r.sev].bg, borderColor: sevStyle[r.sev].border }}
                initial={{ opacity: 0, x: -20 }}
                whileInView={{ opacity: 1, x: 0 }}
                transition={{ delay: i * 0.1 }}
                viewport={{ once: true }}
              >
                <span className={styles.repIcon} style={{ color: sevStyle[r.sev].iconColor }}>{r.icon}</span>
                <div className={styles.repText}>
                  <strong style={{ color: sevStyle[r.sev].iconColor }}>{r.title}:</strong>{' '}{r.text}
                </div>
              </motion.div>
            ))}
          </div>
          <div className={styles.actions}>
            <motion.button className={styles.actionBtn} whileHover={{ scale: 1.03 }}>📄 Export PDF Report</motion.button>
            <motion.button className={`${styles.actionBtn} ${styles.flagBtn}`} whileHover={{ scale: 1.03 }}>🚩 Flag for Review</motion.button>
            <motion.button className={`${styles.actionBtn} ${styles.shareBtn}`} whileHover={{ scale: 1.03 }}>🔗 Share Analysis</motion.button>
          </div>
        </motion.div>
      </motion.div>
    </section>
  )
}
