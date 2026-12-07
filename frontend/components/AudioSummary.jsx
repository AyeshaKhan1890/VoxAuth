'use client'
import { useState, useEffect } from 'react'
import { motion } from 'framer-motion'
import styles from './AudioSummary.module.css'

const summaryText = `The recorded conversation involves two male speakers discussing a financial transaction of PKR 2,50,000 (Two Lakh Fifty Thousand). Speaker 1 initiates by scheduling a meeting at the Karachi office tomorrow at 5:00 PM. Speaker 2 is instructed to arrive with all documents and confirm the bank transfer details. The conversation concludes with a contact number exchange and confirmation of attendance.`

const topics = ['Financial Transaction', 'Meeting Schedule', 'Karachi Office', 'Money Transfer', 'Contact Exchange']

const timeline = [
  { start: '0:00', end: '0:42', label: 'Introduction & Greeting', color: '#6c63ff', bg: 'rgba(108,99,255,0.1)' },
  { start: '0:42', end: '1:20', label: 'Financial Discussion (Flagged)', color: '#ff4d6d', bg: 'rgba(255,77,109,0.1)' },
  { start: '1:20', end: '1:58', label: 'Meeting Coordination', color: '#00f5ff', bg: 'rgba(0,245,255,0.1)' },
  { start: '1:58', end: '2:34', label: 'Closing & Confirmation', color: '#ffd60a', bg: 'rgba(255,214,10,0.1)' },
]

export default function AudioSummary() {
  const [displayed, setDisplayed] = useState('')
  const [started, setStarted] = useState(false)

  useEffect(() => {
    if (!started) return
    let i = 0
    const interval = setInterval(() => {
      setDisplayed(summaryText.slice(0, i))
      i += 3
      if (i > summaryText.length) clearInterval(interval)
    }, 18)
    return () => clearInterval(interval)
  }, [started])

  return (
    <section id="summarization" className={styles.section}>
      <div className="section-header">
        <h2 className="section-title">Audio Summarization</h2>
        <p className="section-desc">Automatically reads through the audio and generates a short, clear summary of what was discussed.</p>
      </div>

      <div className={styles.grid}>
        <motion.div
          className={`glass-card ${styles.summCard}`}
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
        >
          <div className="card-title">
            AI-Generated Summary
          </div>

          <div className={styles.metaRow}>
            {[['2:34 duration'], ['412 words'], ['87 word summary'], ['78.9% compressed']].map(([txt], i) => (
              <span key={i} className={styles.metaChip}>{txt}</span>
            ))}
          </div>

          <div className={styles.summaryBox}>
            {displayed || <span className={styles.placeholder}>Click "Replay Typewriter" to see the AI summary generate in real-time...</span>}
            {started && displayed.length < summaryText.length && <span className={styles.cursor}>|</span>}
          </div>

          <div className={styles.topicsRow}>
            <span className={styles.topicsLabel}>Key Topics:</span>
            <div className={styles.topicTags}>
              {topics.map((t, i) => (
                <motion.span key={i} className={styles.topicTag} initial={{ scale: 0 }} whileInView={{ scale: 1 }} transition={{ delay: i * 0.1 }} viewport={{ once: true }}>
                  {t}
                </motion.span>
              ))}
            </div>
          </div>

          <button className={styles.replayBtn} onClick={() => { setDisplayed(''); setTimeout(() => setStarted(s => !s), 10); setStarted(true) }}>
            ▶ Replay Typewriter Effect
          </button>
        </motion.div>

        <motion.div
          className={`glass-card ${styles.timelineCard}`}
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.15 }}
          viewport={{ once: true }}
        >
          <div className="card-title">Conversation Timeline</div>
          <div className={styles.timeline}>
            {timeline.map((seg, i) => (
              <motion.div
                key={i}
                className={styles.segment}
                initial={{ opacity: 0, x: -20 }}
                whileInView={{ opacity: 1, x: 0 }}
                transition={{ delay: i * 0.1 }}
                viewport={{ once: true }}
              >
                <div className={styles.segTime}>{seg.start} – {seg.end}</div>
                <div className={styles.segBar} style={{ background: seg.bg, borderLeft: `3px solid ${seg.color}`, color: seg.color }}>
                  {seg.label}
                </div>
              </motion.div>
            ))}
          </div>

          <div className={styles.statsGrid}>
            {[['Total Words', '412'], ['Sentences', '28'], ['Speakers', '2'], ['Language', 'Urdu']].map(([k, v]) => (
              <div key={k} className={styles.statBox}>
                <div className={styles.statVal}>{v}</div>
                <div className={styles.statKey}>{k}</div>
              </div>
            ))}
          </div>
        </motion.div>
      </div>
    </section>
  )
}
