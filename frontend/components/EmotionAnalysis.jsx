'use client'
import { motion } from 'framer-motion'
import { RadarChart, PolarGrid, PolarAngleAxis, Radar, ResponsiveContainer, AreaChart, Area, XAxis, Tooltip } from 'recharts'
import styles from './EmotionAnalysis.module.css'

const radarData = [
  { emotion: 'Neutral', S1: 35, S2: 20 },
  { emotion: 'Fear', S1: 28, S2: 45 },
  { emotion: 'Frustration', S1: 18, S2: 22 },
  { emotion: 'Calm', S1: 12, S2: 5 },
  { emotion: 'Happiness', S1: 7, S2: 8 },
  { emotion: 'Anger', S1: 0, S2: 0 },
]

const emotions = [
  { name: 'Neutral', pct: 35, color: '#8b8b9a' },
  { name: 'Fear / Anxiety', pct: 28, color: '#ff4d6d' },
  { name: 'Frustration', pct: 18, color: '#ff6b35' },
  { name: 'Calm', pct: 12, color: '#00f5ff' },
  { name: 'Happiness', pct: 7, color: '#ffd60a' },
]

const timelineData = Array.from({ length: 60 }, (_, i) => ({
  t: i,
  neutral: Math.max(0, 35 + Math.sin(i * 0.3) * 15),
  fear: Math.max(0, 28 + Math.sin(i * 0.2 + 1) * 20),
  frustration: Math.max(0, 18 + Math.sin(i * 0.25 + 2) * 12),
  calm: Math.max(0, 12 + Math.sin(i * 0.15 + 3) * 8),
}))

const card = { hidden: { opacity: 0, y: 20 }, show: { opacity: 1, y: 0 } }

export default function EmotionAnalysis() {
  return (
    <section id="emotion" className={styles.section}>
      <div className="section-header">
        <h2 className="section-title">Emotion Classification</h2>
        <p className="section-desc">Identifies emotions including happiness, sadness, anger, fear, neutrality, calmness, excitement, and frustration throughout the recording.</p>
      </div>

      <motion.div
        className={styles.grid}
        variants={{ show: { transition: { staggerChildren: 0.1 } } }}
        initial="hidden"
        whileInView="show"
        viewport={{ once: true, margin: '-80px' }}
      >
        <motion.div variants={card} className={`glass-card ${styles.radarCard}`}>
          <div className="card-title">Emotion Radar (Both Speakers)</div>
          <ResponsiveContainer width="100%" height={280}>
            <RadarChart data={radarData}>
              <PolarGrid stroke="rgba(255,255,255,0.08)" />
              <PolarAngleAxis dataKey="emotion" tick={{ fill: '#8888aa', fontSize: 11 }} />
              <Radar name="Speaker 1" dataKey="S1" stroke="#6c63ff" fill="#6c63ff" fillOpacity={0.25} strokeWidth={2} />
              <Radar name="Speaker 2" dataKey="S2" stroke="#00f5ff" fill="#00f5ff" fillOpacity={0.15} strokeWidth={2} />
            </RadarChart>
          </ResponsiveContainer>
          <div className={styles.radarLegend}>
            <span style={{ color: '#6c63ff' }}>● Speaker 1</span>
            <span style={{ color: '#00f5ff' }}>● Speaker 2</span>
          </div>
        </motion.div>

        <motion.div variants={card} className={`glass-card ${styles.barsCard}`}>
          <div className="card-title">Emotion Intensity — Speaker 1</div>
          <div className={styles.emotionBars}>
            {emotions.map((e, i) => (
              <div key={i} className={styles.emoBarsItem}>
                <span className={styles.emoIcon} style={{ width: 10, height: 10, borderRadius: '50%', background: e.color, display: 'inline-block', flexShrink: 0 }} />
                <div className={styles.emoInfo}>
                  <div className={styles.emoName}>{e.name}</div>
                  <div className={styles.emoBarWrap}>
                    <motion.div
                      className={styles.emoBar}
                      style={{ background: e.color }}
                      initial={{ width: 0 }}
                      whileInView={{ width: `${e.pct}%` }}
                      transition={{ delay: i * 0.1, duration: 0.7 }}
                      viewport={{ once: true }}
                    />
                  </div>
                </div>
                <span className={styles.emoPct} style={{ color: e.color }}>{e.pct}%</span>
              </div>
            ))}
          </div>
        </motion.div>

        <motion.div variants={card} className={`glass-card full-width ${styles.timelineCard}`}>
          <div className="card-title">Emotion Flow Over Time</div>
          <ResponsiveContainer width="100%" height={160}>
            <AreaChart data={timelineData}>
              <defs>
                {[['neutralGrad', '#8b8b9a'], ['fearGrad', '#ff4d6d'], ['frustGrad', '#ff6b35'], ['calmGrad', '#00f5ff']].map(([id, c]) => (
                  <linearGradient key={id} id={id} x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor={c} stopOpacity={0.5} />
                    <stop offset="100%" stopColor={c} stopOpacity={0} />
                  </linearGradient>
                ))}
              </defs>
              <XAxis dataKey="t" hide />
              <Tooltip contentStyle={{ background: 'var(--bg-secondary)', border: '1px solid var(--border)', borderRadius: 8, color: 'var(--text-primary)', fontSize: 11 }} />
              <Area type="monotone" dataKey="neutral" stroke="#8b8b9a" fill="url(#neutralGrad)" strokeWidth={1.5} />
              <Area type="monotone" dataKey="fear" stroke="#ff4d6d" fill="url(#fearGrad)" strokeWidth={1.5} />
              <Area type="monotone" dataKey="frustration" stroke="#ff6b35" fill="url(#frustGrad)" strokeWidth={1.5} />
              <Area type="monotone" dataKey="calm" stroke="#00f5ff" fill="url(#calmGrad)" strokeWidth={1.5} />
            </AreaChart>
          </ResponsiveContainer>
          <div className={styles.tlLegend}>
            {[['Neutral', '#8b8b9a'], ['Fear', '#ff4d6d'], ['Frustration', '#ff6b35'], ['Calm', '#00f5ff']].map(([n, c]) => (
              <span key={n} style={{ color: c }}>■ {n}</span>
            ))}
          </div>
        </motion.div>
      </motion.div>
    </section>
  )
}
