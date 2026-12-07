'use client'
import { motion } from 'framer-motion'
import { PieChart, Pie, Cell, Tooltip, ResponsiveContainer, Legend } from 'recharts'
import styles from './NoiseDetection.module.css'

const noiseData = [
  { name: 'Traffic', value: 42, color: '#6c63ff' },
  { name: 'Crowd Chatter', value: 28, color: '#00f5ff' },
  { name: 'Music', value: 18, color: '#ffd60a' },
  { name: 'Wind', value: 8, color: '#00e676' },
  { name: 'Office', value: 4, color: '#ff4d6d' },
]

const snrItems = [
  { label: 'Speech Energy', val: '-12.3 dBFS' },
  { label: 'Noise Floor', val: '-30.7 dBFS' },
  { label: 'Peak Level', val: '-3.1 dBFS' },
  { label: 'Dynamic Range', val: '27.6 dB' },
  { label: 'SNR', val: '18.4 dB' },
]

const card = { hidden: { opacity: 0, y: 20 }, show: { opacity: 1, y: 0 } }

export default function NoiseDetection() {
  return (
    <section id="noise" className={styles.section}>
      <div className="section-header">
        <h2 className="section-title">Background Noise Detection</h2>
        <p className="section-desc">Identifies and classifies background sounds including traffic, crowds, rain, wind, music, and office noise.</p>
      </div>

      <motion.div
        className={styles.grid}
        variants={{ show: { transition: { staggerChildren: 0.1 } } }}
        initial="hidden"
        whileInView="show"
        viewport={{ once: true, margin: '-80px' }}
      >
        <motion.div variants={card} className={`glass-card ${styles.pieCard}`}>
          <div className="card-title">Noise Composition</div>
          <ResponsiveContainer width="100%" height={260}>
            <PieChart>
              <Pie data={noiseData} cx="50%" cy="50%" innerRadius={70} outerRadius={110} paddingAngle={3} dataKey="value">
                {noiseData.map((d, i) => <Cell key={i} fill={d.color} />)}
              </Pie>
              <Tooltip contentStyle={{ background: 'var(--bg-secondary)', border: '1px solid var(--border)', borderRadius: 8, color: 'var(--text-primary)' }} formatter={(v) => `${v}%`} />
              <Legend formatter={(v) => <span style={{ color: 'var(--text-secondary)', fontSize: 12 }}>{v}</span>} />
            </PieChart>
          </ResponsiveContainer>
        </motion.div>

        <motion.div variants={card} className={`glass-card ${styles.eventsCard}`}>
          <div className="card-title">Detected Sound Events</div>
          <div className={styles.eventList}>
            {noiseData.map((n, i) => (
              <div key={i} className={styles.event}>
                <span className={styles.evIcon} style={{ width: 12, height: 12, borderRadius: '50%', background: n.color, display: 'inline-block' }} />
                <div className={styles.evInfo}>
                  <div className={styles.evName}>{n.name}</div>
                  <div className={styles.evBar}>
                    <motion.div
                      className={styles.evFill}
                      style={{ background: n.color }}
                      initial={{ width: 0 }}
                      whileInView={{ width: `${n.value}%` }}
                      transition={{ delay: i * 0.1, duration: 0.7 }}
                      viewport={{ once: true }}
                    />
                  </div>
                </div>
                <span className={styles.evPct} style={{ color: n.color }}>{n.value}%</span>
              </div>
            ))}
          </div>
        </motion.div>

        <motion.div variants={card} className={`glass-card ${styles.snrCard}`}>
          <div className="card-title">Signal Quality Report</div>
          <div className={styles.snrMain}>
            <div className={styles.snrValue}>18.4 dB</div>
            <div className={styles.snrLabel}>Signal-to-Noise Ratio</div>
            <div className={styles.snrBadge}>✓ Good Quality</div>
          </div>
          <div className={styles.snrItems}>
            {snrItems.map((s, i) => (
              <div key={i} className={styles.snrItem}>
                <span className={styles.snrKey}>{s.label}</span>
                <span className={styles.snrVal}>{s.val}</span>
              </div>
            ))}
          </div>
        </motion.div>
      </motion.div>
    </section>
  )
}
