'use client'
import { motion } from 'framer-motion'
import styles from './SpeakerRecognition.module.css'

const speakers = [
  { id: 'S1', color: '#6c63ff', grad: 'linear-gradient(135deg,#6c63ff,#9b59b6)', name: 'Speaker 1', active: '68%', conf: '85.3%', status: 'Not in database' },
  { id: 'S2', color: '#00f5ff', grad: 'linear-gradient(135deg,#00f5ff,#0080ff)', name: 'Speaker 2', active: '32%', conf: '78.9%', status: 'Not in database' },
]

// Diarization segments [leftPct, widthPct, speaker]
const diarSegs = [
  [0, 16, 'S1'], [17, 11, 'S2'], [29, 18, 'S1'], [48, 7, 'S2'],
  [56, 15, 'S1'], [72, 10, 'S2'], [83, 14, 'S1'], [98, 2, 'S2'],
]

const card = { hidden: { opacity: 0, y: 20 }, show: { opacity: 1, y: 0 } }

export default function SpeakerRecognition() {
  return (
    <section id="speaker" className={styles.section}>
      <div className="section-header">
        <h2 className="section-title">Speaker Recognition</h2>
        <p className="section-desc">Identifies and verifies speakers using voice biometrics with similarity scores and speaker diarization timeline.</p>
      </div>

      <motion.div
        className={styles.grid}
        variants={{ show: { transition: { staggerChildren: 0.1 } } }}
        initial="hidden"
        whileInView="show"
        viewport={{ once: true, margin: '-80px' }}
      >
        {/* Speakers */}
        {speakers.map((spk, i) => (
          <motion.div key={i} variants={card} className={`glass-card ${styles.spkCard}`}>
            <div className={styles.spkHeader}>
              <div className={styles.spkAvatar} style={{ background: spk.grad }}>{spk.id}</div>
              <div>
                <div className={styles.spkName}>{spk.name}</div>
                <div className={styles.spkConf} style={{ color: spk.color }}>{spk.conf} confidence</div>
              </div>
            </div>
            <div className={styles.spkStats}>
              <div className={styles.spkStat}>
                <div className={styles.spkStatVal} style={{ color: spk.color }}>{spk.active}</div>
                <div className={styles.spkStatLabel}>Talk Time</div>
              </div>
              <div className={styles.spkStat}>
                <div className={styles.spkStatVal}>Male</div>
                <div className={styles.spkStatLabel}>Gender</div>
              </div>
              <div className={styles.spkStat}>
                <div className={styles.spkStatVal}>Adult</div>
                <div className={styles.spkStatLabel}>Age Group</div>
              </div>
            </div>
            <div className={styles.spkMatchRow}>
              <span className={styles.matchLabel}>DB Match:</span>
              <span className={styles.noMatch}>⊘ Not in database</span>
            </div>
            <div className={styles.voiceprintWrap}>
              {Array.from({ length: 30 }).map((_, j) => (
                <motion.div
                  key={j}
                  className={styles.vpBar}
                  style={{ background: spk.color }}
                  animate={{ height: [8, Math.random() * 40 + 10, 8] }}
                  transition={{ duration: 1.2 + Math.random(), repeat: Infinity, delay: j * 0.04 }}
                />
              ))}
            </div>
            <div className={styles.vpLabel}>Voice Biometric Fingerprint</div>
          </motion.div>
        ))}

        {/* Diarization */}
        <motion.div variants={card} className={`glass-card full-width ${styles.diarCard}`}>
          <div className="card-title">Speaker Diarization Timeline</div>
          <div className={styles.diarTrack}>
            {diarSegs.map(([l, w, s], i) => (
              <motion.div
                key={i}
                className={styles.diarSeg}
                style={{
                  left: `${l}%`,
                  width: `${w}%`,
                  background: s === 'S1' ? 'rgba(108,99,255,0.7)' : 'rgba(0,245,255,0.7)',
                }}
                initial={{ scaleY: 0 }}
                whileInView={{ scaleY: 1 }}
                transition={{ delay: i * 0.05, duration: 0.4 }}
                viewport={{ once: true }}
                title={s}
              />
            ))}
          </div>
          <div className={styles.diarRuler}>
            {['0:00', '0:30', '1:00', '1:30', '2:00', '2:34'].map(t => <span key={t}>{t}</span>)}
          </div>
          <div className={styles.diarLegend}>
            <span style={{ color: '#6c63ff' }}>■ Speaker 1 (68% talk time)</span>
            <span style={{ color: '#00f5ff' }}>■ Speaker 2 (32% talk time)</span>
          </div>
        </motion.div>
      </motion.div>
    </section>
  )
}
