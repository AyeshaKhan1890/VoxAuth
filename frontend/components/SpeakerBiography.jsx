'use client'
import { motion } from 'framer-motion'
import styles from './SpeakerBiography.module.css'

const speakers = [
  {
    id: 'S1', initials: 'S1', grad: 'linear-gradient(135deg,#6c63ff,#9b59b6)',
    ring: '#6c63ff', conf: '85.3%',
    attrs: [
      { label: 'Gender', val: 'Male' },
      { label: 'Estimated Age', val: '30–40 years' },
      { label: 'Accent / Origin', val: 'Pakistani (Urdu-speaking)' },
      { label: 'Voice Pitch', val: 'Medium-Low (110 Hz avg)' },
      { label: 'Speaking Rate', val: '142 words/min (Normal)' },
      { label: 'Vocal Texture', val: 'Baritone, Clear' },
      { label: 'Stress Level', val: 'Elevated (Moderate)' },
    ],
    traits: ['Native Urdu', 'Urban accent', 'Dominant speaker'],
  },
  {
    id: 'S2', initials: 'S2', grad: 'linear-gradient(135deg,#00f5ff,#0080ff)',
    ring: '#00f5ff', conf: '78.9%',
    attrs: [
      { label: 'Gender', val: 'Male' },
      { label: 'Estimated Age', val: '25–35 years' },
      { label: 'Accent / Origin', val: 'Punjabi-Urdu Mix' },
      { label: 'Voice Pitch', val: 'Medium (130 Hz avg)' },
      { label: 'Speaking Rate', val: '118 words/min (Slow)' },
      { label: 'Vocal Texture', val: 'Tenor, Slightly hoarse' },
      { label: 'Stress Level', val: 'High (Anxious)' },
    ],
    traits: ['Bilingual', 'Regional accent', 'Submissive tone'],
  },
]

const card = { hidden: { opacity: 0, y: 20 }, show: { opacity: 1, y: 0 } }

export default function SpeakerBiography() {
  return (
    <section id="biography" className={styles.section}>
      <div className="section-header">
        <h2 className="section-title">Speaker Biographies</h2>
        <p className="section-desc">Auto-generates speaker profiles from voice characteristics including gender, age, accent, pitch, and speaking rate.</p>
      </div>

      <motion.div
        className={styles.grid}
        variants={{ show: { transition: { staggerChildren: 0.12 } } }}
        initial="hidden"
        whileInView="show"
        viewport={{ once: true, margin: '-80px' }}
      >
        {speakers.map((spk, i) => (
          <motion.div key={i} variants={card} className={`glass-card ${styles.bioCard}`}>
            <div className={styles.bioHeader}>
              <div className={styles.bioAvatar} style={{ background: spk.grad }}>
                <div className={styles.bioRing} style={{ borderColor: spk.ring }} />
                {spk.initials}
              </div>
              <div>
                <div className={styles.bioSpeakerId}>Speaker {spk.id.slice(1)}</div>
                <div className={styles.bioConfBadge} style={{ color: spk.ring, borderColor: spk.ring }}>
                  {spk.conf} Confidence
                </div>
              </div>
            </div>

            <div className={styles.attrs}>
              {spk.attrs.map((a, j) => (
                <motion.div
                  key={j}
                  className={styles.attr}
                  initial={{ opacity: 0, x: -10 }}
                  whileInView={{ opacity: 1, x: 0 }}
                  transition={{ delay: j * 0.06 }}
                  viewport={{ once: true }}
                >
                  <span className={styles.attrLabel}>{a.label}</span>
                  <span className={styles.attrVal}>{a.val}</span>
                </motion.div>
              ))}
            </div>

            <div className={styles.traits}>
              {spk.traits.map((t, j) => (
                <span key={j} className={styles.traitChip} style={{ borderColor: spk.ring + '55', color: spk.ring }}>{t}</span>
              ))}
            </div>
          </motion.div>
        ))}
      </motion.div>
    </section>
  )
}
