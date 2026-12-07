'use client'
import { motion } from 'framer-motion'
import { Scale, ShieldAlert, FileCheck, Lock, CheckCircle, AlertTriangle } from 'lucide-react'
import styles from './EthicsPage.module.css'

const guidelines = [
  {
    icon: <FileCheck size={20} color="var(--color-accent)" />,
    title: 'Legal Admissibility & Chain of Custody',
    desc: 'All forensic audio analysis outputs produced by VoxAuth AI strictly comply with standard digital evidence chain-of-custody protocols for legal presentation.',
  },
  {
    icon: <Lock size={20} color="var(--color-primary)" />,
    title: 'Privacy & Voice Data Governance',
    desc: 'Voice biometrics, acoustic fingerprints, and metadata extracted during processing are protected under strict biometric data protection compliance standards.',
  },
  {
    icon: <ShieldAlert size={20} color="var(--color-warn)" />,
    title: 'Ethical Synthesis & Voice Cloning Boundaries',
    desc: 'Deepfake voice generation tools must only be used in authorized security testing, educational research, or legitimate forensic investigation scenarios with consent.',
  },
  {
    icon: <CheckCircle size={20} color="var(--color-success)" />,
    title: 'Forensic Verification Standards',
    desc: 'Detection scoring relies on verifiable acoustic feature extraction, frequency spectrum analysis, and non-destructive voice signature verification.',
  },
]

const prohibitedActions = [
  'Unauthorized voice cloning of individuals without explicit consent or legal authorization.',
  'Generating deceptive synthetic audio for impersonation or financial fraud.',
  'Altering chain-of-custody metadata on legal voice recordings.',
  'Bypassing biometric voice authentication systems without authorization.',
]

export default function EthicsPage() {
  return (
    <section className={styles.section}>
      <div className="section-header">
        <h2 className="section-title">Ethics &amp; Legal Use Framework</h2>
        <p className="section-desc">
          Official compliance guidelines, legal admissibility standards, and ethical boundaries for AI audio forensics and voice synthesis.
        </p>
      </div>

      <div className={styles.grid}>
        {guidelines.map((g, idx) => (
          <motion.div
            key={idx}
            className={`glass-card ${styles.card}`}
            initial={{ opacity: 0, y: 15 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: idx * 0.1 }}
          >
            <div className={styles.cardHeader}>
              <div className={styles.iconBox}>{g.icon}</div>
              <h3 className={styles.cardTitleText}>{g.title}</h3>
            </div>
            <p className={styles.cardDesc}>{g.desc}</p>
          </motion.div>
        ))}
      </div>

      <motion.div
        className={`glass-card ${styles.prohibitedCard}`}
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.4 }}
      >
        <div className={styles.prohibitedHeader}>
          <AlertTriangle size={20} color="var(--color-danger)" />
          <h3>Prohibited Uses &amp; Misuse Penalties</h3>
        </div>
        <div className={styles.prohibitedList}>
          {prohibitedActions.map((item, i) => (
            <div key={i} className={styles.prohibitedItem}>
              <span className={styles.bulletDot} />
              <span>{item}</span>
            </div>
          ))}
        </div>
      </motion.div>
    </section>
  )
}
