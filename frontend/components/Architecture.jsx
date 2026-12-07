'use client'
import { motion } from 'framer-motion'
import styles from './Architecture.module.css'

const pipeline = [
  { label: 'Audio Upload', sub: 'WAV · MP3 · M4A · OGG' },
  { label: 'Preprocessing', sub: 'Cleanup · Voice Segmentation' },
  { label: 'AI Analysis', sub: 'Voice Pattern Extraction' },
  { label: 'Analysis Modules', sub: 'Parallel Processing' },
  { label: 'Results Scoring', sub: 'Confidence Scoring' },
  { label: 'Report Output', sub: 'Dashboard · PDF Export' },
]

const techStacks = [
  {
    category: 'What Our AI Can Do', items: [
      'Detect if audio is real or AI-generated',
      'Identify and separate multiple speakers',
      'Transcribe and translate speech',
      'Generate audio summaries automatically',
      'Detect speaker emotions in real-time',
      'Filter background noise and classify sounds',
      'Find and flag suspicious speech pauses',
    ]
  },
  {
    category: 'Languages Supported', items: [
      'Urdu (اردو)',
      'Pashto (پښتو)',
    ]
  },
  {
    category: 'Supported File Formats', items: [
      'WAV — Lossless Audio',
      'MP3 — Compressed Audio',
      'M4A — Apple Audio',
      'OGG — Open Format',
      'FLAC — High Quality',
    ]
  },
  {
    category: 'Use Cases', items: [
      'Cybersecurity & Digital Forensics',
      'Fraud Prevention',
      'Law Enforcement',
      'Secure Communications',
      'Behavioral Analysis',
      'Intelligence Gathering',
    ]
  },
]

const card = { hidden: { opacity: 0, y: 20 }, show: { opacity: 1, y: 0 } }

export default function Architecture() {
  return (
    <section id="architecture" className={styles.section}>
      <div className="section-header">
        <div className="section-badge">SYSTEM OVERVIEW</div>
        <h2 className="section-title">How VoxAuth Works</h2>
        <p className="section-desc">From uploading audio to getting results — here's a simple overview of what happens behind the scenes.</p>
      </div>

      {/* Pipeline */}
      <motion.div
        className={styles.pipeline}
        initial={{ opacity: 0 }}
        whileInView={{ opacity: 1 }}
        viewport={{ once: true }}
      >
        {pipeline.map((step, i) => (
          <div key={i} className={styles.pipeStep}>
            <motion.div
              className={styles.pipeCard}
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              transition={{ delay: i * 0.1 }}
              viewport={{ once: true }}
              whileHover={{ scale: 1.05, borderColor: 'rgba(0,245,255,0.5)' }}
            >
              <div className={styles.pipeIcon}></div>
              <div className={styles.pipeLabel}>{step.label}</div>
              <div className={styles.pipeSub}>{step.sub}</div>
            </motion.div>
            {i < pipeline.length - 1 && (
              <motion.div
                className={styles.arrow}
                initial={{ opacity: 0 }}
                whileInView={{ opacity: 1 }}
                transition={{ delay: i * 0.1 + 0.15 }}
                viewport={{ once: true }}
              >
                <div className={styles.arrowLine} />
                <div className={styles.arrowHead}>›</div>
              </motion.div>
            )}
          </div>
        ))}
      </motion.div>

      {/* Tech Stack */}
      <motion.div
        className={styles.techGrid}
        variants={{ show: { transition: { staggerChildren: 0.1 } } }}
        initial="hidden"
        whileInView="show"
        viewport={{ once: true, margin: '-80px' }}
      >
        {techStacks.map((stack, i) => (
          <motion.div key={i} variants={card} className={`glass-card ${styles.techCard}`}>
            <div className={styles.techCategory}>{stack.category}</div>
            <div className={styles.techItems}>
              {stack.items.map((item, j) => (
                <motion.div
                  key={j}
                  className={styles.techItem}
                  initial={{ opacity: 0, x: -10 }}
                  whileInView={{ opacity: 1, x: 0 }}
                  transition={{ delay: j * 0.06 }}
                  viewport={{ once: true }}
                >
                  <span className={styles.techDot} />
                  {item}
                </motion.div>
              ))}
            </div>
          </motion.div>
        ))}
      </motion.div>

      {/* Footer */}
      <div className={styles.footer}>
        <div className={styles.footerLogo}>VoxAuth AI</div>
        <div className={styles.footerText}>AI Audio Biometrics & Deepfake Detection System</div>
        <div className={styles.footerTags}>
          {['Cybersecurity', 'Deep Learning', 'NLP', 'Audio AI', 'Digital Forensics'].map(t => (
            <span key={t} className={styles.footerTag}>{t}</span>
          ))}
        </div>
      </div>
    </section>
  )
}
