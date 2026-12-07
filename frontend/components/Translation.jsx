'use client'
import { useState } from 'react'
import { motion } from 'framer-motion'
import styles from './Translation.module.css'

const translationSamples = {
  ur: {
    langLabel: 'Urdu',
    original: 'آواز کی ریکارڈنگ سے پتہ چلتا ہے کہ ملاقات کا وقت کل شام پانچ بجے طے ہوا ہے۔ رقم کی منتقلی کے بارے میں بات چیت بھی ہوئی۔ میٹنگ کراچی کے دفتر میں ہوگی۔ براہ کرم وقت پر پہنچیں اور تمام دستاویزات ساتھ لائیں۔',
    translation: (
      <>
        The voice recording indicates that a meeting has been scheduled for{' '}
        <mark className={styles.markDate}>tomorrow evening at 5:00 PM</mark>. There was also discussion regarding{' '}
        <mark className={styles.markMoney}>a money transfer of PKR 250,000</mark>. The meeting will take place at the{' '}
        <mark className={styles.markLocation}>Karachi office</mark>. Please arrive on time and bring all relevant documents. Contact:{' '}
        <mark className={styles.markPhone}>+92-300-1234567</mark>.
      </>
    )
  },
  ps: {
    langLabel: 'Pashto',
    original: 'د غږ ثبتول ښیې چې غونډه د سبا ماښام په ۵ بجو ټاکل شوې ده. د پیسو لیږد په اړه هم خبرې وشوې. غونډه به په پیښور کې ترسره شي. مهرباني وکړئ په وخت ورسیږئ او ټول اسناد له ځانه سره راوړئ.',
    translation: (
      <>
        The voice recording confirms that the meeting is set for{' '}
        <mark className={styles.markDate}>tomorrow evening at 5:00 PM</mark>. Discussions also included{' '}
        <mark className={styles.markMoney}>a fund transfer agreement</mark>. The gathering will take place at the{' '}
        <mark className={styles.markLocation}>Peshawar regional center</mark>. Please ensure prompt arrival with all supporting verification files. Contact:{' '}
        <mark className={styles.markPhone}>+92-311-9876543</mark>.
      </>
    )
  },
}

const qualities = [
  { label: 'BLEU Score', val: 87.2, max: 100 },
  { label: 'Semantic Similarity', val: 94.1, max: 100 },
  { label: 'Entity Preservation', val: 100, max: 100 },
  { label: 'Contextual Accuracy', val: 91.8, max: 100 },
]

const card = { hidden: { opacity: 0, y: 20 }, show: { opacity: 1, y: 0 } }

export default function Translation() {
  const [activeLang, setActiveLang] = useState('ur')
  const currentSample = translationSamples[activeLang]

  return (
    <section id="translation" className={styles.section}>
      <div className="section-header">
        <h2 className="section-title">Audio Translation & Processing</h2>
        <p className="section-desc">Processes and translates Urdu and Pashto speech while preserving forensic context.</p>
      </div>

      <div className={styles.langToggleRow} style={{ display: 'flex', gap: '12px', marginBottom: '20px', flexWrap: 'wrap' }}>
        <button
          className={`btn-secondary ${activeLang === 'ur' ? styles.activeLangBtn : ''}`}
          onClick={() => setActiveLang('ur')}
          style={{
            padding: '8px 18px',
            borderRadius: '8px',
            background: activeLang === 'ur' ? 'rgba(0, 245, 255, 0.15)' : 'rgba(255,255,255,0.05)',
            border: activeLang === 'ur' ? '1px solid #00f5ff' : '1px solid rgba(255,255,255,0.1)',
            color: activeLang === 'ur' ? '#00f5ff' : '#aaa',
            cursor: 'pointer',
            fontWeight: 600,
          }}
        >
          Urdu Sample
        </button>
        <button
          className={`btn-secondary ${activeLang === 'ps' ? styles.activeLangBtn : ''}`}
          onClick={() => setActiveLang('ps')}
          style={{
            padding: '8px 18px',
            borderRadius: '8px',
            background: activeLang === 'ps' ? 'rgba(0, 245, 255, 0.15)' : 'rgba(255,255,255,0.05)',
            border: activeLang === 'ps' ? '1px solid #00f5ff' : '1px solid rgba(255,255,255,0.1)',
            color: activeLang === 'ps' ? '#00f5ff' : '#aaa',
            cursor: 'pointer',
            fontWeight: 600,
          }}
        >
          Pashto Sample
        </button>
      </div>

      <motion.div
        className={styles.grid}
        variants={{ show: { transition: { staggerChildren: 0.1 } } }}
        initial="hidden"
        whileInView="show"
        viewport={{ once: true, margin: '-80px' }}
      >
        <motion.div variants={card} className={`glass-card ${styles.transCard}`}>
          <div className="card-title">Original Transcript <span className={styles.langFlag}>{currentSample.langLabel}</span></div>
          <div className={`${styles.transcriptText} ${styles.rtl}`}>
            {currentSample.original}
          </div>
          <div className={styles.modelTag}>Original Speech Audio ({currentSample.langLabel})</div>
        </motion.div>

        <div className={styles.arrowCol}>
          <div className={styles.arrowCircle}>→</div>
          <div className={styles.arrowLabel}>AI Translation</div>
        </div>

        <motion.div variants={card} className={`glass-card ${styles.transCard}`}>
          <div className="card-title">English Translation <span className={styles.langFlag}>🇬🇧 English</span></div>
          <div className={styles.transcriptText}>
            {currentSample.translation}
          </div>
          <div className={styles.modelTag}>Translated to English</div>
        </motion.div>

        <motion.div variants={card} className={`glass-card full-width ${styles.qualityCard}`}>
          <div className="card-title">Translation Quality Metrics</div>
          <div className={styles.qualityGrid}>
            {qualities.map((q, i) => (
              <div key={i} className={styles.qualityItem}>
                <div className={styles.qualityLabel}>{q.label}</div>
                <div className={styles.qualityBar}>
                  <motion.div
                    className={styles.qualityFill}
                    initial={{ width: 0 }}
                    whileInView={{ width: `${(q.val / q.max) * 100}%` }}
                    transition={{ delay: i * 0.1, duration: 0.8 }}
                    viewport={{ once: true }}
                  />
                </div>
                <div className={styles.qualityVal}>{q.val}{q.label === 'BLEU Score' ? '' : '%'}</div>
              </div>
            ))}
          </div>
        </motion.div>
      </motion.div>
    </section>
  )
}
