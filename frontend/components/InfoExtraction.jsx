'use client'
import { motion } from 'framer-motion'
import styles from './InfoExtraction.module.css'

const entities = [
  { category: 'Persons', catColor: '#6c63ff', items: [{ text: 'Ahmad Khan', conf: 97 }, { text: 'Bilal Hussain', conf: 91 }] },
  { category: 'Locations', catColor: '#00f5ff', items: [{ text: 'Karachi Office', conf: 99 }, { text: 'Defence Phase 5', conf: 87 }] },
  { category: 'Date / Time', catColor: '#ffd60a', items: [{ text: 'Tomorrow 5:00 PM', conf: 95 }, { text: 'Next Monday', conf: 88 }] },
  { category: 'Financial', catColor: '#ff4d6d', items: [{ text: 'PKR 2,50,000', conf: 94 }, { text: 'Bank Transfer', conf: 89 }] },
  { category: 'Contact', catColor: '#00e676', items: [{ text: '+92-300-1234567', conf: 98 }] },
  { category: 'Flagged', catColor: '#ff6b35', items: [{ text: 'Money Transfer', conf: null, flag: true }, { text: 'Suspicious Request', conf: null, flag: true }] },
]

const annotatedParts = [
  { text: '"Assalaam o Alaikum, ', type: 'normal' },
  { text: 'Ahmad Bhai', type: 'person' },
  { text: '. Kal ', type: 'normal' },
  { text: 'sham paanch baje', type: 'date' },
  { text: ' milna hai. ', type: 'normal' },
  { text: 'Karachi office', type: 'location' },
  { text: ' mein aa jaana. ', type: 'normal' },
  { text: 'Dhaaai lakh', type: 'money' },
  { text: ' ki transaction ka mamla hai. Call karna: ', type: 'normal' },
  { text: '0300-1234567', type: 'phone' },
  { text: '"', type: 'normal' },
]

const colorMap = {
  person: { bg: 'rgba(108,99,255,0.25)', color: '#a89bff', label: 'Person' },
  date: { bg: 'rgba(0,245,255,0.2)', color: '#00f5ff', label: 'Date/Time' },
  location: { bg: 'rgba(0,230,118,0.2)', color: '#00e676', label: 'Location' },
  money: { bg: 'rgba(255,77,109,0.2)', color: '#ff4d6d', label: 'Financial' },
  phone: { bg: 'rgba(255,214,10,0.2)', color: '#ffd60a', label: 'Contact' },
  normal: { bg: 'transparent', color: '#ccccee', label: '' },
}

const card = { hidden: { opacity: 0, y: 20 }, show: { opacity: 1, y: 0 } }

export default function InfoExtraction() {
  return (
    <section id="extraction" className={styles.section}>
      <div className="section-header">
        <h2 className="section-title">Key Information Extraction</h2>
        <p className="section-desc">Extracts names, dates, locations, organizations, contacts, financial info, and flags suspicious content using Named Entity Recognition.</p>
      </div>

      <motion.div
        className={styles.grid}
        variants={{ show: { transition: { staggerChildren: 0.08 } } }}
        initial="hidden"
        whileInView="show"
        viewport={{ once: true, margin: '-80px' }}
      >
        {/* Entity Categories */}
        {entities.map((ent, i) => (
          <motion.div key={i} variants={card} className={`glass-card ${styles.entityCard}`} style={{ borderColor: ent.catColor + '33' }}>
            <div className={styles.catHeader} style={{ color: ent.catColor }}>
              {ent.category}
            </div>
            <div className={styles.chips}>
              {ent.items.map((item, j) => (
                <div key={j} className={styles.chip} style={{
                  background: ent.catColor + '18',
                  borderColor: ent.catColor + '55',
                  color: ent.catColor,
                }}>
                  <span>{item.text}</span>
                  <span className={styles.chipConf} style={{ background: ent.catColor + '30' }}>
                    {item.flag ? 'FLAGGED' : `${item.conf}%`}
                  </span>
                </div>
              ))}
            </div>
          </motion.div>
        ))}

        {/* Annotated Transcript */}
        <motion.div variants={card} className={`glass-card full-width ${styles.annotatedCard}`}>
          <div className="card-title">Annotated Transcript <span className="card-badge">NER Highlighted</span></div>
          <div className={styles.annotated}>
            {annotatedParts.map((p, i) => (
              <span
                key={i}
                className={styles.annSpan}
                style={{
                  background: colorMap[p.type].bg,
                  color: colorMap[p.type].color,
                  borderRadius: p.type !== 'normal' ? '4px' : 0,
                  padding: p.type !== 'normal' ? '1px 5px' : 0,
                  fontWeight: p.type !== 'normal' ? 600 : 400,
                }}
              >
                {p.text}
              </span>
            ))}
          </div>
          <div className={styles.legend}>
            {Object.entries(colorMap).filter(([k]) => k !== 'normal').map(([k, v]) => (
              <span key={k} className={styles.legItem} style={{ background: v.bg, color: v.color, borderRadius: 4, padding: '2px 8px' }}>{v.label}</span>
            ))}
          </div>
        </motion.div>
      </motion.div>
    </section>
  )
}
