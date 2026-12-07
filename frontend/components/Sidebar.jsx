'use client'
import { motion } from 'framer-motion'
import { Home, Shield, Wand2, Users, Scale } from 'lucide-react'
import styles from './Sidebar.module.css'

const navItems = [
  { 
    id: 'home', 
    label: 'Home', 
    sublabel: 'Product Overview', 
    icon: <Home size={18} /> 
  },
  { 
    id: 'detection', 
    label: 'Deepfake Detection', 
    sublabel: 'Detection & Analysis', 
    icon: <Shield size={18} /> 
  },
  { 
    id: 'generation', 
    label: 'Voice Generation', 
    sublabel: 'Voice Synthesis Studio', 
    icon: <Wand2 size={18} /> 
  },
  { 
    id: 'biographics', 
    label: 'Speaker Biographics', 
    sublabel: 'Speaker Database & Filter', 
    icon: <Users size={18} /> 
  },
  { 
    id: 'ethics', 
    label: 'Ethics', 
    sublabel: 'Legal & Ethical Terms', 
    icon: <Scale size={18} /> 
  },
]

export default function Sidebar({ activePage, onNav }) {
  return (
    <motion.aside
      className={styles.sidebar}
      initial={{ x: -260 }}
      animate={{ x: 0 }}
      transition={{ duration: 0.4, ease: 'easeOut' }}
    >
      {/* Logo */}
      <div className={styles.logo}>
        <div className={styles.logoIcon}>
          <svg viewBox="0 0 40 40" fill="none" width="34" height="34">
            <circle cx="20" cy="20" r="18" stroke="url(#g1)" strokeWidth="2" />
            <path d="M12 20 Q16 12 20 20 Q24 28 28 20" stroke="var(--color-accent)" strokeWidth="2.5" strokeLinecap="round" fill="none" />
            <circle cx="20" cy="20" r="3" fill="var(--color-primary)" />
            <defs>
              <linearGradient id="g1" x1="0" y1="0" x2="40" y2="40">
                <stop offset="0%" stopColor="var(--color-primary)" />
                <stop offset="100%" stopColor="var(--color-accent)" />
              </linearGradient>
            </defs>
          </svg>
        </div>
        <div>
          <div className={styles.logoName}>VoxAuth</div>
          <div className={styles.logoSub}>Audio Forensics</div>
        </div>
      </div>

      {/* Nav */}
      <nav className={styles.nav}>
        <div className={styles.groupLabel}>NAVIGATION</div>
        {navItems.map((item) => {
          const isActive = activePage === item.id

          return (
            <button
              key={item.id}
              className={`${styles.navItem} ${isActive ? styles.active : ''}`}
              onClick={() => onNav(item.id)}
            >
              <span className={styles.navIcon}>{item.icon}</span>
              <div className={styles.navTextGroup}>
                <span className={styles.navLabel}>{item.label}</span>
                <span className={styles.navSublabel}>{item.sublabel}</span>
              </div>
              {isActive && (
                <motion.span
                  className={styles.activeIndicator}
                  layoutId="activeIndicator"
                />
              )}
            </button>
          )
        })}
      </nav>

      {/* Footer Status */}
      <div className={styles.statusBar}>
        <span className={styles.statusDot} />
        <span className={styles.statusText}>System Operational</span>
      </div>
    </motion.aside>
  )
}
