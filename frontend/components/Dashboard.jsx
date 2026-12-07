'use client'
import { useState, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Home, Shield, Wand2, Users, Scale, Moon, Leaf } from 'lucide-react'

import ParticleBackground from './ParticleBackground'
import Sidebar from './Sidebar'
import HeroSection from './HeroSection'
import DetectionWorkspace from './DetectionWorkspace'
import VoiceStudio from './VoiceStudio'
import SpeakerBiographicsPage from './SpeakerBiographicsPage'
import EthicsPage from './EthicsPage'
import Architecture from './Architecture'

import styles from './Dashboard.module.css'

const pageMeta = {
  home:        { title: 'Home',                icon: <Home size={18} color="var(--color-accent)" /> },
  detection:   { title: 'Deepfake Detection',   icon: <Shield size={18} color="var(--color-accent)" /> },
  generation:  { title: 'Voice Generation',    icon: <Wand2 size={18} color="var(--color-accent)" /> },
  biographics: { title: 'Speaker Biographics', icon: <Users size={18} color="var(--color-accent)" /> },
  ethics:      { title: 'Ethics & Legal Use',  icon: <Scale size={18} color="var(--color-accent)" /> },
}

export default function Dashboard() {
  const [activePage, setActivePage] = useState('home')
  const [theme, setTheme] = useState('dark')
  const [pendingAudio, setPendingAudio] = useState(null)

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
  }, [theme])

  const themes = [
    { id: 'dark',  label: 'Dark',  icon: <Moon size={13} /> },
    { id: 'warm',  label: 'Warm',  icon: <Leaf size={13} /> },
  ]

  const handleNav = (pageId) => {
    setActivePage(pageId)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  const meta = pageMeta[activePage] || pageMeta.home

  return (
    <div className={styles.container}>
      {theme === 'dark' && <ParticleBackground />}
      <Sidebar activePage={activePage} onNav={handleNav} />

      <main className={styles.main}>
        {/* Page title strip with theme toggle */}
        <div className={styles.pageBar}>
          <span className={styles.pageBarIcon}>{meta.icon}</span>
          <span className={styles.pageBarTitle}>{meta.title}</span>
          
          <div className={styles.pageBarRight}>
            <div className={styles.themeSwitcher}>
              {themes.map(t => (
                <button
                  key={t.id}
                  className={`${styles.themeChip} ${theme === t.id ? styles.themeChipActive : ''}`}
                  onClick={() => setTheme(t.id)}
                >
                  {t.icon}
                  <span>{t.label}</span>
                </button>
              ))}
            </div>

            <div className={styles.pageBarLive}>
              <span className={styles.liveDot} />
              System Active
            </div>
          </div>
        </div>

        <div className={styles.content}>
          <AnimatePresence mode="wait">
            <motion.div
              key={activePage}
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              transition={{ duration: 0.2, ease: 'easeOut' }}
              className={styles.pageWrapper}
            >
              {activePage === 'home' && (
                <div className={styles.pageGroup}>
                  <HeroSection
                    onStartDetection={() => handleNav('detection')}
                    onStartGeneration={() => handleNav('generation')}
                  />
                  <Architecture />
                </div>
              )}

              {activePage === 'detection' && (
                <div className={styles.pageGroup}>
                  <DetectionWorkspace pendingAudio={pendingAudio} />
                </div>
              )}

              {activePage === 'generation' && (
                <div className={styles.pageGroup}>
                  <VoiceStudio
                    onSendToDetection={(payload) => {
                      setPendingAudio({ ...payload, token: Date.now() })
                      handleNav('detection')
                    }}
                  />
                </div>
              )}

              {activePage === 'biographics' && (
                <div className={styles.pageGroup}>
                  <SpeakerBiographicsPage />
                </div>
              )}

              {activePage === 'ethics' && (
                <div className={styles.pageGroup}>
                  <EthicsPage />
                </div>
              )}
            </motion.div>
          </AnimatePresence>
        </div>

        <footer className={styles.footer}>
          <span>VoxAuth AI &mdash; Audio Forensics &amp; Biometrics</span>
          <span>Legal &amp; Forensic Standard Edition</span>
        </footer>
      </main>
    </div>
  )
}
