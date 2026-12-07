'use client'
import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Shield, Activity, FileText } from 'lucide-react'

import UploadSection from './UploadSection'
import DeepfakeDetection from './DeepfakeDetection'
import SpeakerRecognition from './SpeakerRecognition'
import EmotionAnalysis from './EmotionAnalysis'
import NoiseDetection from './NoiseDetection'
import PauseDetection from './PauseDetection'
import AudioSummary from './AudioSummary'
import Translation from './Translation'
import InfoExtraction from './InfoExtraction'

import styles from './DetectionWorkspace.module.css'

const tabs = [
  { id: 'tab1', label: 'Detection & Speaker ID', icon: <Shield size={16} /> },
  { id: 'tab2', label: 'Emotion, Noise & Pause Check', icon: <Activity size={16} /> },
  { id: 'tab3', label: 'Summary, Translation & Key Info', icon: <FileText size={16} /> },
]

export default function DetectionWorkspace({ detectionData }) {
  const [activeTab, setActiveTab] = useState('tab1')

  return (
    <div className={styles.workspace}>
      {/* Header Bar with 3 Tabs */}
      <div className={styles.tabHeader}>
        <div className={styles.tabList}>
          {tabs.map((tab) => {
            const isActive = activeTab === tab.id
            return (
              <button
                key={tab.id}
                className={`${styles.tabBtn} ${isActive ? styles.activeTab : ''}`}
                onClick={() => setActiveTab(tab.id)}
              >
                <span className={styles.tabIcon}>{tab.icon}</span>
                <span>{tab.label}</span>
                {isActive && (
                  <motion.div
                    className={styles.activeLine}
                    layoutId="activeTabLine"
                  />
                )}
              </button>
            )
          })}
        </div>
      </div>

      {/* Tab Content */}
      <div className={styles.tabContent}>
        <AnimatePresence mode="wait">
          <motion.div
            key={activeTab}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -10 }}
            transition={{ duration: 0.2 }}
            className={styles.tabPane}
          >
            {activeTab === 'tab1' && (
              <div className={styles.paneGroup}>
                <UploadSection />
                <DeepfakeDetection detectionData={detectionData} />
                <SpeakerRecognition />
              </div>
            )}

            {activeTab === 'tab2' && (
              <div className={styles.paneGroup}>
                <EmotionAnalysis />
                <NoiseDetection />
                <PauseDetection />
              </div>
            )}

            {activeTab === 'tab3' && (
              <div className={styles.paneGroup}>
                <AudioSummary />
                <Translation />
                <InfoExtraction />
              </div>
            )}
          </motion.div>
        </AnimatePresence>
      </div>
    </div>
  )
}
