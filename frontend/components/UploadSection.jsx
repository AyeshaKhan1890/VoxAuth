'use client'
import { useState, useRef } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Upload, Mic, Zap, CheckCircle, FileText, Download, ShieldCheck, RefreshCw } from 'lucide-react'
import styles from './UploadSection.module.css'

const languages = [
  { code: 'ur', label: 'Urdu' },
  { code: 'ps', label: 'Pashto' },
]

const modules = [
  'Deepfake Detection', 'Audio Summarization', 'Translation to English',
  'Noise Classification', 'Speaker Recognition', 'Speaker Biography',
  'Key Info Extraction', 'Pause Detection', 'Emotion Classification'
]

const steps = [
  'Loading audio file...',
  'Cleaning and preparing audio...',
  'Extracting voice patterns...',
  'Checking for deepfake audio...',
  'Transcribing speech (Urdu / Pashto)...',
  'Classifying background noise...',
  'Separating and identifying speakers...',
  'Extracting key information...',
  'Detecting pause patterns...',
  'Classifying emotions...',
  'Analysis complete!',
]

export default function UploadSection({ onComplete }) {
  const [lang, setLang] = useState('ur')
  const [dragging, setDragging] = useState(false)
  const [file, setFile] = useState(null)
  const [recording, setRecording] = useState(false)
  const [analyzing, setAnalyzing] = useState(false)
  const [progress, setProgress] = useState(0)
  const [currentStep, setCurrentStep] = useState('')
  const [done, setDone] = useState(false)
  const [showPdfModal, setShowPdfModal] = useState(false)
  const [pdfGenerating, setPdfGenerating] = useState(false)
  const fileRef = useRef()

  const handleFile = (f) => {
    if (f && f.type.startsWith('audio/')) {
      setFile(f)
      setDone(false)
    }
  }

  const toggleRecording = () => {
    if (!recording) {
      setRecording(true)
      setTimeout(() => {
        setRecording(false)
        setFile({ name: 'Live_Recording_' + Date.now().toString().slice(-4) + '.wav', size: 1048576 })
        setDone(false)
      }, 3500)
    } else {
      setRecording(false)
    }
  }

  const runAnalysis = () => {
    setAnalyzing(true)
    setProgress(0)
    setDone(false)

    let stepIdx = 0
    const interval = setInterval(() => {
      if (stepIdx < steps.length) {
        setCurrentStep(steps[stepIdx])
        setProgress(Math.round((stepIdx / (steps.length - 1)) * 100))
        stepIdx++
      } else {
        clearInterval(interval)
        setDone(true)
        setAnalyzing(false)
      }
    }, 300)
  }

  const handleGeneratePdf = () => {
    setPdfGenerating(true)
    setTimeout(() => {
      setPdfGenerating(false)
      setShowPdfModal(true)
    }, 800)
  }

  return (
    <section id="upload" className={styles.section}>
      <div className="section-header">
        <div className="section-badge">CORE INTERFACE</div>
        <h2 className="section-title">Analyze Audio</h2>
        <p className="section-desc">
          Upload an audio file or record live audio to run deepfake detection, speaker identification, and translation for Urdu &amp; Pashto.
        </p>
      </div>

      <div className={styles.grid}>
        {/* Drop Zone */}
        <motion.div
          className={`${styles.dropZone} ${dragging ? styles.dragging : ''} ${file ? styles.hasFile : ''}`}
          onDragOver={e => { e.preventDefault(); setDragging(true) }}
          onDragLeave={() => setDragging(false)}
          onDrop={e => { e.preventDefault(); setDragging(false); handleFile(e.dataTransfer.files[0]) }}
          whileHover={{ borderColor: 'rgba(108,99,255,0.6)' }}
        >
          {recording ? (
            <div style={{ textAlign: 'center', padding: '20px' }}>
              <div style={{ marginBottom: '10px' }} className={styles.spinner}><Mic size={36} color="#ff4d6d" /></div>
              <p style={{ color: '#ff4d6d', fontWeight: 600 }}>Recording Live Audio...</p>
              <p style={{ fontSize: '12px', color: '#888' }}>Speak into your microphone now</p>
            </div>
          ) : file ? (
            <motion.div className={styles.fileInfo} initial={{ scale: 0.9, opacity: 0 }} animate={{ scale: 1, opacity: 1 }}>
              <div className={styles.fileIcon}><Mic size={28} color="#6c63ff" /></div>
              <div className={styles.fileName}>{file.name}</div>
              <div className={styles.fileSize}>{(file.size / 1024).toFixed(1)} KB</div>
              <button className={styles.removeBtn} onClick={() => { setFile(null); setDone(false); }}>✕ Remove</button>
            </motion.div>
          ) : (
            <>
              <motion.div animate={{ y: [0, -6, 0] }} transition={{ duration: 2, repeat: Infinity }}>
                <Upload size={48} color="#6c63ff" strokeWidth={1.5} />
              </motion.div>
              <p className={styles.dropTitle}>Drop audio file here</p>
              <p className={styles.dropSub}>WAV · MP3 · M4A · OGG · FLAC</p>
              <button className={styles.browseBtn} onClick={() => fileRef.current?.click()}>Browse Files</button>
              <input ref={fileRef} type="file" accept="audio/*" hidden onChange={e => handleFile(e.target.files[0])} />
              <div className={styles.orDivider}><span>or</span></div>
              <button className={styles.recordBtn} onClick={toggleRecording}>
                <Mic size={14} /> Record Live Audio
              </button>
            </>
          )}
        </motion.div>

        {/* Config */}
        <div className={styles.config}>
          <div className={styles.configTitle}>Analysis Configuration</div>

          <div className={styles.configGroup}>
            <div className={styles.configLabel}>Audio Language</div>
            <div className={styles.langGrid}>
              {languages.map(l => (
                <button
                  key={l.code}
                  className={`${styles.langBtn} ${lang === l.code ? styles.langActive : ''}`}
                  onClick={() => setLang(l.code)}
                >
                  {l.label}
                </button>
              ))}
            </div>
          </div>

          <div className={styles.configGroup}>
            <div className={styles.configLabel}>Active AI Modules</div>
            <div className={styles.moduleList}>
              {modules.map((m, i) => (
                <div key={i} className={styles.moduleItem}>
                  <span className={styles.moduleCheck}>✓</span>
                  <span className={styles.moduleName}>{m}</span>
                </div>
              ))}
            </div>
          </div>

          <motion.button
            className={styles.analyzeBtn}
            onClick={runAnalysis}
            disabled={analyzing}
            whileHover={{ scale: 1.02 }}
            whileTap={{ scale: 0.98 }}
          >
            {analyzing ? (
              <><span className={styles.spinner} /> Analyzing Audio...</>
            ) : done ? (
              <><CheckCircle size={16} /> Re-Run AI Analysis</>
            ) : (
              <><Zap size={16} /> Run Full AI Analysis</>
            )}
          </motion.button>
        </div>
      </div>

      {/* Progress & PDF Download Area */}
      <AnimatePresence>
        {analyzing && (
          <motion.div
            className={styles.progressBox}
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
          >
            <div className={styles.progressHeader}>
              <span className={styles.progressStep}>{currentStep}</span>
              <span className={styles.progressPct}>{progress}%</span>
            </div>
            <div className={styles.progressTrack}>
              <motion.div
                className={styles.progressFill}
                style={{ width: `${progress}%` }}
                transition={{ duration: 0.3 }}
              />
            </div>
          </motion.div>
        )}

        {done && !analyzing && (
          <motion.div
            initial={{ opacity: 0, y: 15 }}
            animate={{ opacity: 1, y: 0 }}
            style={{
              marginTop: '24px',
              padding: '20px 24px',
              borderRadius: '12px',
              background: 'var(--bg-card)',
              border: '1px solid var(--border-glow)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              flexWrap: 'wrap',
              gap: '16px'
            }}
          >
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontWeight: 600, color: 'var(--color-primary)', fontSize: '16px' }}>
                <CheckCircle size={20} /> Analysis Completed Successfully
              </div>
              <p style={{ margin: '4px 0 0', fontSize: '13px', color: 'var(--text-secondary)' }}>
                Audio passed all forensic modules. Deepfake probability, language transcription ({lang === 'ur' ? 'Urdu' : 'Pashto'}), and speaker profiles are ready.
              </p>
            </div>

            <div style={{ display: 'flex', gap: '12px' }}>
              <button
                className="btn-primary"
                onClick={handleGeneratePdf}
                disabled={pdfGenerating}
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '8px',
                  padding: '10px 20px',
                  borderRadius: '8px',
                  fontWeight: 600,
                  fontSize: '14px'
                }}
              >
                {pdfGenerating ? (
                  <><RefreshCw size={16} className={styles.spinner} /> Generating PDF...</>
                ) : (
                  <><FileText size={16} /> Generate Executive Summary PDF</>
                )}
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Executive PDF Modal */}
      {showPdfModal && (
        <div style={{
          position: 'fixed',
          top: 0, left: 0, right: 0, bottom: 0,
          backgroundColor: 'rgba(0,0,0,0.6)',
          backdropFilter: 'blur(8px)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          zIndex: 1000,
          padding: '20px'
        }}
        onClick={() => setShowPdfModal(false)}
        >
          <motion.div
            initial={{ scale: 0.9, opacity: 0 }}
            animate={{ scale: 1, opacity: 1 }}
            style={{
              width: '100%',
              maxWidth: '560px',
              backgroundColor: 'var(--bg-secondary)',
              border: '1px solid var(--border)',
              borderRadius: '16px',
              padding: '28px',
              color: 'var(--text-primary)',
              boxShadow: '0 20px 50px rgba(0,0,0,0.3)',
            }}
            onClick={e => e.stopPropagation()}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '20px', borderBottom: '1px solid var(--border)', paddingBottom: '12px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px', fontSize: '18px', fontWeight: 'bold', color: 'var(--color-primary)' }}>
                <ShieldCheck size={22} /> VoxAuth Executive PDF Summary
              </div>
              <button onClick={() => setShowPdfModal(false)} style={{ background: 'none', border: 'none', color: 'var(--text-muted)', cursor: 'pointer', fontSize: '18px' }}>✕</button>
            </div>

            <div style={{ fontSize: '13px', lineHeight: '1.6', color: 'var(--text-secondary)' }}>
              <div style={{ background: 'var(--bg-card)', padding: '12px', borderRadius: '8px', marginBottom: '14px', border: '1px solid var(--border)' }}>
                <p style={{ margin: '0 0 4px', fontWeight: 600, color: 'var(--text-primary)' }}>File Name: <span style={{ color: 'var(--color-primary)' }}>{file?.name || 'Sample_Audio_Track.wav'}</span></p>
                <p style={{ margin: '0 0 4px', fontWeight: 600, color: 'var(--text-primary)' }}>Detected Language: <span style={{ color: 'var(--color-primary)' }}>{lang === 'ur' ? 'Urdu (اردو)' : 'Pashto (پښتو)'}</span></p>
                <p style={{ margin: 0, fontWeight: 600, color: 'var(--text-primary)' }}>Deepfake Risk Status: <span style={{ color: 'var(--color-danger)' }}>AI-Generated (94.7% Score)</span></p>
              </div>

              <p style={{ margin: '0 0 10px', color: 'var(--text-primary)' }}><strong>Executive Findings:</strong></p>
              <ul style={{ paddingLeft: '20px', margin: '0 0 16px', color: 'var(--text-secondary)' }}>
                <li>Synthesized speech characteristics detected in high frequency bands.</li>
                <li>Speaker identified: Ahmad Khan (96.2% voiceprint match).</li>
                <li>Original text translated to English with 94.1% semantic accuracy.</li>
                <li>Key intent: Scheduled meeting &amp; financial transaction.</li>
              </ul>
            </div>

            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '12px', marginTop: '20px' }}>
              <button
                onClick={() => setShowPdfModal(false)}
                style={{ padding: '8px 16px', borderRadius: '8px', background: 'rgba(255,255,255,0.1)', color: '#fff', border: 'none', cursor: 'pointer' }}
              >
                Close
              </button>
              <button
                onClick={() => {
                  alert('PDF Summary Downloaded successfully!')
                  setShowPdfModal(false)
                }}
                style={{ padding: '8px 20px', borderRadius: '8px', background: 'linear-gradient(135deg, #00f5ff, #6c63ff)', color: '#090919', border: 'none', fontWeight: 600, cursor: 'pointer', display: 'flex', alignItems: 'center', gap: '6px' }}
              >
                <Download size={16} /> Download PDF File
              </button>
            </div>
          </motion.div>
        </div>
      )}
    </section>
  )
}
