'use client'
import { useEffect, useRef } from 'react'
import { motion } from 'framer-motion'
import styles from './HeroSection.module.css'

const stats = [
  { value: '97.4%', label: 'Accuracy' },
  { value: '2', label: 'Languages (Urdu & Pashto)' },
  { value: '1.2s', label: 'Analysis Time' },
  { value: '5', label: 'Modules' },
]

const pills = [
  { label: 'Deepfake Detection' },
  { label: 'Speaker ID' },
  { label: 'Emotion AI' },
  { label: 'Translation' },
  { label: 'Info Extraction' },
  { label: 'Noise Analysis' },
]

export default function HeroSection({ onAnalyze, onStartVoiceStudio }) {
  const waveRef = useRef(null)

  useEffect(() => {
    const canvas = waveRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    let animId, t = 0

    const draw = () => {
      const w = canvas.width, h = canvas.height
      ctx.clearRect(0, 0, w, h)

      // Grid lines
      ctx.strokeStyle = 'rgba(108,99,255,0.08)'
      ctx.lineWidth = 1
      for (let y = 0; y < h; y += 20) {
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke()
      }

      // Waveforms
      const waves = [
        { color: '#6c63ff', amp: 28, freq: 0.018, speed: 0.04, alpha: 0.9, width: 2.5 },
        { color: '#00f5ff', amp: 18, freq: 0.025, speed: 0.06, alpha: 0.6, width: 1.5 },
        { color: '#ff4d6d', amp: 10, freq: 0.04, speed: 0.02, alpha: 0.4, width: 1 },
      ]

      waves.forEach(({ color, amp, freq, speed, alpha, width }) => {
        ctx.beginPath()
        ctx.strokeStyle = color
        ctx.globalAlpha = alpha
        ctx.lineWidth = width
        for (let x = 0; x <= w; x++) {
          const noiseAmp = amp * (0.7 + 0.3 * Math.sin(x * 0.05 + t * 0.3))
          const y = h / 2 + noiseAmp * Math.sin(x * freq + t * speed)
          x === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)
        }
        ctx.stroke()
      })

      // Center line
      ctx.globalAlpha = 0.15
      ctx.strokeStyle = '#ffffff'
      ctx.lineWidth = 1
      ctx.setLineDash([4, 4])
      ctx.beginPath(); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke()
      ctx.setLineDash([])
      ctx.globalAlpha = 1

      t++
      animId = requestAnimationFrame(draw)
    }
    draw()
    return () => cancelAnimationFrame(animId)
  }, [])

  return (
    <section id="hero" className={styles.hero}>
      <div className={styles.left}>
        <motion.div
          className={styles.badge}
          initial={{ opacity: 0, y: -10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.2 }}
        >
          <span className={styles.badgeDot} />
          AI-Powered · Real-Time · Urdu &amp; Pashto
        </motion.div>

        <motion.h1
          className={styles.title}
          initial={{ opacity: 0, y: -20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.3 }}
        >
          <span className="gradient-text">VoxAuth AI</span>
          <br />Audio Biometrics &amp;<br />Deepfake Detection
        </motion.h1>

        <motion.p
          className={styles.subtitle}
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.4 }}
        >
          Detect deepfakes, identify speakers, translate speech, and extract key information from audio recordings — supporting <strong>Urdu and Pashto</strong>.
        </motion.p>

      </div>

      <motion.div
        className={styles.right}
        initial={{ opacity: 0, x: 40 }}
        animate={{ opacity: 1, x: 0 }}
        transition={{ delay: 0.4 }}
      >
        <div className={styles.waveContainer}>
          <div className={styles.waveHeader}>
            <span className={styles.recDot} />
            <span className={styles.waveLabel}>Live Audio Stream</span>
            <span className={styles.waveStatus}>ANALYZING</span>
          </div>
          <canvas ref={waveRef} width={480} height={140} className={styles.waveCanvas} />
          <div className={styles.waveFooter}>
            <span className="mono" style={{ fontSize: 10, color: 'var(--text-muted)' }}>16kHz</span>
            <span className="mono" style={{ fontSize: 10, color: 'var(--text-muted)' }}>MONO</span>
            <span className="mono" style={{ fontSize: 10, color: 'var(--text-muted)' }}>WAV</span>
            <span className="mono" style={{ fontSize: 10, color: 'var(--text-muted)' }}>2:34</span>
          </div>
        </div>

        <div className={styles.pills}>
          {pills.map((p, i) => (
            <motion.div
              key={i}
              className={styles.pill}
              initial={{ opacity: 0, scale: 0.8 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ delay: 0.6 + i * 0.08 }}
              whileHover={{ scale: 1.08 }}
            >
              {p.label}
            </motion.div>
          ))}
        </div>
      </motion.div>
    </section>
  )
}
