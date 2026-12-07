'use client'
import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Play, Pause, RefreshCw, Volume2, Wand2, ArrowRight, ShieldAlert, CheckCircle2 } from 'lucide-react'
import styles from './VoiceStudio.module.css'

const speakers = {
  ur: [
    { id: 'u1', name: 'Ahmad Khan', gender: 'Male', pitch: 'Medium-Low', desc: 'Urban Karachi accent, baritone' },
    { id: 'u2', name: 'Zainab Bibi', gender: 'Female', pitch: 'Medium-High', desc: 'Clear Lahori accent, warm tone' },
    { id: 'u3', name: 'Bilal Raza', gender: 'Male', pitch: 'Medium', desc: 'Neutral Urdu, news-reader style' },
    { id: 'u4', name: 'Ayesha Malik', gender: 'Female', pitch: 'High', desc: 'Soft-spoken, formal register' },
  ],
  ps: [
    { id: 'p1', name: 'Gul Khan', gender: 'Male', pitch: 'Low', desc: 'Southern Pashto dialect, deep voice' },
    { id: 'p2', name: 'Nargis Gul', gender: 'Female', pitch: 'Medium', desc: 'Peshawar dialect, clear pronunciation' },
    { id: 'p3', name: 'Habibullah', gender: 'Male', pitch: 'Medium-Low', desc: 'Northern Pashto, calm tone' },
    { id: 'p4', name: 'Palwasha', gender: 'Female', pitch: 'High', desc: 'Khost dialect, expressive voice' },
  ],
}

const sampleTexts = {
  ur: 'میں کل کراچی کے دفتر میں آپ سے ملوں گا اور ادائیگی منتقل کر دوں گا۔',
  ps: 'زه به سبا د پیښور دفتر ته درشم او ستاسو سره به وغږیږم۔',
}

const card = { hidden: { opacity: 0, y: 16 }, show: { opacity: 1, y: 0 } }

export default function VoiceStudio({ onSendToDetection }) {
  const [lang, setLang] = useState('ur')
  const [selectedSpeaker, setSelectedSpeaker] = useState('u1')
  const [scriptText, setScriptText] = useState(sampleTexts.ur)
  const [generating, setGenerating] = useState(false)
  const [generated, setGenerated] = useState(false)
  const [playing, setPlaying] = useState(false)
  const [progress, setProgress] = useState(0)

  const handleLangChange = (l) => {
    setLang(l)
    setSelectedSpeaker(speakers[l][0].id)
    setScriptText(sampleTexts[l])
    setGenerated(false)
  }

  const handleGenerate = () => {
    if (!scriptText.trim()) return
    setGenerating(true)
    setGenerated(false)
    setProgress(0)
    let p = 0
    const iv = setInterval(() => {
      p += 8
      setProgress(Math.min(p, 100))
      if (p >= 100) {
        clearInterval(iv)
        setGenerating(false)
        setGenerated(true)
      }
    }, 180)
  }

  const activeSpeaker = speakers[lang].find(s => s.id === selectedSpeaker) || speakers[lang][0]

  const handleSendToDetect = () => {
    if (onSendToDetection) {
      onSendToDetection({
        isGenerated: true,
        voiceName: activeSpeaker.name,
        script: scriptText,
        detectedScore: 94.7,
      })
    }
  }

  return (
    <section id="voice-studio" className={styles.section}>
      <div className="section-header">
        <div className="section-badge">DEEPFAKE GENERATOR</div>
        <h2 className="section-title">Deepfake Voice Generator</h2>
        <p className="section-desc">
          Select a language, choose a speaker, enter your text, and generate a synthetic deepfake voice.
        </p>
      </div>

      <div className={styles.container}>
        <div className={styles.grid}>

          {/* ── Left Panel: Controls ── */}
          <div className={styles.controlsCard}>
            <div className={styles.cardHeader}>
              <Wand2 size={18} className={styles.headerIcon} />
              <h3 className={styles.cardTitle}>Voice Configuration</h3>
            </div>

            {/* Step 1: Language */}
            <div className={styles.formGroup}>
              <label className={styles.label}>1. Select Language</label>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
                {[
                  { code: 'ur', label: 'Urdu', native: 'اردو' },
                  { code: 'ps', label: 'Pashto', native: 'پښتو' },
                ].map(l => (
                  <button
                    key={l.code}
                    className={`${styles.voiceBtn} ${lang === l.code ? styles.voiceActive : ''}`}
                    onClick={() => handleLangChange(l.code)}
                    style={{ flexDirection: 'column', gap: '4px', padding: '14px 12px', textAlign: 'center' }}
                  >
                    <span style={{ fontWeight: 700, fontSize: '15px' }}>{l.label}</span>
                    <span style={{ fontSize: '13px', opacity: 0.7, fontFamily: 'inherit' }}>{l.native}</span>
                  </button>
                ))}
              </div>
            </div>

            {/* Step 2: Speaker Selection */}
            <div className={styles.formGroup}>
              <label className={styles.label}>2. Choose Speaker</label>
              <div className={styles.voiceGrid}>
                <AnimatePresence mode="wait">
                  <motion.div
                    key={lang}
                    initial={{ opacity: 0, y: 8 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0 }}
                    transition={{ duration: 0.2 }}
                    style={{ display: 'contents' }}
                  >
                    {speakers[lang].map(spk => (
                      <button
                        key={spk.id}
                        className={`${styles.voiceBtn} ${selectedSpeaker === spk.id ? styles.voiceActive : ''}`}
                        onClick={() => { setSelectedSpeaker(spk.id); setGenerated(false) }}
                        style={{ alignItems: 'flex-start', gap: '10px', padding: '12px 14px' }}
                      >
                        <div className={styles.voiceAvatar}>{spk.name[0]}</div>
                        <div className={styles.voiceMeta}>
                          <div className={styles.voiceName}>{spk.name}</div>
                          <div className={styles.voiceLang}>{spk.gender} · {spk.pitch} pitch</div>
                          <div style={{ fontSize: '11px', color: '#666', marginTop: '2px' }}>{spk.desc}</div>
                        </div>
                      </button>
                    ))}
                  </motion.div>
                </AnimatePresence>
              </div>
            </div>

            {/* Step 3: Text Input */}
            <div className={styles.formGroup}>
              <label className={styles.label}>3. Enter Text to Synthesize</label>
              <textarea
                className={styles.scriptInput}
                rows={4}
                value={scriptText}
                onChange={e => setScriptText(e.target.value)}
                placeholder={lang === 'ur' ? 'اردو میں متن یہاں لکھیں...' : 'دلته پښتو متن ولیکئ...'}
                dir="rtl"
              />
              <div style={{ fontSize: '12px', color: '#666', marginTop: '6px', textAlign: 'right' }}>
                {scriptText.length} characters
              </div>
            </div>

            {/* Generate Button */}
            <motion.button
              className={styles.generateBtn}
              onClick={handleGenerate}
              disabled={generating || !scriptText.trim()}
              whileHover={{ scale: 1.01 }}
              whileTap={{ scale: 0.99 }}
            >
              {generating ? (
                <><RefreshCw size={18} className={styles.spinIcon} /> Synthesizing... ({progress}%)</>
              ) : (
                <><Wand2 size={18} /> Generate Deepfake Voice</>
              )}
            </motion.button>
          </div>

          {/* ── Right Panel: Output ── */}
          <div className={styles.previewCard}>
            <div className={styles.cardHeader}>
              <Volume2 size={18} className={styles.headerIconAlt} />
              <h3 className={styles.cardTitle}>Generated Audio Output</h3>
            </div>

            {generating ? (
              <div className={styles.generatingState}>
                <div className={styles.waveVisualizer}>
                  {[40, 75, 30, 90, 60, 100, 45, 80, 55, 95, 35, 70].map((h, i) => (
                    <motion.div
                      key={i}
                      className={styles.waveBar}
                      animate={{ height: [15, h, 15] }}
                      transition={{ duration: 0.6, repeat: Infinity, delay: i * 0.05 }}
                    />
                  ))}
                </div>
                <p className={styles.genText}>Synthesizing voice for <strong>{activeSpeaker.name}</strong>...</p>
                <div className={styles.genProgressTrack}>
                  <motion.div
                    className={styles.genProgressFill}
                    style={{ width: `${progress}%` }}
                    transition={{ duration: 0.2 }}
                  />
                </div>
              </div>

            ) : generated ? (
              <motion.div className={styles.outputState} initial={{ opacity: 0, scale: 0.95 }} animate={{ opacity: 1, scale: 1 }}>

                {/* Player */}
                <div className={styles.audioPlayerBox}>
                  <button className={styles.playBtn} onClick={() => setPlaying(!playing)}>
                    {playing ? <Pause size={20} /> : <Play size={20} className={styles.playIconOffset} />}
                  </button>
                  <div className={styles.playerMeta}>
                    <div className={styles.audioTitle}>
                      <span className={styles.tagBadge}>DEEPFAKE AUDIO</span>
                      {activeSpeaker.name} Voice Clone
                    </div>
                    <div className={styles.waveformStatic}>
                      {[30, 60, 45, 90, 75, 40, 85, 95, 50, 70, 40, 80, 60, 30, 90, 50, 75, 45, 85, 35, 65, 90, 40, 70].map((h, idx) => (
                        <span
                          key={idx}
                          className={styles.staticBar}
                          style={{
                            height: `${h}%`,
                            backgroundColor: playing && idx % 3 === 0 ? '#00f5ff' : 'rgba(255,255,255,0.2)'
                          }}
                        />
                      ))}
                    </div>
                  </div>
                  <div className={styles.duration}>0:12</div>
                </div>

                {/* Meta */}
                <div className={styles.metaGrid}>
                  <div className={styles.metaCard}>
                    <div className={styles.metaKey}>Speaker</div>
                    <div className={styles.metaVal}>{activeSpeaker.name}</div>
                  </div>
                  <div className={styles.metaCard}>
                    <div className={styles.metaKey}>Language</div>
                    <div className={styles.metaVal}>{lang === 'ur' ? 'Urdu' : 'Pashto'}</div>
                  </div>
                  <div className={styles.metaCard}>
                    <div className={styles.metaKey}>Format</div>
                    <div className={styles.metaVal}>WAV 16kHz Mono</div>
                  </div>
                  <div className={styles.metaCard}>
                    <div className={styles.metaKey}>Script</div>
                    <div className={styles.metaVal} style={{ fontSize: '11px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{scriptText}</div>
                  </div>
                </div>

                {/* Send to Detection */}
                <div className={styles.pipelineBox}>
                  <div className={styles.pipelineHeader}>
                    <ShieldAlert size={18} color="#00f5ff" />
                    <h4>Test This Voice for Fakeness</h4>
                  </div>
                  <p className={styles.pipelineDesc}>
                    Send this generated voice to the Deepfake Detection engine for forensic analysis.
                  </p>
                  <motion.button
                    className={styles.pipelineBtn}
                    onClick={handleSendToDetect}
                    whileHover={{ scale: 1.02 }}
                    whileTap={{ scale: 0.98 }}
                  >
                    <span>Analyze Generated Voice in Detection Engine</span>
                    <ArrowRight size={18} />
                  </motion.button>
                </div>
              </motion.div>

            ) : (
              <div className={styles.emptyState}>
                <div className={styles.emptyIcon} style={{ fontSize: '48px', opacity: 0.3 }}>
                  <Wand2 size={48} strokeWidth={1} />
                </div>
                <h4 className={styles.emptyTitle}>No Voice Generated Yet</h4>
                <p className={styles.emptySub}>
                  Select a language, choose a speaker, enter your text, then click <strong>Generate Deepfake Voice</strong>.
                </p>
              </div>
            )}
          </div>

        </div>
      </div>
    </section>
  )
}
