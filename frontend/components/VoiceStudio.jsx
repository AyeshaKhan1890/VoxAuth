'use client'
import { useEffect, useId, useMemo, useRef, useState } from 'react'
import { motion } from 'framer-motion'
import { ArrowRight, Download, Pause, Play, RefreshCw, ShieldAlert, Volume2, Wand2, User, Mic, Headphones, Radio } from 'lucide-react'
import styles from './VoiceStudio.module.css'
import { generateSpeech, getHealth, getSpeakers } from '../lib/api'
import { formatTime } from '../lib/verdicts'

const LANGUAGES = [
  { code: 'ur', label: 'Urdu', available: true },
  { code: 'ps', label: 'Pashto', available: false },
]

const MODEL_FAMILIES = [
  {
    id: 'vits',
    title: 'MMS-VITS',
    desc: '3 Speakers',
  },
  {
    id: 'tacotron',
    title: 'Tacotron',
    desc: '1 speaker',
  },
]

const SAMPLE_PRESETS = [
  { label: 'Office meeting', text: 'میں کل کراچی کے دفتر میں آپ سے ملوں گا اور ادائیگی منتقل کر دوں گا۔' },
  { label: 'Weather', text: 'آج موسم بہت خوشگوار ہے اور ہلکی ہوا چل رہی ہے۔' },
  { label: 'Greeting', text: 'السلام علیکم، میرا نام احمد ہے اور میں لاہور سے بات کر رہا ہوں۔' },
]

const ARABIC_SCRIPT_RE = /[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]/

function validateUrduInput(text, maxChars) {
  const trimmed = text.trim()
  if (!trimmed) return 'Please enter Urdu text to synthesize.'
  if (trimmed.length > maxChars) return `Text is too long (${trimmed.length} characters). Maximum is ${maxChars}.`
  if (!ARABIC_SCRIPT_RE.test(trimmed)) return 'Please enter Urdu text written in Urdu (Arabic) script.'
  return ''
}

function formatSampleRate(sr) {
  if (!sr) return 'WAV Mono'
  const khz = sr === 22050 ? '22.05kHz' : `${(sr / 1000).toFixed(sr % 1000 === 0 ? 0 : 2)}kHz`
  return `WAV ${khz} Mono`
}

const SPEAKER_INFO = {
  sp1_male: { name: 'Jameel', sub: 'Speaker 1 | Male', Icon: User },
  sp2_female: { name: 'Shabana Begum', sub: 'Speaker 2 | Female', Icon: User },
  sp3_male: { name: 'Jamshed', sub: 'Speaker 3 | Male', Icon: User },
  tacotron: { name: 'Niaz', sub: 'Speaker 4 | Male', Icon: User },
}

export default function VoiceStudio({ onSendToDetection }) {
  const textInputId = useId()
  const textErrorId = useId()
  const audioRef = useRef(null)
  const outputUrlRef = useRef(null)

  const [lang, setLang] = useState('ur')
  const [server, setServer] = useState({ online: null, generatorLoaded: false })  
  const [speakers, setSpeakers] = useState([])
  const [maxChars, setMaxChars] = useState(300)
  const [loadingSpeakers, setLoadingSpeakers] = useState(true)

  const [selectedModel, setSelectedModel] = useState('vits')
  const [selectedSpeaker, setSelectedSpeaker] = useState('')
  const [scriptText, setScriptText] = useState(SAMPLE_PRESETS[0].text)
  const [touchedText, setTouchedText] = useState(false)
  const [submitted, setSubmitted] = useState(false)
  const [error, setError] = useState('')

  const [generating, setGenerating] = useState(false)
  const [output, setOutput] = useState(null)
  const [playing, setPlaying] = useState(false)
  const [duration, setDuration] = useState(0)
  const [currentTime, setCurrentTime] = useState(0)

  const applySpeakersResponse = (data) => {
    setSpeakers(data.speakers)
    setMaxChars(data.maxChars)
    const firstAvail = data.speakers.find((s) => s.available) || data.speakers[0]
    if (!firstAvail) return
    setSelectedModel((prev) => {
      const hasPrevModel = data.speakers.some((s) => s.model === prev && s.available)
      return hasPrevModel ? prev : firstAvail.model
    })
    setSelectedSpeaker((prev) => {
      const stillValid = data.speakers.some((s) => s.id === prev && s.available)
      return stillValid ? prev : firstAvail.id
    })
  }

  const loadStudioState = async () => {
    setLoadingSpeakers(true)
    const health = await getHealth()
    setServer(health)
    if (!health.online) {
      setSpeakers([])
      setLoadingSpeakers(false)
      return
    }
    try {
      applySpeakersResponse(await getSpeakers())
    } catch {
      setSpeakers([])
    } finally {
      setLoadingSpeakers(false)
    }
  }

  useEffect(() => {
    let alive = true
    const init = async () => {
      const health = await getHealth()
      if (!alive) return
      setServer(health)
      if (!health.online) {
        setSpeakers([])
        setLoadingSpeakers(false)
        return
      }
      try {
        const data = await getSpeakers()
        if (alive) applySpeakersResponse(data)
      } catch {
        if (alive) setSpeakers([])
      } finally {
        if (alive) setLoadingSpeakers(false)
      }
    }
    init()
    return () => {
      alive = false
      if (outputUrlRef.current) URL.revokeObjectURL(outputUrlRef.current)
    }
  }, [])

  const modelSpeakers = useMemo(
    () => speakers.filter((s) => s.model === selectedModel),
    [speakers, selectedModel],
  )

  const activeSpeaker = useMemo(
    () => speakers.find((s) => s.id === selectedSpeaker) || modelSpeakers[0] || null,
    [speakers, selectedSpeaker, modelSpeakers],
  )

  const handleModelChange = (modelId) => {
    setSelectedModel(modelId)
    setError('')
    const matching = speakers.filter((s) => s.model === modelId)
    const next = matching.find((s) => s.available) || matching[0]
    if (next) setSelectedSpeaker(next.id)
  }

  const clientTextError = (touchedText || submitted) ? validateUrduInput(scriptText, maxChars) : ''

  const handleGenerate = async (e) => {
    e.preventDefault()
    setSubmitted(true)
    setError('')

    const validationMsg = validateUrduInput(scriptText, maxChars)
    if (validationMsg) {
      document.getElementById(textInputId)?.focus()
      return
    }
    if (!activeSpeaker || !activeSpeaker.available) {
      setError('Selected voice model is unavailable. Ensure the backend is running and models are downloaded.')
      return
    }

    setGenerating(true)
    setPlaying(false)
    try {
      const res = await generateSpeech({
        text: scriptText,
        speaker: activeSpeaker.id,
        language: lang,
      })

      if (outputUrlRef.current) URL.revokeObjectURL(outputUrlRef.current)
      outputUrlRef.current = res.url

      setDuration(0)
      setCurrentTime(0)
      setOutput({
        url: res.url,
        file: res.file,
        filename: res.filename,
        speakerId: activeSpeaker.id,
        speakerLabel: activeSpeaker.label,
        model: activeSpeaker.model,
        modelLabel: activeSpeaker.model_label,
        sampleRate: res.sampleRate || activeSpeaker.sample_rate,
        script: scriptText.trim(),
      })
    } catch (err) {
      setError(err.message || 'Speech synthesis failed.')
      loadStudioState()
    } finally {
      setGenerating(false)
    }
  }

  const togglePlayback = async () => {
    const el = audioRef.current
    if (!el) return
    if (el.paused) {
      try {
        await el.play()
        setPlaying(true)
      } catch {
        setPlaying(false)
      }
    } else {
      el.pause()
      setPlaying(false)
    }
  }

  const handleSendToDetect = () => {
    if (!output || !onSendToDetection) return
    onSendToDetection({
      file: output.file,
      voiceName: output.speakerLabel,
      modelLabel: output.modelLabel,
      script: output.script,
    })
  }

  const progressRatio = duration > 0 ? Math.min(1, currentTime / duration) : 0
  const barHeights = [30, 60, 45, 90, 75, 40, 85, 95, 50, 70, 40, 80, 60, 30, 90, 50, 75, 45, 85, 35, 65, 90, 40, 70]

  return (
    <section id="voice-studio" className={styles.section}>
      <div className="section-header">
        <div className="section-badge">DEEPFAKE GENERATOR</div>
        <h2 className="section-title">Deepfake Voice Generator</h2>
        <p className="section-desc">
          Choose between 2 generation models and 4 speakers, and enter Urdu text.
        </p>
      </div>

      <div className={styles.container}>
        <div className={styles.grid}>
          {/* Left Panel: Controls */}
          <form className={styles.controlsCard} onSubmit={handleGenerate} noValidate>
            <div className={styles.cardHeader}>
              <Wand2 size={18} className={styles.headerIcon} aria-hidden="true" />
              <h3 className={styles.cardTitle}>Voice Configuration</h3>
            </div>

            {/* Step 1: Language */}
            <div className={styles.formGroup}>
              <span className={styles.label}>1. Select Language</span>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
                {LANGUAGES.map((l) => (
                  <button
                    key={l.code}
                    type="button"
                    disabled={!l.available}
                    aria-pressed={lang === l.code}
                    className={`${styles.voiceBtn} ${lang === l.code ? styles.voiceActive : ''}`}
                    style={{
                      flexDirection: 'column',
                      gap: '4px',
                      padding: '14px 12px',
                      textAlign: 'center',
                      ...(l.available ? {} : { opacity: 0.5, cursor: 'not-allowed' }),
                    }}
                    onClick={() => l.available && setLang(l.code)}
                  >
                    <span style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8, fontWeight: 700, fontSize: '15px' }}>
                      {l.available && (
                        <motion.span
                          style={{ width: 5, height: 5, borderRadius: '50%', background: server.generatorLoaded ? '#138b45' : '#999' }}
                          animate={{
                            boxShadow: server.generatorLoaded
                              ? ['0 0 2px 0px #138b45', '0 0 5px 2px #138b45', '0 0 2px 0px #138b45']
                              : '0 0 0 0 transparent',
                          }}
                          transition={server.generatorLoaded ? { duration: 1.6, repeat: Infinity } : { duration: 0 }}
                        />
                      )}
                      {l.label}{l.available ? '' : ' (soon)'}
                    </span>
                  </button>
                ))}
              </div>
            </div>

            {/* Step 2: Model Architecture */}
            <div className={styles.formGroup}>
              <span className={styles.label}>2. Choose TTS Model</span>
              <div className={styles.modelList}>
                {MODEL_FAMILIES.map((m) => {
                  const active = selectedModel === m.id
                  return (
                    <button
                      key={m.id}
                      type="button"
                      aria-pressed={active}
                      className={`${styles.modelBtn} ${active ? styles.modelActive : ''}`}
                      onClick={() => handleModelChange(m.id)}
                    >
                      <span className={styles.modelRadio} aria-hidden="true">
                        {active && <span className={styles.radioDot} />}
                      </span>
                      <div style={{ flex: 1 }}>
                        <div className={styles.modelTitle}>
                          <span>{m.title}</span>
                        </div>
                        <div className={styles.modelDesc} style={{ color: 'var(--color-primary)' }}>{m.desc}</div>
                      </div>
                    </button>
                  )
                })}
              </div>
            </div>

            {/* Step 3: Speaker Selection */}
            <div className={styles.formGroup}>
              <span className={styles.label}>3. Choose Speaker</span>
              {loadingSpeakers ? (
                <p style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', margin: 0 }}>
                  Loading available speakers from backend...
                </p>
              ) : modelSpeakers.length === 0 ? (
                <p style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', margin: 0 }}>
                  No speakers loaded for this model. Start the FastAPI backend to load VITS and Tacotron 2 checkpoints.
                </p>
              ) : (
                <div className={styles.voiceGrid}>
                  {modelSpeakers.map((spk) => {
                    const isSelected = activeSpeaker?.id === spk.id
                    return (
                      <button
                        key={spk.id}
                        type="button"
                        disabled={!spk.available}
                        aria-pressed={isSelected}
                        className={`${styles.voiceBtn} ${isSelected ? styles.voiceActive : ''}`}
                        style={{
                          alignItems: 'flex-start',
                          gap: '10px',
                          padding: '12px 14px',
                          ...(spk.available ? {} : { opacity: 0.5, cursor: 'not-allowed' }),
                        }}
                        onClick={() => { setSelectedSpeaker(spk.id); setError('') }}
                      >
                        <div className={styles.voiceAvatar}  style={{ background: 'var(--color-primary)', color: '#fff' }}>
                          {(() => {
                            const Icon = SPEAKER_INFO[spk.id]?.Icon || User
                            return <Icon size={18} aria-hidden="true" />
                          })()}
                        </div>
                        <div className={styles.voiceMeta}>
                          <div className={styles.voiceName}>{SPEAKER_INFO[spk.id]?.name || spk.label}</div>
                          <div className={styles.voiceLang}>{SPEAKER_INFO[spk.id]?.sub}</div>
                        </div>
                      </button>
                    )
                  })}
                </div>
              )}
            </div>

            {/* Step 4: Text Input */}
            <div className={styles.formGroup}>
              <div className={styles.scriptHeader}>
                <label htmlFor={textInputId} className={styles.label}>4. Enter Urdu Text to Synthesize</label>
                <div className={styles.scriptPresets}>
                  {SAMPLE_PRESETS.map((preset) => (
                    <button
                      key={preset.label}
                      type="button"
                      className={styles.presetChip}
                      onClick={() => { setScriptText(preset.text); setError('') }}
                    >
                      {preset.label}
                    </button>
                  ))}
                </div>
              </div>
              <textarea
                id={textInputId}
                name="text"
                className={styles.scriptInput}
                rows={4}
                dir="rtl"
                lang="ur"
                required
                maxLength={maxChars}
                value={scriptText}
                aria-describedby={clientTextError ? textErrorId : undefined}
                aria-invalid={Boolean(clientTextError)}
                onChange={(e) => { setScriptText(e.target.value); if (error) setError('') }}
                onBlur={() => setTouchedText(true)}
                placeholder="اردو میں متن یہاں لکھیں..."
              />
              <div style={{ display: 'flex', justifyContent: 'flex-end', fontSize: '12px', color: 'var(--text-secondary)' }}>
                <span>{scriptText.trim().length} / {maxChars} characters</span>
              </div>
              {clientTextError && (
                <div id={textErrorId} role="alert" style={{ fontSize: '12px', color: '#ff4d6d' }}>
                  {clientTextError}
                </div>
              )}
            </div>

            {/* Generate Button */}
            <motion.button
              type="submit"
              className={styles.generateBtn}
              disabled={generating}
              whileHover={{ scale: 1.01 }}
              whileTap={{ scale: 0.99 }}
            >
              {generating ? (
                <><RefreshCw size={18} className={styles.spinIcon} aria-hidden="true" /> Synthesizing with {activeSpeaker?.model_label || 'TTS'}...</>
              ) : (
                <><Wand2 size={18} aria-hidden="true" /> Generate Deepfake Voice</>
              )}
            </motion.button>

            {error && (
              <p role="alert" style={{ color: '#ff4d6d', fontSize: 13, margin: 0 }}>
                {error}
              </p>
            )}
          </form>

          {/* Right Panel: Output */}
          <div className={styles.previewCard}>
            <div className={styles.cardHeader}>
              <Volume2 size={18} className={styles.headerIconAlt} aria-hidden="true" />
              <h3 className={styles.cardTitle}>Generated Audio Output</h3>
            </div>

            {generating ? (
              <div className={styles.generatingState} role="status" aria-live="polite">
                <div className={styles.waveVisualizer} aria-hidden="true">
                  {[40, 75, 30, 90, 60, 100, 45, 80, 55, 95, 35, 70].map((h, i) => (
                    <motion.div
                      key={i}
                      className={styles.waveBar}
                      animate={{ height: [15, h, 15] }}
                      transition={{ duration: 0.6, repeat: Infinity, delay: i * 0.05 }}
                    />
                  ))}
                </div>
                <p className={styles.genText}>
                  Synthesizing <strong>{activeSpeaker?.label}</strong> ({activeSpeaker?.model_label})...
                </p>
              </div>
            ) : output ? (
              <motion.div className={styles.outputState} initial={{ opacity: 0, scale: 0.95 }} animate={{ opacity: 1, scale: 1 }}>
                <audio
                  ref={audioRef}
                  src={output.url}
                  onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || 0)}
                  onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime || 0)}
                  onEnded={() => setPlaying(false)}
                  onPause={() => setPlaying(false)}
                  onPlay={() => setPlaying(true)}
                />

                {/* Custom Player */}
                <div className={styles.audioPlayerBox}>
                  <button
                    type="button"
                    className={styles.playBtn}
                    onClick={togglePlayback}
                    aria-label={playing ? 'Pause generated audio' : 'Play generated audio'}
                  >
                    {playing ? <Pause size={20} /> : <Play size={20} className={styles.playIconOffset} />}
                  </button>
                  <div className={styles.playerMeta}>
                    <div className={styles.audioTitle}>
                      <span className={styles.tagBadge}>{output.modelLabel.toUpperCase()}</span>
                      {output.speakerLabel}
                    </div>
                    <div className={styles.waveformStatic} aria-hidden="true">
                      {barHeights.map((h, idx) => {
                        const barPos = (idx + 1) / barHeights.length
                        const activeBar = barPos <= progressRatio
                        return (
                          <span
                            key={idx}
                            className={styles.staticBar}
                            style={{
                              height: `${h}%`,
                              backgroundColor: activeBar ? '#00f5ff' : 'rgba(255,255,255,0.2)',
                            }}
                          />
                        )
                      })}
                    </div>
                  </div>
                  <div className={styles.duration}>
                    {playing || currentTime > 0 ? `${formatTime(currentTime)} / ` : ''}
                    {duration > 0 ? formatTime(duration) : '--:--'}
                  </div>
                </div>

                {/* Native Audio Scrubbing + Download */}
                <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
                  <audio controls src={output.url} style={{ flex: 1, minWidth: 200, height: 36 }} />
                  <a
                    href={output.url}
                    download={output.filename}
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 6,
                      padding: '8px 14px',
                      borderRadius: 8,
                      background: 'rgba(255,255,255,0.08)',
                      color: 'var(--text-primary)',
                      border: '1px solid var(--border)',
                      fontSize: 13,
                      fontWeight: 600,
                      textDecoration: 'none',
                    }}
                  >
                    <Download size={15} aria-hidden="true" /> Download WAV
                  </a>
                </div>

                {/* Metadata */}
                <div className={styles.metaGrid}>
                  <div className={styles.metaCard}>
                    <div className={styles.metaKey}>Speaker</div>
                    <div className={styles.metaVal}>{output.speakerLabel}</div>
                  </div>
                  <div className={styles.metaCard}>
                    <div className={styles.metaKey}>Model</div>
                    <div className={styles.metaVal}>{output.model === 'tacotron' ? 'Tacotron 2' : 'MMS-VITS'}</div>
                  </div>
                  <div className={styles.metaCard}>
                    <div className={styles.metaKey}>Format</div>
                    <div className={styles.metaVal}>{formatSampleRate(output.sampleRate)}</div>
                  </div>
                  <div className={styles.metaCard}>
                    <div className={styles.metaKey}>Script</div>
                    <div
                      className={styles.metaVal}
                      dir="rtl"
                      style={{ fontSize: '11px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}
                    >
                      {output.script}
                    </div>
                  </div>
                </div>

                {/* Send to Detection */}
                <div className={styles.pipelineBox}>
                  <div className={styles.pipelineHeader}>
                    <ShieldAlert size={18} color="#00f5ff" aria-hidden="true" />
                    <h4>Test This Voice for Fakeness</h4>
                  </div>
                  <p className={styles.pipelineDesc}>
                    Send this generated WAV clip directly to the AASIST-L Deepfake Detection engine for window-by-window forensic analysis.
                  </p>
                  <motion.button
                    type="button"
                    className={styles.pipelineBtn}
                    onClick={handleSendToDetect}
                    whileHover={{ scale: 1.02 }}
                    whileTap={{ scale: 0.98 }}
                  >
                    <span>Analyze Generated Voice in Detection Engine</span>
                    <ArrowRight size={18} aria-hidden="true" />
                  </motion.button>
                </div>
              </motion.div>
            ) : (
              <div className={styles.emptyState}>
                <div className={styles.emptyIcon} style={{ fontSize: '48px', color: 'var(--color-primary)' }}>
                  <Wand2 size={48} strokeWidth={1} aria-hidden="true" />
                </div>
                <h4 className={styles.emptyTitle} style={{ color: 'var(--color-primary)' }}>No Voice Generated Yet</h4>
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  )
}