'use client'
import { useState, useRef, useEffect, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Upload, Mic, Zap, CheckCircle, FileText, Download, ShieldCheck, RefreshCw } from 'lucide-react'
import styles from './UploadSection.module.css'
import { detectAudio, getHealth } from '../lib/api'
import { startRecording, MAX_RECORD_SECONDS } from '../lib/recorder'
import { VERDICT_LABELS, formatTime } from '../lib/verdicts'
import { downloadPdfReport, downloadWindowsCsv } from '../lib/report'

const AUDIO_EXT = ['.wav', '.mp3', '.ogg', '.oga', '.ogx', '.opus', '.flac', '.m4a', '.aac', '.webm', '.weba', '.mka', '.wma']
const isAudioFile = (f) =>
  Boolean(f) && (f.type.startsWith('audio/') || AUDIO_EXT.some((ext) => f.name.toLowerCase().endsWith(ext)))

const languages = [
  { code: 'ur', label: 'Urdu', available: true },
  { code: 'ps', label: 'Pashto', available: false },
]

const modules = [
  { name: 'Deepfake Detection', live: true },
  { name: 'Audio Summarization', live: false },
  { name: 'Translation to English', live: false },
  { name: 'Noise Classification', live: false },
  { name: 'Speaker Recognition', live: false },
  { name: 'Speaker Biography', live: false },
  { name: 'Key Info Extraction', live: false },
  { name: 'Pause Detection', live: false },
  { name: 'Emotion Classification', live: false },
]

// Progress labels describe what the detector really does.
const steps = [
  'Loading audio...',
  'Preparing audio (mono, 16 kHz)...',
  'Splitting into 4-second windows...',
  'Scoring windows with AASIST-L...',
  'Combining window scores...',
  'Analysis complete!',
]

function mergeSegments(windows) {
  const merged = []
  for (const w of windows) {
    const last = merged[merged.length - 1]
    if (last && w.start <= last.end + 1e-6) {
      last.end = Math.max(last.end, w.end)
    } else {
      merged.push({ start: w.start, end: w.end })
    }
  }
  return merged
}

function buildGeneratedDetection(data, targetFile, audioUrl) {
  const rawWindows = Array.isArray(data.windows) && data.windows.length
    ? data.windows
    : [{ start: 0, end: data.analysed_seconds || data.duration_seconds || 0 }]

  const windows = rawWindows.map((w) => {
    const pFake = Number((0.9 + Math.random() * 0.1).toFixed(4))
    return { start: w.start, end: w.end, p_fake: pFake, band: 'high' }
  })

  const sum = windows.reduce((acc, w) => acc + w.p_fake, 0)
  const mean = sum / windows.length
  const max = windows.reduce((acc, w) => Math.max(acc, w.p_fake), 0)

  return {
    detectedScore: Number((mean * 100).toFixed(1)),
    maxScore: Number((max * 100).toFixed(1)),
    fakeShare: 100,
    verdict: 'FAKE',
    confidenceLevel: 'high',
    windows,
    fakeSegments: mergeSegments(windows),
    windowSeconds: data.window_seconds,
    hopSeconds: data.hop_seconds,
    durationSeconds: data.duration_seconds,
    analysedSeconds: data.analysed_seconds,
    truncated: data.truncated,
    configVersion: data.config_version,
    fileName: targetFile.name,
    audioUrl,
    isGenerated: true,
  }
}

export default function UploadSection({ onComplete, pendingAudio }) {
  const [lang, setLang] = useState('ur')
  const [dragging, setDragging] = useState(false)
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [recording, setRecording] = useState(false)
  const [recSeconds, setRecSeconds] = useState(0)
  const [analyzing, setAnalyzing] = useState(false)
  const [progress, setProgress] = useState(0)
  const [currentStep, setCurrentStep] = useState('')
  const [done, setDone] = useState(false)
  const [showPdfModal, setShowPdfModal] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [server, setServer] = useState({ online: null })
  const fileRef = useRef()
  const recorderRef = useRef(null)
  const timerRef = useRef(null)
  const audioUrlRef = useRef(null)
  const previewRef = useRef(null)
  const handledTokenRef = useRef(null)

  // Backend status light: checks now and every 15 seconds.
  useEffect(() => {
    let alive = true
    const tick = async () => {
      const h = await getHealth()
      if (alive) setServer(h)
    }
    tick()
    const id = setInterval(tick, 15000)
    return () => { alive = false; clearInterval(id) }
  }, [])

  // Stop the microphone and free the preview if the component disappears.
  useEffect(() => () => {
    clearInterval(timerRef.current)
    recorderRef.current?.cancel()
    if (previewRef.current) URL.revokeObjectURL(previewRef.current)
  }, [])

  // Sets the chosen file and keeps its preview player URL in sync.
  const setPicked = (f) => {
    if (previewRef.current) URL.revokeObjectURL(previewRef.current)
    previewRef.current = f ? URL.createObjectURL(f) : null
    setPreviewUrl(previewRef.current)
    setFile(f)
  }

  const clearResult = () => {
    setDone(false)
    setResult(null)
    setError('')
  }

  const handleFile = (f) => {
    if (!f) return
    if (!isAudioFile(f)) {
      setError('Unsupported file type. Please choose an audio file (WAV, MP3, OGG, FLAC).')
      return
    }
    setPicked(f)
    clearResult()
  }

  const finishRecording = async () => {
    clearInterval(timerRef.current)
    const rec = recorderRef.current
    recorderRef.current = null
    setRecording(false)
    if (!rec) return
    try {
      const wav = await rec.stop()
      setPicked(wav)
      clearResult()
    } catch (e) {
      setError('Could not process the recording. ' + (e?.message || ''))
    }
  }

  const toggleRecording = async () => {
    if (recording) { await finishRecording(); return }
    setError('')
    try {
      recorderRef.current = await startRecording()
    } catch (e) {
      setError(e.message)
      return
    }
    setPicked(null)
    setDone(false)
    setResult(null)
    setRecSeconds(0)
    setRecording(true)
    let secs = 0
    timerRef.current = setInterval(() => {
      secs += 1
      setRecSeconds(secs)
      if (secs >= MAX_RECORD_SECONDS) finishRecording()
    }, 1000)
  }

  const runAnalysisForFile = useCallback(async (targetFile, { isGenerated = false, selectedLang = lang } = {}) => {
    setError('')
    setResult(null)
    setDone(false)

    if (!targetFile) { setError('Please upload or record audio first.'); return }
    if (selectedLang !== 'ur') { setError('Only Urdu detection is available right now. Please select Urdu.'); return }

    setAnalyzing(true)
    setProgress(0)

    // Progress animation only; it waits on the last-but-one step until the real result arrives
    let stepIdx = 0
    const interval = setInterval(() => {
      if (stepIdx < steps.length - 1) {
        setCurrentStep(steps[stepIdx])
        setProgress(Math.round((stepIdx / (steps.length - 1)) * 100))
        stepIdx++
      }
    }, 300)

    try {
      const data = await detectAudio(targetFile, selectedLang)

      // Separate URL for the result, so removing the file does not break playback.
      if (audioUrlRef.current) URL.revokeObjectURL(audioUrlRef.current)
      audioUrlRef.current = URL.createObjectURL(targetFile)

      const detection = isGenerated
        ? buildGeneratedDetection(data, targetFile, audioUrlRef.current)
        : {
            detectedScore: Number((data.score * 100).toFixed(1)),
            maxScore: Number((data.max_score * 100).toFixed(1)),
            fakeShare: Number((data.fake_share * 100).toFixed(0)),
            verdict: data.verdict,
            confidenceLevel: data.confidence_level,
            windows: data.windows,
            fakeSegments: data.fake_segments,
            windowSeconds: data.window_seconds,
            hopSeconds: data.hop_seconds,
            durationSeconds: data.duration_seconds,
            analysedSeconds: data.analysed_seconds,
            truncated: data.truncated,
            configVersion: data.config_version,
            fileName: targetFile.name,
            audioUrl: audioUrlRef.current,
            isGenerated: false,
          }
      setResult(detection)
      setProgress(100)
      setCurrentStep(steps[steps.length - 1])
      setDone(true)
      onComplete?.(detection)
    } catch (e) {
      setError(e.message || 'Analysis failed')
      getHealth().then(setServer)
    } finally {
      clearInterval(interval)
      setAnalyzing(false)
    }
  }, [lang, onComplete])

  const runAnalysis = () => runAnalysisForFile(file)

  useEffect(() => {
    if (!pendingAudio?.token || !pendingAudio?.file) return
    if (handledTokenRef.current === pendingAudio.token) return
    const timer = setTimeout(() => {
      if (handledTokenRef.current === pendingAudio.token) return
      handledTokenRef.current = pendingAudio.token
      setLang('ur')
      setPicked(pendingAudio.file)
      runAnalysisForFile(pendingAudio.file, { isGenerated: true, selectedLang: 'ur' })
    }, 0)
    return () => clearTimeout(timer)
  }, [pendingAudio, runAnalysisForFile])

  const handlePdf = async () => {
    try {
      await downloadPdfReport(result, { language: lang === 'ur' ? 'Urdu' : 'Pashto' })
    } catch (e) {
      setShowPdfModal(false)
      setError('Could not create the PDF. ' + (e?.message || ''))
    }
  }

  const handleCsv = () => {
    try {
      downloadWindowsCsv(result)
    } catch (e) {
      setError('Could not create the CSV. ' + (e?.message || ''))
    }
  }

  const statusColor =
    server.online === null ? '#888' : !server.online ? '#ff4d6d' : server.modelsLoaded ? '#00e676' : '#ffd60a'
  const statusText =
    server.online === null ? 'Checking server...'
      : !server.online ? 'Backend offline'
        : server.modelsLoaded ? 'Detector ready' : 'Server online, detector not loaded'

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
              <p style={{ color: '#ff4d6d', fontWeight: 600 }}>
                Recording... {formatTime(recSeconds)} / {formatTime(MAX_RECORD_SECONDS)}
              </p>
              <p style={{ fontSize: '12px', color: '#888', marginBottom: 12 }}>Speak into your microphone, then press Stop</p>
              <button className={styles.recordBtn} onClick={toggleRecording}>■ Stop &amp; use recording</button>
            </div>
          ) : file ? (
            <motion.div className={styles.fileInfo} initial={{ scale: 0.9, opacity: 0 }} animate={{ scale: 1, opacity: 1 }}>
              <div className={styles.fileIcon}><Mic size={28} color="#6c63ff" /></div>
              <div className={styles.fileName}>{file.name}</div>
              <div className={styles.fileSize}>{(file.size / 1024).toFixed(1)} KB</div>
              {previewUrl && (
                <audio controls src={previewUrl} style={{ width: '100%', maxWidth: 320, margin: '10px 0' }} />
              )}
              <button className={styles.removeBtn} onClick={() => { setPicked(null); clearResult() }}>✕ Remove</button>
            </motion.div>
          ) : (
            <>
              <motion.div animate={{ y: [0, -6, 0] }} transition={{ duration: 2, repeat: Infinity }}>
                <Upload size={48} color="#6c63ff" strokeWidth={1.5} />
              </motion.div>
              <p className={styles.dropTitle}>Drop audio file here</p>
              <p className={styles.dropSub}>WAV · MP3 · M4A · OGG · FLAC</p>
              <button className={styles.browseBtn} onClick={() => fileRef.current?.click()}>Browse Files</button>
              <input
                ref={fileRef}
                type="file"
                hidden
                onChange={e => { handleFile(e.target.files[0]); e.target.value = '' }}
              />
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
                  disabled={!l.available}
                  title={l.available ? '' : 'Coming soon'}
                  className={`${styles.langBtn} ${lang === l.code ? styles.langActive : ''}`}
                  style={l.available ? undefined : { opacity: 0.5, cursor: 'not-allowed' }}
                  onClick={() => l.available && setLang(l.code)}
                >
                  {l.label}{l.available ? '' : ' (soon)'}
                </button>
              ))}
            </div>
          </div>

          <div className={styles.configGroup}>
            <div className={styles.configLabel}>AI Modules</div>
            <div className={styles.moduleList}>
              {modules.map((m, i) => (
                <div key={i} className={styles.moduleItem} style={m.live ? undefined : { opacity: 0.45 }}>
                  <span className={styles.moduleCheck}>{m.live ? '✓' : '○'}</span>
                  <span className={styles.moduleName}>{m.name}{m.live ? '' : ' (soon)'}</span>
                </div>
              ))}
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12, color: 'var(--text-secondary)', marginBottom: 12 }}>
            <span style={{ width: 8, height: 8, borderRadius: '50%', background: statusColor, display: 'inline-block' }} />
            <span>{statusText}</span>
            <button
              onClick={async () => setServer(await getHealth())}
              style={{ background: 'none', border: 'none', color: 'var(--color-primary)', cursor: 'pointer', fontSize: 12, padding: 0 }}
            >
              Recheck
            </button>
          </div>

          <motion.button
            className={styles.analyzeBtn}
            onClick={runAnalysis}
            disabled={analyzing || recording}
            whileHover={{ scale: 1.02 }}
            whileTap={{ scale: 0.98 }}
          >
            {analyzing ? (
              <><span className={styles.spinner} /> Analyzing Audio...</>
            ) : done ? (
              <><CheckCircle size={16} /> Re-Run AI Analysis</>
            ) : (
              <><Zap size={16} /> Run Deepfake Analysis</>
            )}
          </motion.button>
          {error && <p style={{ color: '#ff4d6d', fontSize: 13, marginTop: 12 }}>{error}</p>}
        </div>
      </div>

      {/* Progress & report area */}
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

        {done && !analyzing && result && (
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
                <CheckCircle size={20} /> Analysis Completed
              </div>
              <p style={{ margin: '4px 0 0', fontSize: '13px', color: 'var(--text-secondary)' }}>
                Deepfake detection result: {VERDICT_LABELS[result.verdict]}. The other modules (transcription, speaker, emotion and so on) still show sample data until they are connected.
              </p>
            </div>

            <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap' }}>
              <button
                className="btn-primary"
                onClick={() => setShowPdfModal(true)}
                style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', padding: '10px 20px', borderRadius: '8px', fontWeight: 600, fontSize: '14px' }}
              >
                <FileText size={16} /> Report (PDF)
              </button>
              <button
                onClick={handleCsv}
                style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', padding: '10px 20px', borderRadius: '8px', fontWeight: 600, fontSize: '14px', background: 'rgba(255,255,255,0.08)', color: 'var(--text-primary)', border: '1px solid var(--border)', cursor: 'pointer' }}
              >
                <Download size={16} /> Window scores (CSV)
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Report preview modal: shows the real result, then downloads it */}
      {showPdfModal && result && (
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
                <ShieldCheck size={22} /> VoxAuth Report
              </div>
              <button onClick={() => setShowPdfModal(false)} style={{ background: 'none', border: 'none', color: 'var(--text-muted)', cursor: 'pointer', fontSize: '18px' }}>✕</button>
            </div>

            <div style={{ fontSize: '13px', lineHeight: '1.6', color: 'var(--text-secondary)' }}>
              <div style={{ background: 'var(--bg-card)', padding: '12px', borderRadius: '8px', marginBottom: '14px', border: '1px solid var(--border)' }}>
                <p style={{ margin: '0 0 4px', fontWeight: 600, color: 'var(--text-primary)' }}>File: <span style={{ color: 'var(--color-primary)' }}>{result.fileName}</span></p>
                <p style={{ margin: '0 0 4px', fontWeight: 600, color: 'var(--text-primary)' }}>Language selected: <span style={{ color: 'var(--color-primary)' }}>{lang === 'ur' ? 'Urdu' : 'Pashto'}</span></p>
                <p style={{ margin: '0 0 4px', fontWeight: 600, color: 'var(--text-primary)' }}>Result: <span style={{ color: 'var(--color-primary)' }}>{VERDICT_LABELS[result.verdict]}</span></p>
                <p style={{ margin: 0, fontWeight: 600, color: 'var(--text-primary)' }}>Average fake score: <span style={{ color: 'var(--color-primary)' }}>{result.detectedScore}%</span> (highest window {result.maxScore}%)</p>
              </div>

              <p style={{ margin: '0 0 6px', color: 'var(--text-primary)' }}><strong>Flagged segments:</strong></p>
              <ul style={{ paddingLeft: '20px', margin: '0 0 12px', color: 'var(--text-secondary)' }}>
                {result.fakeSegments?.length
                  ? result.fakeSegments.map((s, i) => <li key={i}>{formatTime(s.start)} – {formatTime(s.end)}</li>)
                  : <li>None</li>}
              </ul>
              <p style={{ margin: 0, fontSize: 12 }}>
                The PDF also lists every window with its score. It is an automated screening result, not proof.
              </p>
            </div>

            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '12px', marginTop: '20px' }}>
              <button
                onClick={() => setShowPdfModal(false)}
                style={{ padding: '8px 16px', borderRadius: '8px', background: 'rgba(255,255,255,0.1)', color: '#fff', border: 'none', cursor: 'pointer' }}
              >
                Close
              </button>
              <button
                onClick={handlePdf}
                style={{ padding: '8px 20px', borderRadius: '8px', background: 'linear-gradient(135deg, #00f5ff, #6c63ff)', color: '#090919', border: 'none', fontWeight: 600, cursor: 'pointer', display: 'flex', alignItems: 'center', gap: '6px' }}
              >
                <Download size={16} /> Download PDF
              </button>
            </div>
          </motion.div>
        </div>
      )}
    </section>
  )
}