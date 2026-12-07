'use client'
import { useEffect, useRef, useState } from 'react'
import { detectAudio, generateSpeech, getSpeakers } from '../lib/api'
import { VERDICT_LABELS, VERDICT_COLORS, formatTime } from '../lib/verdicts'
import WindowTimeline from './WindowTimeline'

export default function GenerationPanel({ onDetected }) {
  const [speakers, setSpeakers] = useState([])
  const [maxChars, setMaxChars] = useState(300)
  const [speaker, setSpeaker] = useState('')
  const [text, setText] = useState('')
  const [listError, setListError] = useState('')
  const [generating, setGenerating] = useState(false)
  const [error, setError] = useState('')
  const [clip, setClip] = useState(null)
  const [checking, setChecking] = useState(false)
  const [detection, setDetection] = useState(null)
  const urlRef = useRef(null)

  useEffect(() => {
    let alive = true
    getSpeakers()
      .then((d) => {
        if (!alive) return
        setSpeakers(d.speakers)
        setMaxChars(d.max_chars)
        const first = d.speakers.find((s) => s.available)
        if (first) setSpeaker(first.id)
        else setListError('No voices are loaded on the server. Check the backend log.')
      })
      .catch((e) => alive && setListError(e.message))
    return () => {
      alive = false
      if (urlRef.current) URL.revokeObjectURL(urlRef.current)
    }
  }, [])

  const generate = async () => {
    setError('')
    setDetection(null)
    if (!text.trim()) { setError('Please type some Urdu text first.'); return }
    setGenerating(true)
    try {
      const blob = await generateSpeech(text, speaker)
      if (urlRef.current) URL.revokeObjectURL(urlRef.current)
      urlRef.current = URL.createObjectURL(blob)
      const label = speakers.find((s) => s.id === speaker)?.label || speaker
      setClip({ blob, url: urlRef.current, speaker, label })
    } catch (e) {
      setError(e.message)
    } finally {
      setGenerating(false)
    }
  }

  const checkWithDetector = async () => {
    if (!clip) return
    setError('')
    setChecking(true)
    try {
      const file = new File([clip.blob], `synthetic_${clip.speaker}.wav`, { type: 'audio/wav' })
      const data = await detectAudio(file, 'ur')
      const result = {
        verdict: data.verdict,
        score: Number((data.score * 100).toFixed(1)),
        max: Number((data.max_score * 100).toFixed(1)),
        windows: data.windows,
        fakeSegments: data.fake_segments,
        duration: data.duration_seconds,
      }
      setDetection(result)
      onDetected?.({
        detectedScore: result.score,
        maxScore: result.max,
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
        fileName: file.name,
        audioUrl: clip.url,
        isGenerated: true,
      })
    } catch (e) {
      setError(e.message)
    } finally {
      setChecking(false)
    }
  }

  const over = text.length > maxChars
  const color = detection ? VERDICT_COLORS[detection.verdict] : undefined

  return (
    <div className="glass-card" style={{ padding: 24 }}>
      <label style={{ display: 'block', fontSize: 13, marginBottom: 6, color: 'var(--text-secondary)' }}>Speaker</label>
      <select
        value={speaker}
        onChange={(e) => setSpeaker(e.target.value)}
        disabled={!speakers.some((s) => s.available)}
        style={{ padding: '8px 12px', borderRadius: 8, marginBottom: 16, minWidth: 220 }}
      >
        {speakers.map((s) => (
          <option key={s.id} value={s.id} disabled={!s.available}>
            {s.label}{s.available ? '' : ' (not loaded)'}
          </option>
        ))}
      </select>

      <label style={{ display: 'block', fontSize: 13, marginBottom: 6, color: 'var(--text-secondary)' }}>
        Urdu text (write numbers as words)
      </label>
      <textarea
        dir="rtl"
        value={text}
        onChange={(e) => setText(e.target.value)}
        rows={4}
        placeholder="یہاں اردو متن لکھیں"
        style={{ width: '100%', padding: 12, borderRadius: 8, fontSize: 20, lineHeight: 1.8, boxSizing: 'border-box' }}
      />
      <div style={{ fontSize: 12, textAlign: 'right', color: over ? '#ff4d6d' : 'var(--text-muted)', marginBottom: 12 }}>
        {text.length} / {maxChars}
      </div>

      <button
        onClick={generate}
        disabled={generating || over || !speaker}
        style={{ padding: '10px 22px', borderRadius: 8, fontWeight: 600, cursor: generating || over || !speaker ? 'not-allowed' : 'pointer' }}
      >
        {generating ? 'Generating...' : 'Generate speech'}
      </button>

      {listError && <p style={{ color: '#ff4d6d', fontSize: 13, marginTop: 12 }}>{listError}</p>}
      {error && <p style={{ color: '#ff4d6d', fontSize: 13, marginTop: 12 }}>{error}</p>}

      {clip && (
        <div style={{ marginTop: 20 }}>
          <div style={{ fontSize: 12, fontWeight: 600, color: '#ffd60a', marginBottom: 6 }}>
            AI-GENERATED AUDIO · {clip.label}
          </div>
          <audio controls src={clip.url} style={{ width: '100%' }} />
          <div style={{ display: 'flex', gap: 12, marginTop: 12, flexWrap: 'wrap' }}>
            <a
              href={clip.url}
              download={`voxauth_synthetic_${clip.speaker}.wav`}
              style={{ padding: '8px 16px', borderRadius: 8, border: '1px solid var(--border)', textDecoration: 'none', color: 'var(--text-primary)' }}
            >
              Download WAV
            </a>
            <button
              onClick={checkWithDetector}
              disabled={checking}
              style={{ padding: '8px 16px', borderRadius: 8, cursor: checking ? 'not-allowed' : 'pointer' }}
            >
              {checking ? 'Checking...' : 'Check with detector'}
            </button>
          </div>
        </div>
      )}

      {detection && (
        <div style={{ marginTop: 20, border: `2px solid ${color}`, borderRadius: 8, padding: 16 }}>
          <div style={{ color, fontWeight: 700, fontSize: 18 }}>{VERDICT_LABELS[detection.verdict]}</div>
          <p style={{ margin: '4px 0 12px', fontSize: 13, color: 'var(--text-secondary)' }}>
            Average fake score {detection.score}% (highest window {detection.max}%) · clip length {formatTime(detection.duration)}.
            This is the detector testing audio you just generated. It is a screening result, not proof.
          </p>
          <WindowTimeline windows={detection.windows} fakeSegments={detection.fakeSegments} audioUrl={clip.url} />
        </div>
      )}

      <p style={{ fontSize: 12, color: 'var(--text-muted)', marginTop: 20, marginBottom: 0 }}>
        Generated audio is synthetic. Do not present it as a real recording, and only use these voices for purposes
        the original speakers agreed to.
      </p>
    </div>
  )
}