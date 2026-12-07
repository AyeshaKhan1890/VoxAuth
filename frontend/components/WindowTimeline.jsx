'use client'
import { useRef, useState } from 'react'
import { BAND_COLORS, BAND_LABELS, formatTime } from '../lib/verdicts'

export default function WindowTimeline({ windows, fakeSegments, audioUrl }) {
  const audioRef = useRef(null)
  const stopAtRef = useRef(null)
  const programmaticRef = useRef(false)
  const [activeKey, setActiveKey] = useState(null)

  const playRange = (key, start, end) => {
    const a = audioRef.current
    if (!a) return
    if (activeKey === key && !a.paused) { a.pause(); return }
    programmaticRef.current = true
    stopAtRef.current = end
    a.currentTime = start
    setActiveKey(key)
    a.play().catch(() => { setActiveKey(null); stopAtRef.current = null })
  }

  const onTimeUpdate = () => {
    const a = audioRef.current
    if (stopAtRef.current !== null && a.currentTime >= stopAtRef.current) {
      a.pause()
      stopAtRef.current = null
    }
  }

  // Playing with the normal controls plays the whole clip, not just one window.
  const onPlay = () => {
    if (!programmaticRef.current) { stopAtRef.current = null; setActiveKey(null) }
    programmaticRef.current = false
  }

  const onStopped = () => setActiveKey(null)

  if (!audioUrl) {
    return <p style={{ color: 'var(--text-secondary)', fontSize: 13 }}>Audio is not available for playback.</p>
  }

  return (
    <div>
      <audio
        ref={audioRef}
        src={audioUrl}
        controls
        style={{ width: '100%', marginBottom: 12 }}
        onTimeUpdate={onTimeUpdate}
        onPlay={onPlay}
        onPause={onStopped}
        onEnded={onStopped}
      />

      {fakeSegments?.length > 0 && (
        <div style={{ marginBottom: 12 }}>
          <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 6 }}>Flagged segments (click to play)</div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
            {fakeSegments.map((s, i) => {
              const key = `seg-${i}`
              return (
                <button
                  key={key}
                  onClick={() => playRange(key, s.start, s.end)}
                  style={{
                    padding: '6px 12px', borderRadius: 8, cursor: 'pointer', fontSize: 13,
                    border: `1px solid ${BAND_COLORS.high}`, background: activeKey === key ? `${BAND_COLORS.high}55` : 'transparent',
                    color: 'var(--text-primary)',
                  }}
                >
                  {activeKey === key ? '⏸' : '▶'} {formatTime(s.start)} – {formatTime(s.end)}
                </button>
              )
            })}
          </div>
        </div>
      )}

      <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 6 }}>
        Every window with its fake score (click to play that part)
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(92px, 1fr))', gap: 8 }}>
        {windows.map((w, i) => {
          const key = `win-${i}`
          const color = BAND_COLORS[w.band]
          return (
            <button
              key={key}
              onClick={() => playRange(key, w.start, w.end)}
              title={`${formatTime(w.start)} – ${formatTime(w.end)}: ${(w.p_fake * 100).toFixed(1)}% fake (${BAND_LABELS[w.band]})`}
              style={{
                padding: '8px 4px', borderRadius: 8, cursor: 'pointer', textAlign: 'center',
                border: `1px solid ${color}`, background: `${color}${activeKey === key ? '66' : '22'}`,
                color: 'var(--text-primary)',
              }}
            >
              <div style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                {activeKey === key ? '⏸' : '▶'} {formatTime(w.start)}–{formatTime(w.end)}
              </div>
              <div style={{ fontSize: 15, fontWeight: 600 }}>{(w.p_fake * 100).toFixed(0)}%</div>
            </button>
          )
        })}
      </div>
    </div>
  )
}