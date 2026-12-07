export const VERDICT_LABELS = {
  FAKE: 'Deepfake detected',
  PARTIAL: 'Partially fake: some segments flagged',
  UNCERTAIN: 'Uncertain',
  REAL: 'Authentic',
}

export const VERDICT_COLORS = {
  FAKE: '#ff4d6d',
  PARTIAL: '#ff8a4d',
  UNCERTAIN: '#ffd60a',
  REAL: '#00e676',
}

export const BAND_COLORS = { high: '#ff4d6d', mid: '#ffd60a', low: '#00e676' }
export const BAND_LABELS = { low: 'authentic range', mid: 'uncertain range', high: 'fake range' }

export function formatTime(seconds) {
  const m = Math.floor(seconds / 60)
  const s = Math.floor(seconds % 60)
  return `${m}:${String(s).padStart(2, '0')}`
}