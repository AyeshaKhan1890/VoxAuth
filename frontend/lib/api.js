const API = process.env.NEXT_PUBLIC_API_URL || 'http://127.0.0.1:8000'

export async function detectAudio(file, language = 'ur') {
  const body = new FormData()
  body.append('file', file)
  body.append('language', language)

  let res
  try {
    res = await fetch(`${API}/api/detect`, { method: 'POST', body })
  } catch {
    throw new Error('Cannot reach the VoxAuth server. Is the backend running?')
  }

  let data = null
  try { data = await res.json() } catch {}
  if (!res.ok) throw new Error(data?.detail || `Server error (${res.status})`)
  return data
}

export async function getHealth() {
  try {
    const res = await fetch(`${API}/health`)
    if (!res.ok) return { online: false }
    const d = await res.json()
    return {
      online: true,
      modelsLoaded: Boolean(d.models_loaded),
      generatorLoaded: Boolean(d.generator_loaded),
      languages: Array.isArray(d.languages) ? d.languages : ['ur'],
    }
  } catch {
    return { online: false }
  }
}

export async function getSpeakers() {
  let res
  try {
    res = await fetch(`${API}/api/speakers`)
  } catch {
    throw new Error('Cannot reach the VoxAuth server. Is the backend running?')
  }
  let data = null
  try { data = await res.json() } catch {}
  if (!res.ok) throw new Error(data?.detail || `Server error (${res.status})`)
  return {
    speakers: Array.isArray(data?.speakers) ? data.speakers : [],
    maxChars: typeof data?.max_chars === 'number' ? data.max_chars : 300,
    generatorLoaded: Boolean(data?.generator_loaded),
    languages: Array.isArray(data?.languages) ? data.languages : ['ur'],
  }
}

export async function generateSpeech({ text, speaker, language = 'ur' }) {
  let res
  try {
    res = await fetch(`${API}/api/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, speaker, language }),
    })
  } catch {
    throw new Error('Cannot reach the VoxAuth server. Is the backend running?')
  }

  if (!res.ok) {
    let data = null
    try { data = await res.json() } catch {}
    throw new Error(data?.detail || `Synthesis failed (${res.status})`)
  }

  const blob = await res.blob()
  const filename = `voxauth_${speaker}.wav`
  const file = new File([blob], filename, { type: 'audio/wav' })
  const url = URL.createObjectURL(blob)
  const headerSr = Number(res.headers.get('X-Sample-Rate'))
  return {
    blob,
    file,
    url,
    filename,
    model: res.headers.get('X-Model') || '',
    sampleRate: Number.isFinite(headerSr) && headerSr > 0 ? headerSr : null,
  }
}
