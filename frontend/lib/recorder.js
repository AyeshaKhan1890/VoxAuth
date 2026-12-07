const TARGET_SR = 16000
export const MAX_RECORD_SECONDS = 60

function encodeWav(samples, sr) {
  const buffer = new ArrayBuffer(44 + samples.length * 2)
  const v = new DataView(buffer)
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)) }
  str(0, 'RIFF'); v.setUint32(4, 36 + samples.length * 2, true); str(8, 'WAVE')
  str(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true)
  v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true)
  str(36, 'data'); v.setUint32(40, samples.length * 2, true)
  let o = 44
  for (let i = 0; i < samples.length; i++, o += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]))
    v.setInt16(o, s < 0 ? s * 0x8000 : s * 0x7fff, true)
  }
  return buffer
}

async function blobToWavFile(blob) {
  const buf = await blob.arrayBuffer()
  const AC = window.AudioContext || window.webkitAudioContext
  const ctx = new AC()
  let decoded
  try {
    decoded = await ctx.decodeAudioData(buf)
  } finally {
    ctx.close()
  }
  const frames = Math.max(1, Math.ceil(decoded.duration * TARGET_SR))
  const offline = new OfflineAudioContext(1, frames, TARGET_SR) // mono, 16 kHz
  const src = offline.createBufferSource()
  src.buffer = decoded
  src.connect(offline.destination)
  src.start()
  const rendered = await offline.startRendering()
  const wav = encodeWav(rendered.getChannelData(0), TARGET_SR)
  return new File([wav], `Live_Recording_${Date.now().toString().slice(-6)}.wav`, { type: 'audio/wav' })
}

export async function startRecording() {
  if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
    throw new Error('Recording is not supported here. Use Chrome, Edge or Firefox on localhost or https.')
  }
  let stream
  try {
    // Browser audio "enhancements" are turned off so the signal is not altered.
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    })
  } catch (e) {
    if (e.name === 'NotAllowedError') throw new Error('Microphone permission was denied. Allow it in the browser address bar and try again.')
    if (e.name === 'NotFoundError') throw new Error('No microphone was found.')
    throw new Error('Could not access the microphone.')
  }

  const chunks = []
  const recorder = new MediaRecorder(stream)
  recorder.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data) }
  recorder.start()
  const release = () => stream.getTracks().forEach((t) => t.stop())

  return {
    stop: () => new Promise((resolve, reject) => {
      recorder.onstop = async () => {
        release()
        try { resolve(await blobToWavFile(new Blob(chunks, { type: recorder.mimeType }))) }
        catch (err) { reject(err) }
      }
      recorder.stop()
    }),
    cancel: () => {
      recorder.onstop = null
      if (recorder.state !== 'inactive') recorder.stop()
      release()
    },
  }
}