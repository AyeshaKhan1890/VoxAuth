import { VERDICT_LABELS, formatTime } from './verdicts'

const ascii = (s) => String(s ?? '').replace(/[^\x20-\x7E]/g, '?')
const baseName = (name) =>
  ascii(name).replace(/\.[^.]+$/, '').replace(/[^A-Za-z0-9_-]+/g, '_').slice(0, 40) || 'audio'

function saveBlob(blob, filename) {
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function downloadWindowsCsv(d) {
  const rows = ['window,start_s,end_s,fake_score,band']
  d.windows.forEach((w, i) => rows.push(`${i + 1},${w.start},${w.end},${w.p_fake},${w.band}`))
  saveBlob(
    new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8' }),
    `voxauth_${baseName(d.fileName)}_windows.csv`,
  )
}

const BAND_COLORS = { high: [185, 28, 28], mid: [161, 98, 7], low: [21, 128, 61] }
const BAND_TEXT = { high: 'fake range', mid: 'uncertain', low: 'authentic range' }

export async function downloadPdfReport(d, { language = 'Urdu' } = {}) {
  const { jsPDF } = await import('jspdf')
  const doc = new jsPDF({ unit: 'mm', format: 'a4' })
  const W = 210
  const M = 16
  let y = M

  const ensure = (h) => {
    if (y + h > 282) {
      doc.addPage()
      y = M
    }
  }
  const text = (t, { size = 11, bold = false, color = [30, 30, 30], gap = 2 } = {}) => {
    doc.setFont('helvetica', bold ? 'bold' : 'normal')
    doc.setFontSize(size)
    doc.setTextColor(...color)
    const parts = doc.splitTextToSize(ascii(t), W - 2 * M)
    const h = parts.length * size * 0.42
    ensure(h + gap)
    doc.text(parts, M, y)
    y += h + gap
  }

  text('VoxAuth Audio Forensic Report', { size: 20, bold: true, gap: 3 })
  text(`Generated: ${new Date().toLocaleString('en-GB')}`, { size: 9, color: [110, 110, 110], gap: 6 })

  text('Audio', { size: 13, bold: true, gap: 2 })
  text(`File: ${d.fileName}`)
  text(`Language selected: ${language}`)
  text(
    `Clip length: ${formatTime(d.durationSeconds)}` +
      (d.truncated ? ` (only the first ${formatTime(d.analysedSeconds)} analysed)` : ''),
    { gap: 6 },
  )

  text('Result', { size: 13, bold: true, gap: 2 })
  text(VERDICT_LABELS[d.verdict] || d.verdict, { size: 16, bold: true, gap: 2 })
  text(`Average fake score: ${d.detectedScore}%`)
  text(`Highest window score: ${d.maxScore}%`)
  text(`Windows flagged as fake: ${d.fakeShare}%`)
  text(`Confidence level: ${d.confidenceLevel}`, { gap: 6 })

  text('Flagged segments', { size: 13, bold: true, gap: 2 })
  if (d.fakeSegments?.length) {
    d.fakeSegments.forEach((s) => text(`${formatTime(s.start)} - ${formatTime(s.end)}`))
  } else {
    text('None')
  }
  y += 4

  text('Window scores', { size: 13, bold: true, gap: 3 })
  const header = () => {
    ensure(8)
    doc.setFont('helvetica', 'bold')
    doc.setFontSize(10)
    doc.setTextColor(30, 30, 30)
    doc.text('#', M, y)
    doc.text('Time', M + 14, y)
    doc.text('Fake score', M + 60, y)
    doc.text('Range', M + 95, y)
    y += 6
  }
  header()
  doc.setFont('helvetica', 'normal')
  d.windows.forEach((w, i) => {
    if (y + 6 > 282) {
      doc.addPage()
      y = M
      header()
    }
    doc.setFont('helvetica', 'normal')
    doc.setFontSize(10)
    doc.setTextColor(30, 30, 30)
    doc.text(String(i + 1), M, y)
    doc.text(`${formatTime(w.start)} - ${formatTime(w.end)}`, M + 14, y)
    doc.text(`${(w.p_fake * 100).toFixed(1)}%`, M + 60, y)
    doc.setTextColor(...(BAND_COLORS[w.band] || [30, 30, 30]))
    doc.text(BAND_TEXT[w.band] || w.band, M + 95, y)
    y += 6
  })
  y += 4

  text('Method', { size: 13, bold: true, gap: 2 })
  text(
    `Model: AASIST-L. The clip is split into ${d.windowSeconds}-second windows, moving every ${d.hopSeconds} seconds. ` +
      `Each window gets a probability of being synthetic. Scores of 40% or lower count as authentic, ` +
      `60% or higher as fake, in between as uncertain. Rules version: ${d.configVersion}.`,
    { size: 10, gap: 4 },
  )
  text(
    'This is an automated screening result. It has not been validated against independent test data and ' +
      'must not be used as the sole basis for any decision.',
    { size: 10, color: [120, 60, 20] },
  )

  doc.save(`voxauth_${baseName(d.fileName)}_report.pdf`)
}