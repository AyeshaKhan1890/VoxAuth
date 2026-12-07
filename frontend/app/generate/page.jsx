import GenerationPanel from '../../components/GenerationPanel'

export default function GeneratePage() {
  return (
    <main style={{ maxWidth: 760, margin: '40px auto', padding: 16 }}>
      <h1 style={{ color: 'var(--text-primary)' }}>Urdu Speech Generation</h1>
      <p style={{ color: 'var(--text-secondary)' }}>Type Urdu text, pick a voice and generate synthetic speech.</p>
      <GenerationPanel />
    </main>
  )
}