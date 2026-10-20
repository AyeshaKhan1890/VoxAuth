import './globals.css'

export const metadata = {
  title: 'VoxAuth AI — Audio Biometrics & Deepfake Detection',
  description: 'Advanced AI-based audio biometrics and deepfake detection system supporting Urdu, Pashto, Persian/Dari, and Arabic.',
}

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet" />
      </head>
      <body>{children}</body>
    </html>
  )
}
