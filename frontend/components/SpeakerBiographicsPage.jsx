'use client'
import { useState, useMemo } from 'react'
import { motion } from 'framer-motion'
import { Search, Globe, User, Calendar, MapPin, ShieldCheck, RefreshCw } from 'lucide-react'
import styles from './SpeakerBiographicsPage.module.css'

const initialSpeakers = [
  { id: 'SPK-1092', name: 'Ahmad Khan', lang: 'Urdu', gender: 'Male', age: 38, ageGroup: 'Adult', region: 'Karachi', dialect: 'Standard Urdu', voiceprintScore: 98.4, verified: true },
  { id: 'SPK-1093', name: 'Zainab Bibi', lang: 'Urdu', gender: 'Female', age: 26, ageGroup: 'Young', region: 'Lahore', dialect: 'Punjabi Accented Urdu', voiceprintScore: 96.1, verified: true },
  { id: 'SPK-1094', name: 'Gul Khan', lang: 'Pashto', gender: 'Male', age: 44, ageGroup: 'Adult', region: 'Peshawar', dialect: 'Yousafzai Pashto', voiceprintScore: 97.8, verified: true },
  { id: 'SPK-1095', name: 'Shahid Afridi', lang: 'Pashto', gender: 'Male', age: 52, ageGroup: 'Senior', region: 'Khyber', dialect: 'Southern Pashto', voiceprintScore: 94.2, verified: true },
  { id: 'SPK-1096', name: 'Fatima Noor', lang: 'Urdu', gender: 'Female', age: 29, ageGroup: 'Young', region: 'Islamabad', dialect: 'Formal Urdu', voiceprintScore: 99.1, verified: true },
  { id: 'SPK-1097', name: 'Mirwais Pashtun', lang: 'Pashto', gender: 'Male', age: 24, ageGroup: 'Young', region: 'Quetta', dialect: 'Quetta Pashto', voiceprintScore: 95.6, verified: true },
]

export default function SpeakerBiographicsPage() {
  const [search, setSearch] = useState('')
  const [langFilter, setLangFilter] = useState('All')
  const [genderFilter, setGenderFilter] = useState('All')
  const [ageFilter, setAgeFilter] = useState('All')
  const [regionFilter, setRegionFilter] = useState('All')

  const filteredSpeakers = useMemo(() => {
    return initialSpeakers.filter((spk) => {
      const matchSearch = spk.name.toLowerCase().includes(search.toLowerCase()) || spk.id.toLowerCase().includes(search.toLowerCase())
      const matchLang = langFilter === 'All' || spk.lang === langFilter
      const matchGender = genderFilter === 'All' || spk.gender === genderFilter
      const matchAge = ageFilter === 'All' || spk.ageGroup === ageFilter
      const matchRegion = regionFilter === 'All' || spk.region === regionFilter
      return matchSearch && matchLang && matchGender && matchAge && matchRegion
    })
  }, [search, langFilter, genderFilter, ageFilter, regionFilter])

  const resetFilters = () => {
    setSearch('')
    setLangFilter('All')
    setGenderFilter('All')
    setAgeFilter('All')
    setRegionFilter('All')
  }

  return (
    <section className={styles.section}>
      <div className="section-header">
        <h2 className="section-title">Speaker Biographics Database</h2>
        <p className="section-desc">
          Search and filter speaker profiles from the biometric voice database by language, age group, gender, and region.
        </p>
      </div>

      {/* Filter Control Bar */}
      <div className={styles.filterCard}>
        <div className={styles.searchRow}>
          <div className={styles.searchBox}>
            <Search size={18} className={styles.searchIcon} />
            <input
              type="text"
              placeholder="Search speaker by name or Voiceprint ID..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className={styles.searchInput}
            />
          </div>
          <button onClick={resetFilters} className={styles.resetBtn}>
            <RefreshCw size={14} /> Reset Filters
          </button>
        </div>

        <div className={styles.dropdownGrid}>
          <div className={styles.filterGroup}>
            <label className={styles.filterLabel}>Language</label>
            <select value={langFilter} onChange={(e) => setLangFilter(e.target.value)} className={styles.selectInput}>
              <option value="All">All Languages</option>
              <option value="Urdu">Urdu</option>
              <option value="Pashto">Pashto</option>
            </select>
          </div>

          <div className={styles.filterGroup}>
            <label className={styles.filterLabel}>Gender</label>
            <select value={genderFilter} onChange={(e) => setGenderFilter(e.target.value)} className={styles.selectInput}>
              <option value="All">All Genders</option>
              <option value="Male">Male</option>
              <option value="Female">Female</option>
            </select>
          </div>

          <div className={styles.filterGroup}>
            <label className={styles.filterLabel}>Age Group</label>
            <select value={ageFilter} onChange={(e) => setAgeFilter(e.target.value)} className={styles.selectInput}>
              <option value="All">All Age Groups</option>
              <option value="Young">Young (18 - 30)</option>
              <option value="Adult">Adult (31 - 50)</option>
              <option value="Senior">Senior (51+)</option>
            </select>
          </div>

          <div className={styles.filterGroup}>
            <label className={styles.filterLabel}>Region</label>
            <select value={regionFilter} onChange={(e) => setRegionFilter(e.target.value)} className={styles.selectInput}>
              <option value="All">All Regions</option>
              <option value="Karachi">Karachi</option>
              <option value="Lahore">Lahore</option>
              <option value="Peshawar">Peshawar</option>
              <option value="Quetta">Quetta</option>
              <option value="Islamabad">Islamabad</option>
              <option value="Khyber">Khyber</option>
            </select>
          </div>
        </div>
      </div>

      {/* Speaker Cards Grid */}
      <div className={styles.grid}>
        {filteredSpeakers.length > 0 ? (
          filteredSpeakers.map((spk) => (
            <motion.div
              key={spk.id}
              className={`glass-card ${styles.speakerCard}`}
              initial={{ opacity: 0, y: 15 }}
              animate={{ opacity: 1, y: 0 }}
              whileHover={{ y: -3 }}
            >
              <div className={styles.cardHeader}>
                <div className={styles.avatar}>{spk.name[0]}</div>
                <div>
                  <div className={styles.speakerName}>{spk.name}</div>
                  <div className={styles.speakerId}>{spk.id}</div>
                </div>
                {spk.verified && (
                  <span className={styles.verifiedBadge}>
                    <ShieldCheck size={14} /> Verified
                  </span>
                )}
              </div>

              <div className={styles.metaList}>
                <div className={styles.metaItem}>
                  <Globe size={14} color="var(--color-accent)" />
                  <span>Language: <strong>{spk.lang}</strong></span>
                </div>
                <div className={styles.metaItem}>
                  <User size={14} color="var(--color-primary)" />
                  <span>Gender: <strong>{spk.gender}</strong></span>
                </div>
                <div className={styles.metaItem}>
                  <Calendar size={14} color="var(--color-warn)" />
                  <span>Age: <strong>{spk.age} years ({spk.ageGroup})</strong></span>
                </div>
                <div className={styles.metaItem}>
                  <MapPin size={14} color="var(--color-danger)" />
                  <span>Region: <strong>{spk.region}</strong></span>
                </div>
              </div>

              <div className={styles.footerRow}>
                <div className={styles.dialectText}>Dialect: {spk.dialect}</div>
                <div className={styles.scoreBadge}>{spk.voiceprintScore}% Match</div>
              </div>
            </motion.div>
          ))
        ) : (
          <div className={styles.noResults}>
            <User size={32} color="var(--text-muted)" />
            <p>No speakers found matching the selected filters.</p>
            <button onClick={resetFilters} className={styles.resetBtn}>Reset Search</button>
          </div>
        )}
      </div>
    </section>
  )
}
