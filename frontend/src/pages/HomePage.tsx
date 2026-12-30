import {
  ArrowRight,
  BarChart3,
  Compass,
  MapPin,
  Sparkles,
} from 'lucide-react'
import { useState } from 'react'
import type { CountryCode, CountryOption } from '../countrySupport'
import type { SitePage } from '../types'

const HERO_IMAGE_URL =
  'https://images.unsplash.com/photo-1600585154340-be6161a56a0c?auto=format&fit=crop&w=1500&q=85'

function ArchitecturalFallback() {
  return (
    <div className="hero-fallback" role="img" aria-label="Minimal architectural illustration of a modern residence">
      <svg viewBox="0 0 600 480" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
        <rect width="600" height="480" fill="#E8EAE2" />
        <path d="M0 370H600V480H0V370Z" fill="#DCE2D6" />
        <rect x="85" y="195" width="275" height="175" fill="#F8F7F3" />
        <rect x="275" y="140" width="240" height="230" fill="#EFECE4" />
        <rect x="65" y="185" width="305" height="14" fill="#244B3C" />
        <rect x="255" y="128" width="278" height="14" fill="#173A2E" />
        <rect x="115" y="230" width="82" height="140" fill="#244B3C" fillOpacity="0.16" stroke="#244B3C" strokeWidth="1.5" />
        <rect x="220" y="230" width="35" height="140" fill="#244B3C" fillOpacity="0.72" />
        <rect x="305" y="185" width="175" height="90" fill="#244B3C" fillOpacity="0.14" stroke="#244B3C" strokeWidth="1.5" />
        <line x1="392" y1="185" x2="392" y2="275" stroke="#244B3C" strokeWidth="1.5" />
        <rect x="305" y="300" width="175" height="70" fill="#E1DFD6" />
        <circle cx="90" cy="368" r="38" fill="#4A6B58" fillOpacity="0.55" />
        <circle cx="525" cy="365" r="52" fill="#244B3C" fillOpacity="0.32" />
        <line x1="40" y1="370" x2="560" y2="370" stroke="#244B3C" strokeWidth="1.5" strokeOpacity="0.4" />
      </svg>
    </div>
  )
}

export default function HomePage({
  country,
  countries,
  onCountryChange,
  onNavigate,
}: {
  country: CountryOption
  countries: readonly CountryOption[]
  onCountryChange: (code: CountryCode) => void
  onNavigate: (page: SitePage) => void
}) {
  const [imageFailed, setImageFailed] = useState(false)
  const supported = countries.filter((c) => c.modelAvailable)

  return (
    <main id="main-content">
      <section className="home-hero page-width">
        <div className="hero-copy">
          <p className="eyebrow">
            <span className="eyebrow-rule" /> Intelligence Behind Every Property Value.
          </p>
          <h1>
            Understand Your Property&apos;s <em>True Potential.</em>
          </h1>
          <p className="hero-description">
            Select a country to run its own independently trained regression
            model, local schema, units, and native currency—never converted US
            estimates.
          </p>
          <div className="hero-actions">
            <button
              className="button button-primary"
              type="button"
              onClick={() => onNavigate('valuation')}
            >
              Estimate property value <ArrowRight size={16} aria-hidden="true" />
            </button>
            <button
              className="text-link"
              type="button"
              onClick={() => onNavigate('insights')}
            >
              Model insights <ArrowRight size={15} aria-hidden="true" />
            </button>
          </div>
          <div className="hero-location">
            <MapPin size={15} aria-hidden="true" />
            <span>
              {supported.length} live {supported.length === 1 ? 'market' : 'markets'} trained on genuine public data · {countries.length - supported.length} coming soon
            </span>
          </div>
        </div>

        <div className="hero-visual">
          {imageFailed ? (
            <ArchitecturalFallback />
          ) : (
            <img
              src={HERO_IMAGE_URL}
              alt="Contemporary home framed by a landscaped garden"
              fetchPriority="high"
              onError={() => setImageFailed(true)}
            />
          )}
          <div className="photo-caption">
            <span className="photo-caption-mark">
              <Compass size={17} aria-hidden="true" />
            </span>
            <span>
              <b>Grounded in real datasets</b>
              <small>Separate pipelines &amp; native currencies per market</small>
            </span>
          </div>
          <span className="photo-tag">
            {country.flag} {country.name} · {country.currencyCode}
          </span>
        </div>
      </section>

      <section className="value-section page-width" aria-labelledby="value-heading">
        <div className="value-heading">
          <p className="eyebrow">A better starting point</p>
          <h2 id="value-heading">Dedicated models, never shortcuts.</h2>
        </div>
        <div className="value-list">
          <article className="value-item">
            <span className="value-icon"><Sparkles size={18} aria-hidden="true" /></span>
            <div>
              <h3>Country-specific pipelines</h3>
              <p>Each live country has its own dataset, feature schema, preprocessing pipeline, and trained estimator.</p>
            </div>
          </article>
          <article className="value-item">
            <span className="value-icon"><BarChart3 size={18} aria-hidden="true" /></span>
            <div>
              <h3>Measured performance</h3>
              <p>Inspect MAE, RMSE, R², residual error, and permutation feature importance for every trained market.</p>
            </div>
          </article>
          <article className="value-item">
            <span className="value-icon"><Compass size={18} aria-hidden="true" /></span>
            <div>
              <h3>Honest coverage</h3>
              <p>Markets without verified open training data are marked coming soon—no fake models or converted US prices.</p>
            </div>
          </article>
        </div>
      </section>

      <section className="availability-band" aria-labelledby="coverage-heading">
        <div className="page-width coverage-section">
          <div className="coverage-header">
            <div>
              <p className="eyebrow">Global model registry</p>
              <h2 id="coverage-heading">Choose a market to value.</h2>
            </div>
            <span className="available-pill">
              {supported.length} of {countries.length} countries live
            </span>
          </div>
          <div className="coverage-grid">
            {countries.map((item) => (
              <button
                key={item.code}
                type="button"
                className={`coverage-tile ${item.code === country.code ? 'is-selected' : ''} ${item.modelAvailable ? '' : 'is-soon'}`}
                onClick={() => {
                  onCountryChange(item.code)
                  onNavigate('valuation')
                }}
              >
                <span className="coverage-tile-top">
                  <span className="coverage-flag" aria-hidden="true">{item.flag}</span>
                  <span className={`coverage-badge ${item.modelAvailable ? 'is-live' : ''}`}>
                    {item.modelAvailable ? 'Live' : 'Soon'}
                  </span>
                </span>
                <b>{item.name}</b>
                <small>
                  {item.currencyCode} ({item.currencySymbol}) · {item.marketScope}
                </small>
              </button>
            ))}
          </div>
        </div>
      </section>
    </main>
  )
}
