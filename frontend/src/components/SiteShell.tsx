import { ArrowRight, Globe, House, Menu, RefreshCw, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import type { CountryCode, CountryOption } from '../countrySupport'
import type { SitePage } from '../types'

const navigation: Array<{ page: SitePage; label: string }> = [
  { page: 'home', label: 'Home' },
  { page: 'valuation', label: 'Valuation' },
  { page: 'results', label: 'Results' },
  { page: 'how-it-works', label: 'How it works' },
  { page: 'insights', label: 'Model insights' },
  { page: 'about', label: 'About' },
]

export function SiteHeader({
  currentPage,
  serviceState,
  country,
  countries,
  historyCount,
  onCountryChange,
  onRetry,
  onNavigate,
}: {
  currentPage: SitePage
  serviceState: 'loading' | 'ready' | 'offline'
  country: CountryOption
  countries: readonly CountryOption[]
  historyCount: number
  onCountryChange: (code: CountryCode) => void
  onRetry: () => void
  onNavigate: (page: SitePage) => void
}) {
  const [menuOpen, setMenuOpen] = useState(false)
  const headerRef = useRef<HTMLElement | null>(null)
  const toggleRef = useRef<HTMLButtonElement | null>(null)

  function navigate(page: SitePage) {
    setMenuOpen(false)
    onNavigate(page)
  }

  useEffect(() => {
    if (!menuOpen) return

    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === 'Escape') {
        setMenuOpen(false)
        toggleRef.current?.focus()
      }
    }
    function handleClickOutside(event: MouseEvent) {
      if (
        headerRef.current &&
        event.target instanceof Node &&
        !headerRef.current.contains(event.target)
      ) {
        setMenuOpen(false)
      }
    }
    function handleResize() {
      if (window.innerWidth > 900) setMenuOpen(false)
    }

    window.addEventListener('keydown', handleKeyDown)
    document.addEventListener('mousedown', handleClickOutside)
    window.addEventListener('resize', handleResize)
    return () => {
      window.removeEventListener('keydown', handleKeyDown)
      document.removeEventListener('mousedown', handleClickOutside)
      window.removeEventListener('resize', handleResize)
    }
  }, [menuOpen])

  const supportedCount = countries.filter((c) => c.modelAvailable).length
  const statusLabel =
    serviceState === 'ready'
      ? `${supportedCount} ${supportedCount === 1 ? 'model' : 'models'} live`
      : serviceState === 'loading'
        ? 'Connecting'
        : 'API offline'

  return (
    <header className="site-header" ref={headerRef}>
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>

      <a
        className="brand"
        href="#/home"
        onClick={(event) => {
          event.preventDefault()
          navigate('home')
        }}
        aria-label="EstateIQ home"
      >
        <span className="brand-mark">
          <House size={18} strokeWidth={1.8} aria-hidden="true" />
        </span>
        <span className="brand-name">
          ESTATE<b>IQ</b>
        </span>
      </a>

      <button
        ref={toggleRef}
        className="menu-toggle"
        type="button"
        aria-label={menuOpen ? 'Close navigation menu' : 'Open navigation menu'}
        aria-expanded={menuOpen}
        aria-controls="primary-navigation"
        onClick={() => setMenuOpen((open) => !open)}
      >
        {menuOpen ? <X size={20} aria-hidden="true" /> : <Menu size={20} aria-hidden="true" />}
      </button>

      <nav
        id="primary-navigation"
        className={`main-nav ${menuOpen ? 'is-open' : ''}`}
        aria-label="Main navigation"
      >
        <div className="nav-links">
          {navigation.map(({ page, label }) => (
            <a
              key={page}
              href={`#/${page}`}
              aria-current={currentPage === page ? 'page' : undefined}
              onClick={(event) => {
                event.preventDefault()
                navigate(page)
              }}
            >
              <span>{label}</span>
              {page === 'results' && historyCount > 0 && (
                <span className="nav-count" aria-label={`${historyCount} saved in session`}>
                  {historyCount}
                </span>
              )}
            </a>
          ))}
        </div>

        <div className="mobile-nav-meta">
          <label className="mobile-country-control" htmlFor="mobile-header-country">
            <span>
              <Globe size={14} aria-hidden="true" /> Market / Currency
            </span>
            <select
              id="mobile-header-country"
              value={country.code}
              onChange={(event) =>
                onCountryChange(event.currentTarget.value as CountryCode)
              }
            >
              {countries.map((option) => (
                <option key={option.code} value={option.code}>
                  {option.flag} {option.name} · {option.currencyCode}
                  {option.modelAvailable ? ' (live)' : ' (coming soon)'}
                </option>
              ))}
            </select>
          </label>

          <div className="mobile-nav-actions">
            {serviceState === 'offline' ? (
              <button
                className="service-indicator is-offline service-retry-button"
                type="button"
                onClick={() => {
                  setMenuOpen(false)
                  onRetry()
                }}
              >
                <RefreshCw size={12} aria-hidden="true" />
                {statusLabel} — Retry
              </button>
            ) : (
              <span
                className={`service-indicator ${serviceState === 'ready' ? 'is-ready' : ''}`}
              >
                <span className="service-dot" aria-hidden="true" />
                {statusLabel}
              </span>
            )}
            <button
              className="button button-primary mobile-nav-cta"
              type="button"
              onClick={() => navigate('valuation')}
            >
              Estimate value <ArrowRight size={15} aria-hidden="true" />
            </button>
          </div>
        </div>
      </nav>

      <div className="header-end">
        <label
          className={`header-country-select ${country.modelAvailable ? '' : 'is-unsupported'}`}
          title={`${country.name} · ${country.currencyCode} (${country.currencySymbol})${country.modelAvailable ? ` — ${country.marketScope}` : ' — coming soon'}`}
        >
          <span className="sr-only">Selected country and currency</span>
          <span aria-hidden="true">{country.flag}</span>
          <select
            aria-label="Selected country and currency"
            value={country.code}
            onChange={(event) =>
              onCountryChange(event.currentTarget.value as CountryCode)
            }
          >
            {countries.map((option) => (
              <option key={option.code} value={option.code}>
                {option.code} · {option.currencyCode}
                {option.modelAvailable ? '' : ' (soon)'}
              </option>
            ))}
          </select>
        </label>

        {serviceState === 'offline' ? (
          <button
            className="service-indicator is-offline service-retry-button"
            type="button"
            onClick={onRetry}
            title="Retry connecting to the prediction API"
          >
            <RefreshCw size={11} aria-hidden="true" />
            Offline
          </button>
        ) : (
          <span
            className={`service-indicator ${serviceState === 'ready' ? 'is-ready' : ''}`}
            aria-live="polite"
          >
            <span className="service-dot" aria-hidden="true" />
            {statusLabel}
          </span>
        )}

        <button
          className="button button-primary header-cta"
          type="button"
          onClick={() => navigate('valuation')}
        >
          Estimate value <ArrowRight size={15} aria-hidden="true" />
        </button>
      </div>
    </header>
  )
}

export function SiteFooter({
  country,
  onNavigate,
}: {
  country: CountryOption
  onNavigate: (page: SitePage) => void
}) {
  return (
    <footer className="site-footer">
      <div className="footer-main">
        <div className="footer-brand-block">
          <a
            className="brand"
            href="#/home"
            onClick={(event) => {
              event.preventDefault()
              onNavigate('home')
            }}
          >
            <span className="brand-mark">
              <House size={17} aria-hidden="true" />
            </span>
            <span className="brand-name">
              ESTATE<b>IQ</b>
            </span>
          </a>
          <p>Intelligence Behind Every Property Value.</p>
        </div>
        <div className="footer-links" aria-label="Footer navigation">
          {navigation.map(({ page, label }) => (
            <a
              key={page}
              href={`#/${page}`}
              onClick={(event) => {
                event.preventDefault()
                onNavigate(page)
              }}
            >
              {label}
            </a>
          ))}
        </div>
      </div>
      <div className="footer-bottom">
        <span>
          {country.flag} {country.name} · {country.currencyCode} ·{' '}
          {country.modelAvailable
            ? `${country.marketScope} model live`
            : 'Coming soon — dataset not yet integrated'}
        </span>
        <span>Informational estimate only. Not an appraisal or offer.</span>
      </div>
    </footer>
  )
}

export function PageIntro({
  eyebrow,
  title,
  description,
  children,
}: {
  eyebrow: string
  title: string
  description: string
  children?: ReactNode
}) {
  return (
    <div className="page-intro">
      <p className="eyebrow">{eyebrow}</p>
      <h1>{title}</h1>
      <p className="page-description">{description}</p>
      {children}
    </div>
  )
}
