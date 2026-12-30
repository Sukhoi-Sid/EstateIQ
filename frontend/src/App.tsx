import { AlertCircle, RefreshCw } from 'lucide-react'
import { lazy, Suspense, useCallback, useEffect, useState } from 'react'
import AboutPage from './pages/AboutPage'
import HomePage from './pages/HomePage'
import HowItWorksPage from './pages/HowItWorksPage'
import ResultsPage from './pages/ResultsPage'
import ValuationPage from './pages/ValuationPage'
import { SiteFooter, SiteHeader } from './components/SiteShell'
import {
  getApiHealth,
  getCountries,
  getModelInfo,
  requestPrediction,
} from './api'
import {
  COUNTRY_OPTIONS,
  getCountryOption,
  mapCountrySummaries,
  persistSessionCountry,
  readSessionCountry,
  type CountryCode,
  type CountryOption,
} from './countrySupport'
import {
  addHistoryEntry,
  clearSessionPredictionHistory,
  createHistoryId,
  createPropertyFingerprint,
  persistPredictionHistory,
  readPredictionHistory,
} from './sessionHistory'
import type {
  ApiHealth,
  AreaUnit,
  CompletedPrediction,
  FormValues,
  ModelInfo,
  SitePage,
} from './types'
import './app.css'

const ModelInsights = lazy(() => import('./ModelInsights'))

function pageFromHash(): SitePage {
  const page = window.location.hash.replace(/^#\/?/, '').split('/')[0]
  const pages: SitePage[] = [
    'home',
    'valuation',
    'results',
    'how-it-works',
    'insights',
    'about',
  ]
  return pages.includes(page as SitePage) ? (page as SitePage) : 'home'
}

function PageLoadError({
  message,
  onRetry,
}: {
  message: string
  onRetry: () => void
}) {
  return (
    <main id="main-content" className="page-width content-page">
      <div className="state-panel state-panel-error" role="alert">
        <AlertCircle size={20} aria-hidden="true" />
        <div>
          <b>The model service is not available.</b>
          <p>{message}</p>
          <p>Start FastAPI and confirm VITE_API_BASE_URL, then retry.</p>
          <button
            className="button button-secondary"
            type="button"
            onClick={onRetry}
          >
            <RefreshCw size={15} aria-hidden="true" /> Retry connection
          </button>
        </div>
      </div>
    </main>
  )
}

function App() {
  const [currentPage, setCurrentPage] = useState<SitePage>(() =>
    typeof window === 'undefined' ? 'home' : pageFromHash(),
  )
  const [countries, setCountries] = useState<CountryOption[]>(() => [
    ...COUNTRY_OPTIONS,
  ])
  const [infoByCountry, setInfoByCountry] = useState<
    Partial<Record<CountryCode, ModelInfo>>
  >({})
  const [countryLoading, setCountryLoading] = useState(true)
  const [infoErrorByCountry, setInfoErrorByCountry] = useState<
    Partial<Record<CountryCode, string>>
  >({})
  const [health, setHealth] = useState<ApiHealth | null>(null)
  const [apiError, setApiError] = useState<string | null>(null)
  const [reloadToken, setReloadToken] = useState(0)

  const [historyState, setHistoryState] = useState(() =>
    typeof window === 'undefined'
      ? { entries: [] as CompletedPrediction[], warning: null as string | null }
      : readPredictionHistory(),
  )
  const [activePredictionId, setActivePredictionId] = useState<string | null>(
    () => historyState.entries[0]?.id ?? null,
  )
  const [valuationSeed, setValuationSeed] = useState<{
    country: CountryCode
    features: FormValues
    areaUnit: AreaUnit | null
    revision: number
  } | null>(null)

  const [countrySelection, setCountrySelection] = useState(() =>
    typeof window === 'undefined'
      ? { country: 'US' as CountryCode, warning: null as string | null }
      : readSessionCountry(),
  )

  const selectedCountry = countrySelection.country
  const countryOption = getCountryOption(selectedCountry, countries)
  const currentInfo = infoByCountry[selectedCountry] ?? null
  const currentInfoError = infoErrorByCountry[selectedCountry] ?? apiError
  const infoLoading =
    !countryLoading &&
    countryOption.modelAvailable &&
    !currentInfo &&
    !currentInfoError
  const history = historyState.entries
  const completedPrediction =
    history.find((entry) => entry.id === activePredictionId) ??
    history[0] ??
    null

  const navigate = useCallback((page: SitePage) => {
    const nextHash = `#/${page}`
    if (window.location.hash === nextHash) {
      setCurrentPage(page)
      window.scrollTo({ top: 0, behavior: 'smooth' })
      return
    }
    window.location.hash = nextHash
  }, [])

  const retryConnection = useCallback(() => {
    setCountryLoading(true)
    setApiError(null)
    setHealth(null)
    setInfoByCountry({})
    setInfoErrorByCountry({})
    setReloadToken((token) => token + 1)
  }, [])

  const changeCountry = useCallback((country: CountryCode) => {
    setCountrySelection({
      country,
      warning: persistSessionCountry(country),
    })
  }, [])

  // 1. Load live country registry + API health
  useEffect(() => {
    let active = true
    async function loadRegistry() {
      try {
        const registry = await getCountries()
        if (!active) return
        setCountries(mapCountrySummaries(registry.countries))
        setApiError(null)
        const apiHealth = await getApiHealth().catch(() => null)
        if (active) setHealth(apiHealth)
      } catch (error) {
        if (active) {
          setHealth(null)
          setApiError(
            error instanceof Error
              ? error.message
              : 'Could not reach the multi-country API.',
          )
        }
      } finally {
        if (active) setCountryLoading(false)
      }
    }
    void loadRegistry()
    return () => {
      active = false
    }
  }, [reloadToken])

  // 2. Load model-info lazily for the currently selected country if supported
  useEffect(() => {
    if (
      countryLoading ||
      !countryOption.modelAvailable ||
      infoByCountry[selectedCountry] ||
      infoErrorByCountry[selectedCountry]
    ) {
      return
    }

    let active = true
    async function loadCountryInfo() {
      try {
        const info = await getModelInfo(selectedCountry)
        if (!active) return
        setInfoByCountry((prev) => ({ ...prev, [selectedCountry]: info }))
      } catch (error) {
        if (active) {
          setInfoErrorByCountry((prev) => ({
            ...prev,
            [selectedCountry]:
              error instanceof Error
                ? error.message
                : `Could not load model details for ${countryOption.name}.`,
          }))
        }
      }
    }
    void loadCountryInfo()
    return () => {
      active = false
    }
  }, [
    countryLoading,
    countryOption.modelAvailable,
    countryOption.name,
    infoByCountry,
    infoErrorByCountry,
    selectedCountry,
  ])

  useEffect(() => {
    function handleHashChange() {
      setCurrentPage(pageFromHash())
    }
    window.addEventListener('hashchange', handleHashChange)
    return () => window.removeEventListener('hashchange', handleHashChange)
  }, [])

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'instant' })
  }, [currentPage])

  useEffect(() => {
    const pageTitles: Record<SitePage, string> = {
      home: 'EstateIQ — Intelligence Behind Every Property Value',
      valuation: `${countryOption.name} Valuation — EstateIQ`,
      results: 'Prediction Results — EstateIQ',
      'how-it-works': 'How It Works — EstateIQ',
      insights: `${countryOption.name} Model Insights — EstateIQ`,
      about: 'About EstateIQ',
    }
    document.title = pageTitles[currentPage]
  }, [currentPage, countryOption.name])

  async function submitPrediction(
    features: FormValues,
    country: CountryCode,
    areaUnit: AreaUnit | null,
    labels: Record<string, string>,
  ) {
    const market = getCountryOption(country, countries)
    if (!market.modelAvailable) {
      throw new Error(
        market.unavailableReason ??
          `No ${market.name}-specific model is available yet.`,
      )
    }

    const latest = history[0]
    if (
      latest &&
      createPropertyFingerprint(latest.features, latest.country, latest.areaUnit) ===
        createPropertyFingerprint(features, country, areaUnit)
    ) {
      setActivePredictionId(latest.id)
      navigate('results')
      return
    }

    const result = await requestPrediction(country, features, areaUnit)
    if (result.country_code !== country || result.currency !== market.currencyCode) {
      throw new Error(
        `Unexpected response currency (${result.currency}) for ${market.name} (${market.currencyCode}).`,
      )
    }

    const nextEntry: CompletedPrediction = {
      id: createHistoryId(),
      createdAt: new Date().toISOString(),
      result,
      features: { ...features },
      areaUnit,
      country,
      labels,
    }
    const nextEntries = addHistoryEntry(history, nextEntry)
    const warning = persistPredictionHistory(nextEntries)
    setHistoryState({ entries: nextEntries, warning })
    setActivePredictionId(nextEntry.id)
    navigate('results')
  }

  function handleSelectHistory(entryId: string) {
    setActivePredictionId(entryId)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  function handleEditFromHistory(entry: CompletedPrediction) {
    changeCountry(entry.country)
    setValuationSeed((current) => ({
      country: entry.country,
      features: { ...entry.features },
      areaUnit: entry.areaUnit,
      revision: (current?.revision ?? 0) + 1,
    }))
    navigate('valuation')
  }

  function handleStartFreshValuation() {
    setValuationSeed(null)
    navigate('valuation')
  }

  function handleClearHistory() {
    const warning = clearSessionPredictionHistory()
    setHistoryState({ entries: [], warning })
    setActivePredictionId(null)
  }

  function renderPage() {
    switch (currentPage) {
      case 'home':
        return (
          <HomePage
            country={countryOption}
            countries={countries}
            onCountryChange={changeCountry}
            onNavigate={navigate}
          />
        )
      case 'valuation':
        if (countryOption.modelAvailable && !currentInfo && !countryLoading && !infoLoading && currentInfoError) {
          return <PageLoadError message={currentInfoError} onRetry={retryConnection} />
        }
        return (
          <ValuationPage
            key={`${selectedCountry}-${valuationSeed?.country === selectedCountry ? valuationSeed.revision : 0}`}
            info={currentInfo}
            loading={countryLoading || (countryOption.modelAvailable && infoLoading)}
            selectedCountry={selectedCountry}
            countries={countries}
            countryStorageWarning={countrySelection.warning}
            seed={valuationSeed?.country === selectedCountry ? valuationSeed : null}
            onCountryChange={changeCountry}
            onPredict={submitPrediction}
            onNavigate={navigate}
          />
        )
      case 'results':
        return (
          <ResultsPage
            prediction={completedPrediction}
            history={history}
            historyWarning={historyState.warning}
            countries={countries}
            info={
              completedPrediction
                ? infoByCountry[completedPrediction.country] ?? null
                : null
            }
            onSelectHistory={handleSelectHistory}
            onEditProperty={handleEditFromHistory}
            onClearHistory={handleClearHistory}
            onStartFresh={handleStartFreshValuation}
            onNavigate={navigate}
          />
        )
      case 'how-it-works':
        return (
          <HowItWorksPage
            countries={countries}
            info={currentInfo}
            onNavigate={navigate}
          />
        )
      case 'insights':
        return (
          <Suspense
            fallback={
              <main id="main-content" className="page-width content-page">
                <div className="state-panel" role="status">
                  <span className="spinner" /> Loading model insights…
                </div>
              </main>
            }
          >
            <ModelInsights
              country={countryOption}
              countries={countries}
              info={currentInfo}
              loading={countryLoading || (countryOption.modelAvailable && infoLoading)}
              error={countryOption.modelAvailable ? currentInfoError : null}
              onCountryChange={changeCountry}
              onRetry={retryConnection}
              onNavigate={navigate}
            />
          </Suspense>
        )
      case 'about':
        return (
          <AboutPage
            countries={countries}
            onCountryChange={changeCountry}
            onNavigate={navigate}
          />
        )
    }
  }

  const serviceState = countryLoading
    ? 'loading'
    : health?.model_loaded && !apiError
      ? 'ready'
      : 'offline'

  return (
    <div className="site-shell">
      <SiteHeader
        currentPage={currentPage}
        serviceState={serviceState}
        country={countryOption}
        countries={countries}
        historyCount={history.length}
        onCountryChange={changeCountry}
        onRetry={retryConnection}
        onNavigate={navigate}
      />
      <div className="page-content" key={currentPage}>
        {renderPage()}
      </div>
      <SiteFooter country={countryOption} onNavigate={navigate} />
    </div>
  )
}

export default App
