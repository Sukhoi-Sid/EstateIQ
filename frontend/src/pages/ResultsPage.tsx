import {
  ArrowRight,
  CircleHelp,
  Clock,
  MapPin,
  PencilLine,
  RotateCcw,
  Trash2,
} from 'lucide-react'
import { formatFeatureLabel } from '../amesLabels'
import { PageIntro } from '../components/SiteShell'
import {
  formatCurrencyByMeta,
  getCountryOption,
  type CountryOption,
} from '../countrySupport'
import type { CompletedPrediction, ModelInfo, SitePage } from '../types'

function formatTimestamp(iso: string, locale: string): string {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return 'This session'
  return new Intl.DateTimeFormat(locale, {
    hour: 'numeric',
    minute: '2-digit',
    month: 'short',
    day: 'numeric',
  }).format(date)
}

export default function ResultsPage({
  prediction,
  history,
  historyWarning,
  countries,
  info,
  onSelectHistory,
  onEditProperty,
  onClearHistory,
  onStartFresh,
  onNavigate,
}: {
  prediction: CompletedPrediction | null
  history: CompletedPrediction[]
  historyWarning: string | null
  countries: readonly CountryOption[]
  info: ModelInfo | null
  onSelectHistory: (entryId: string) => void
  onEditProperty: (entry: CompletedPrediction) => void
  onClearHistory: () => void
  onStartFresh: () => void
  onNavigate: (page: SitePage) => void
}) {
  if (!prediction) {
    return (
      <main id="main-content" className="page-width content-page">
        <PageIntro
          eyebrow="Prediction results"
          title="Your estimate will live here."
          description="Complete a valuation for any supported country to inspect its model output and submitted details."
        />
        {historyWarning && (
          <p className="storage-warning" role="status">
            {historyWarning}
          </p>
        )}
        <section className="empty-result">
          <span className="empty-result-mark">
            <CircleHelp size={22} aria-hidden="true" />
          </span>
          <h2>No completed estimate in this session.</h2>
          <p>
            Estimates are stored only in this browser session—never in a
            database or account. Start a valuation to generate one.
          </p>
          <button
            className="button button-primary"
            type="button"
            onClick={() => onNavigate('valuation')}
          >
            Start a valuation <ArrowRight size={15} aria-hidden="true" />
          </button>
        </section>
      </main>
    )
  }

  const { result, labels } = prediction
  const country = getCountryOption(prediction.country, countries)
  const summaryEntries = Object.entries(labels ?? {})
  const drivers = info?.feature_importance.slice(0, 5) ?? []

  return (
    <main id="main-content" className="page-width content-page results-page">
      <PageIntro
        eyebrow="Prediction results"
        title={`Estimated value in ${result.country_name}.`}
        description="Generated directly by this country's independently trained regression model in its native local currency—no exchange-rate conversion applied."
      />

      {historyWarning && (
        <p className="storage-warning" role="status">
          {historyWarning}
        </p>
      )}

      <section className="result-hero" aria-live="polite">
        <div className="result-hero-copy">
          <p className="eyebrow">
            {country.flag} {result.market_scope}
          </p>
          <p className="result-price">
            {formatCurrencyByMeta(result.prediction, result.currency, result.locale)}
          </p>
          <p className="result-location">
            <MapPin size={15} aria-hidden="true" /> {result.country_name} ·{' '}
            {result.currency} ({result.currency_symbol})
          </p>
          <p className="result-model-line">
            Model <b>{result.selected_model}</b>
            {result.metrics_summary && (
              <>
                <span aria-hidden="true">·</span>
                <span>R² {result.metrics_summary.r2.toFixed(3)}</span>
              </>
            )}
            <span aria-hidden="true">·</span>
            <span>{formatTimestamp(prediction.createdAt, result.locale)}</span>
          </p>
        </div>
        <div className="result-context-box">
          <p className="eyebrow">Model scope &amp; note</p>
          <p>{result.note}</p>
          {result.metrics_summary && (
            <p className="result-small-note">
              {result.metrics_summary.label} — MAE{' '}
              {formatCurrencyByMeta(
                result.metrics_summary.mae,
                result.currency,
                result.locale,
              )}{' '}
              · RMSE{' '}
              {formatCurrencyByMeta(
                result.metrics_summary.rmse,
                result.currency,
                result.locale,
              )}
            </p>
          )}
        </div>
      </section>

      <div className="result-detail-grid">
        <section className="detail-panel">
          <div className="panel-title-row">
            <div>
              <p className="eyebrow">Submitted details</p>
              <h2>Property summary</h2>
            </div>
            <button
              className="text-link compact-link"
              type="button"
              onClick={() => onEditProperty(prediction)}
            >
              <PencilLine size={13} aria-hidden="true" /> Edit inputs
            </button>
          </div>
          <dl className="property-summary">
            {summaryEntries.map(([label, value]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{value}</dd>
              </div>
            ))}
          </dl>
        </section>

        <section className="detail-panel driver-panel">
          <div className="panel-title-row">
            <div>
              <p className="eyebrow">Model transparency</p>
              <h2>Top {result.country_name} features</h2>
            </div>
          </div>
          <p className="driver-caveat">
            Dataset-wide permutation importance (RMSE impact in {result.currency}),
            not a property-specific appraisal breakdown.
          </p>
          {drivers.length ? (
            <ol className="driver-list">
              {drivers.map((driver, index) => (
                <li key={driver.feature}>
                  <span className="driver-rank">0{index + 1}</span>
                  <span className="driver-name">
                    {formatFeatureLabel(driver.feature)}
                  </span>
                  <span className="driver-value">
                    {formatCurrencyByMeta(
                      driver.importance_mean,
                      result.currency,
                      result.locale,
                    )}
                  </span>
                </li>
              ))}
            </ol>
          ) : (
            <div className="unavailable-inline">
              <CircleHelp size={15} aria-hidden="true" />
              <span>
                Feature importance loads from the {result.country_name} Model
                Insights page.
              </span>
            </div>
          )}
          <div className="panel-footer-link">
            <button
              className="text-link compact-link"
              type="button"
              onClick={() => onNavigate('insights')}
            >
              Inspect full model diagnostics{' '}
              <ArrowRight size={13} aria-hidden="true" />
            </button>
          </div>
        </section>
      </div>

      {history.length > 0 && (
        <section className="history-panel" aria-labelledby="history-heading">
          <div className="history-heading">
            <div>
              <p className="eyebrow">Session history</p>
              <h2 id="history-heading">
                Recent estimates ({history.length})
              </h2>
            </div>
            <button
              className="button button-secondary button-compact"
              type="button"
              onClick={onClearHistory}
            >
              <Trash2 size={14} aria-hidden="true" /> Clear history
            </button>
          </div>
          <p className="history-note">
            Each entry keeps its own country model and native currency. Stored
            only for this browser session.
          </p>
          <ul className="history-list">
            {history.map((entry) => {
              const isActive = entry.id === prediction.id
              const meta = getCountryOption(entry.country, countries)
              return (
                <li
                  key={entry.id}
                  className={`history-row ${isActive ? 'is-active' : ''}`}
                >
                  <button
                    className="history-select"
                    type="button"
                    aria-current={isActive ? 'true' : undefined}
                    onClick={() => onSelectHistory(entry.id)}
                  >
                    <span className="history-price">
                      {formatCurrencyByMeta(
                        entry.result.prediction,
                        entry.result.currency,
                        entry.result.locale,
                      )}
                      <small>{entry.result.currency}</small>
                    </span>
                    <span className="history-meta">
                      <b>
                        {meta.flag} {entry.result.country_name} —{' '}
                        {entry.result.market_scope}
                      </b>
                      <small>
                        {Object.values(entry.labels ?? {})
                          .slice(0, 3)
                          .join(' · ')}
                      </small>
                    </span>
                    <span className="history-time">
                      <Clock size={12} aria-hidden="true" />
                      {formatTimestamp(entry.createdAt, entry.result.locale)}
                    </span>
                  </button>
                  <button
                    className="history-edit"
                    type="button"
                    onClick={() => onEditProperty(entry)}
                  >
                    Edit
                  </button>
                </li>
              )
            })}
          </ul>
        </section>
      )}

      <div className="result-actions">
        <p>
          <CircleHelp size={16} aria-hidden="true" /> Informational estimate
          only—not an official appraisal, sale price, or guarantee.
        </p>
        <div className="result-action-buttons">
          <button
            className="button button-secondary"
            type="button"
            onClick={() => onEditProperty(prediction)}
          >
            <PencilLine size={15} aria-hidden="true" /> Edit this property
          </button>
          <button
            className="button button-primary"
            type="button"
            onClick={onStartFresh}
          >
            <RotateCcw size={15} aria-hidden="true" /> Evaluate another property
          </button>
        </div>
      </div>
    </main>
  )
}
