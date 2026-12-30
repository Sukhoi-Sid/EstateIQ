import { Activity, ArrowRight, CircleHelp, RefreshCw } from 'lucide-react'
import { useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { formatFeatureLabel, formatParamLabel } from './amesLabels'
import { PageIntro } from './components/SiteShell'
import {
  formatCurrencyByMeta,
  type CountryCode,
  type CountryOption,
} from './countrySupport'
import type { ModelInfo, SitePage } from './types'

const chartColors = {
  forest: '#244b3c',
  sage: '#a9bcae',
  gold: '#bb8d53',
  grid: '#e8e5de',
  text: '#646b65',
}

type ComparisonMetric = 'rmse' | 'mae' | 'r2'

function Metric({
  label,
  value,
  detail,
}: {
  label: string
  value: string
  detail: string
}) {
  return (
    <div className="metric-item">
      <p className="metric-label">{label}</p>
      <p className="metric-value">{value}</p>
      <p className="metric-detail">{detail}</p>
    </div>
  )
}

function UnavailableBlock({ message }: { message: string }) {
  return (
    <div className="unavailable-chart" role="status">
      <CircleHelp size={18} aria-hidden="true" />
      <p>{message}</p>
    </div>
  )
}

function compactAxis(value: number, symbol: string): string {
  const abs = Math.abs(value)
  if (abs >= 1_000_000) return `${symbol}${(value / 1_000_000).toFixed(1)}M`
  if (abs >= 1_000) return `${symbol}${Math.round(value / 1000)}k`
  return `${symbol}${Math.round(value)}`
}

export default function ModelInsights({
  country,
  countries,
  info,
  loading,
  error,
  onCountryChange,
  onRetry,
  onNavigate,
}: {
  country: CountryOption
  countries: readonly CountryOption[]
  info: ModelInfo | null
  loading: boolean
  error: string | null
  onCountryChange: (code: CountryCode) => void
  onRetry: () => void
  onNavigate: (page: SitePage) => void
}) {
  const [comparisonMetric, setComparisonMetric] =
    useState<ComparisonMetric>('rmse')

  const countrySwitcher = (
    <div className="insights-country-bar" role="group" aria-label="Select country model">
      {countries.map((item) => (
        <button
          key={item.code}
          type="button"
          className={`country-tab ${item.code === country.code ? 'is-active' : ''} ${item.modelAvailable ? '' : 'is-soon'}`}
          aria-pressed={item.code === country.code}
          onClick={() => onCountryChange(item.code)}
        >
          <span aria-hidden="true">{item.flag}</span> {item.code}
          {!item.modelAvailable && <small>soon</small>}
        </button>
      ))}
    </div>
  )

  if (!country.modelAvailable) {
    return (
      <main id="main-content" className="page-width content-page insights-page">
        <PageIntro
          eyebrow="Model transparency"
          title={`${country.name} insights are coming soon.`}
          description="We never display fabricated metrics or substitute another country's evaluation results."
        >
          {countrySwitcher}
        </PageIntro>
        <div className="unsupported-market" role="status">
          <CircleHelp size={21} aria-hidden="true" />
          <div>
            <h2>No trained {country.name} model yet.</h2>
            <p>{country.unavailableReason ?? country.limitationNote}</p>
          </div>
        </div>
      </main>
    )
  }

  if (loading) {
    return (
      <main id="main-content" className="page-width content-page insights-page">
        <PageIntro
          eyebrow="Model transparency"
          title={`${country.flag} ${country.name} model diagnostics.`}
          description="Loading saved model evaluation artifacts."
        >
          {countrySwitcher}
        </PageIntro>
        <div className="state-panel" role="status">
          <span className="spinner" /> Loading {country.name} diagnostics…
        </div>
      </main>
    )
  }

  if (error || !info) {
    return (
      <main id="main-content" className="page-width content-page insights-page">
        <PageIntro
          eyebrow="Model transparency"
          title={`${country.flag} ${country.name} model diagnostics.`}
          description="Evaluation data is read from each country's saved artifacts."
        >
          {countrySwitcher}
        </PageIntro>
        <div className="state-panel state-panel-error" role="alert">
          <CircleHelp size={19} aria-hidden="true" />
          <div>
            <b>Model insights are unavailable.</b>
            <p>{error ?? 'The API did not return model diagnostics.'}</p>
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

  const fmt = (value: number) =>
    formatCurrencyByMeta(value, info.currency, info.locale)
  const hasCvRmse = info.comparison.some(
    (row) => typeof row.cv_rmse_mean === 'number' && Number.isFinite(row.cv_rmse_mean),
  )

  // Exclude extreme negative R² outliers only from the R² chart bar plot (kept exact in the table!).
  const comparisonForChart = info.comparison.map((item) => ({
    ...item,
    chart_label:
      item.model.length > 20 ? `${item.model.slice(0, 18)}…` : item.model,
    r2_clamped: Math.max(0, Math.min(1, item.validation_r2)),
    r2_was_negative: item.validation_r2 < 0,
  }))
  const sortedComparison = [...info.comparison].sort((a, b) => {
    if (comparisonMetric === 'r2') return b.validation_r2 - a.validation_r2
    if (comparisonMetric === 'mae') return a.validation_mae - b.validation_mae
    return a.validation_rmse - b.validation_rmse
  })

  const importance = [...info.feature_importance]
    .slice(0, 10)
    .reverse()
    .map((item) => ({
      ...item,
      display_label: formatFeatureLabel(item.feature),
    }))
  const actualPredicted = info.diagnostics.actual_vs_predicted_by_quintile.map(
    (row) => ({ ...row, label: `Q${row.price_quintile}` }),
  )
  const residuals = info.diagnostics.residual_summary.quantiles.map((row) => ({
    ...row,
    label: `${Math.round(row.percentile * 100)}th`,
  }))
  const residualSummary = info.diagnostics.residual_summary
  const holdoutAvailable = info.final_holdout.status === 'available'
  const paramEntries = Object.entries(info.model.best_parameters ?? {})

  return (
    <main id="main-content" className="page-width content-page insights-page">
      <PageIntro
        eyebrow="Model transparency"
        title={`${country.flag} ${country.name} — measured results.`}
        description={`${info.market_scope} · Native currency ${info.currency} (${info.currency_symbol}). All metrics come directly from this country's saved evaluation artifact.`}
      >
        {countrySwitcher}
      </PageIntro>

      <section className="insight-overview">
        <div>
          <span>Selected model</span>
          <b>{info.model.selected_algorithm}</b>
        </div>
        <div>
          <span>Dataset records</span>
          <b>{info.dataset.rows.toLocaleString('en-US')} rows</b>
        </div>
        <div>
          <span>Predictors</span>
          <b>{info.dataset.predictor_count} features</b>
        </div>
        <div>
          <span>Held-out test</span>
          <b className={holdoutAvailable ? '' : 'text-warning'}>
            {holdoutAvailable ? 'Available' : 'Unavailable'}
          </b>
        </div>
      </section>

      <section className="algorithm-strip" aria-label="Compared algorithms">
        <span>Compared algorithms</span>
        <ul>
          {info.available_algorithms.map((algorithm) => (
            <li
              key={algorithm}
              className={
                algorithm === info.model.selected_algorithm ? 'is-selected' : undefined
              }
            >
              {algorithm}
            </li>
          ))}
        </ul>
      </section>

      <div className="metric-strip">
        <Metric
          label="Mean absolute error (MAE)"
          value={Number.isFinite(info.metrics.mae) ? fmt(info.metrics.mae) : 'Unavailable'}
          detail={info.metrics_label}
        />
        <Metric
          label="Root mean squared error (RMSE)"
          value={Number.isFinite(info.metrics.rmse) ? fmt(info.metrics.rmse) : 'Unavailable'}
          detail={info.metrics_label}
        />
        <Metric
          label="R² score"
          value={Number.isFinite(info.metrics.r2) ? info.metrics.r2.toFixed(3) : 'Unavailable'}
          detail={info.metrics_label}
        />
        <Metric
          label="RMSLE"
          value={Number.isFinite(info.metrics.rmsle) ? info.metrics.rmsle.toFixed(3) : 'Unavailable'}
          detail="Log-scale error"
        />
      </div>

      <p className="evidence-note">
        <CircleHelp size={15} aria-hidden="true" />
        <span>
          <b>Source:</b> {info.dataset.source}
          {info.dataset.license ? ` (${info.dataset.license})` : ''}.{' '}
          {info.final_holdout.reason}
        </span>
      </p>

      <div className="insights-chart-grid">
        <section className="chart-panel chart-panel-wide">
          <div className="panel-heading">
            <div>
              <p className="eyebrow">Algorithm evaluation</p>
              <h2>Regression model comparison</h2>
            </div>
            <div className="metric-toggle" role="group" aria-label="Choose comparison metric">
              {(
                [
                  { id: 'rmse', label: 'RMSE' },
                  { id: 'mae', label: 'MAE' },
                  { id: 'r2', label: 'R²' },
                ] as const
              ).map(({ id, label }) => (
                <button
                  key={id}
                  type="button"
                  aria-pressed={comparisonMetric === id}
                  className={comparisonMetric === id ? 'is-active' : undefined}
                  onClick={() => setComparisonMetric(id)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          {comparisonForChart.length ? (
            <>
              <div className="chart-area comparison-chart">
                <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={220}>
                  {comparisonMetric === 'rmse' ? (
                    <BarChart
                      data={comparisonForChart.filter((r) => r.validation_rmse < 50_000_000 || r.model === info.model.selected_algorithm)}
                      layout="vertical"
                      margin={{ top: 4, right: 18, bottom: 4, left: 8 }}
                      barGap={3}
                    >
                      <CartesianGrid horizontal={false} stroke={chartColors.grid} strokeDasharray="3 5" />
                      <XAxis
                        type="number"
                        tickFormatter={(value: number) => compactAxis(value, info.currency_symbol)}
                        tick={{ fill: chartColors.text, fontSize: 11 }}
                        axisLine={false}
                        tickLine={false}
                      />
                      <YAxis type="category" dataKey="chart_label" width={140} tick={{ fill: '#4e5751', fontSize: 11 }} axisLine={false} tickLine={false} />
                      <Tooltip
                        formatter={(value) => fmt(Number(value))}
                        labelFormatter={(_label, payload) => String(payload?.[0]?.payload?.model ?? _label)}
                        contentStyle={{ border: `1px solid ${chartColors.grid}`, borderRadius: 6, background: '#fff', fontSize: 12 }}
                      />
                      <Legend verticalAlign="top" align="right" iconType="circle" wrapperStyle={{ fontSize: 11, paddingBottom: 12 }} />
                      {hasCvRmse && (
                        <Bar dataKey="cv_rmse_mean" name="5-fold CV RMSE" fill={chartColors.forest} radius={[0, 3, 3, 0]} maxBarSize={13} />
                      )}
                      <Bar dataKey="validation_rmse" name="Validation RMSE" fill={hasCvRmse ? chartColors.sage : chartColors.forest} radius={[0, 3, 3, 0]} maxBarSize={hasCvRmse ? 13 : 20} />
                    </BarChart>
                  ) : comparisonMetric === 'mae' ? (
                    <BarChart
                      data={comparisonForChart}
                      layout="vertical"
                      margin={{ top: 4, right: 18, bottom: 4, left: 8 }}
                    >
                      <CartesianGrid horizontal={false} stroke={chartColors.grid} strokeDasharray="3 5" />
                      <XAxis
                        type="number"
                        tickFormatter={(value: number) => compactAxis(value, info.currency_symbol)}
                        tick={{ fill: chartColors.text, fontSize: 11 }}
                        axisLine={false}
                        tickLine={false}
                      />
                      <YAxis type="category" dataKey="chart_label" width={140} tick={{ fill: '#4e5751', fontSize: 11 }} axisLine={false} tickLine={false} />
                      <Tooltip
                        formatter={(value) => fmt(Number(value))}
                        labelFormatter={(_label, payload) => String(payload?.[0]?.payload?.model ?? _label)}
                        contentStyle={{ border: `1px solid ${chartColors.grid}`, borderRadius: 6, background: '#fff', fontSize: 12 }}
                      />
                      <Legend verticalAlign="top" align="right" iconType="circle" wrapperStyle={{ fontSize: 11, paddingBottom: 12 }} />
                      <Bar dataKey="validation_mae" name="Validation MAE" fill={chartColors.forest} radius={[0, 3, 3, 0]} maxBarSize={20} />
                    </BarChart>
                  ) : (
                    <BarChart
                      data={comparisonForChart}
                      layout="vertical"
                      margin={{ top: 4, right: 18, bottom: 4, left: 8 }}
                    >
                      <CartesianGrid horizontal={false} stroke={chartColors.grid} strokeDasharray="3 5" />
                      <XAxis type="number" domain={[0, 1]} tickFormatter={(value: number) => value.toFixed(2)} tick={{ fill: chartColors.text, fontSize: 11 }} axisLine={false} tickLine={false} />
                      <YAxis type="category" dataKey="chart_label" width={140} tick={{ fill: '#4e5751', fontSize: 11 }} axisLine={false} tickLine={false} />
                      <Tooltip
                        formatter={(_value, _name, item) => [Number(item?.payload?.validation_r2 ?? 0).toFixed(3), 'Validation R²']}
                        labelFormatter={(_label, payload) => String(payload?.[0]?.payload?.model ?? _label)}
                        contentStyle={{ border: `1px solid ${chartColors.grid}`, borderRadius: 6, background: '#fff', fontSize: 12 }}
                      />
                      <Legend verticalAlign="top" align="right" iconType="circle" wrapperStyle={{ fontSize: 11, paddingBottom: 12 }} />
                      <Bar dataKey="r2_clamped" name="Validation R² (0–1 scale)" fill={chartColors.gold} radius={[0, 3, 3, 0]} maxBarSize={20} />
                    </BarChart>
                  )}
                </ResponsiveContainer>
              </div>

              <div className="comparison-table-wrap">
                <table className="comparison-table">
                  <caption className="sr-only">
                    {country.name} regression model comparison metrics
                  </caption>
                  <thead>
                    <tr>
                      <th scope="col">Model</th>
                      {hasCvRmse && <th scope="col">5-fold CV RMSE (± std)</th>}
                      <th scope="col">Val. RMSE</th>
                      <th scope="col">Val. MAE</th>
                      <th scope="col">Val. R²</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sortedComparison.map((row) => {
                      const isSelected = row.model === info.model.selected_algorithm
                      return (
                        <tr key={row.model} className={isSelected ? 'is-selected' : undefined}>
                          <th scope="row">
                            {row.model}
                            {isSelected && <span className="table-badge">Served</span>}
                          </th>
                          {hasCvRmse && (
                            <td>
                              {typeof row.cv_rmse_mean === 'number' ? fmt(row.cv_rmse_mean) : '—'}{' '}
                              {typeof row.cv_rmse_std === 'number' && (
                                <span className="table-std">± {fmt(row.cv_rmse_std)}</span>
                              )}
                            </td>
                          )}
                          <td>{fmt(row.validation_rmse)}</td>
                          <td>{fmt(row.validation_mae)}</td>
                          <td>{row.validation_r2.toFixed(3)}</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
              <p className="chart-footnote">
                Served model ({info.model.selected_algorithm}) selected by {info.selection_metric}.
                Exact values (including any unstable linear baselines) are preserved in the table above.
              </p>
            </>
          ) : (
            <UnavailableBlock message="Model comparison records are unavailable." />
          )}
        </section>

        <section className="chart-panel">
          <div className="panel-heading">
            <div>
              <p className="eyebrow">Price-tier diagnostics</p>
              <h2>Actual vs. predicted by quintile</h2>
            </div>
            <Activity size={18} className="panel-icon" aria-hidden="true" />
          </div>
          {actualPredicted.length ? (
            <>
              <div className="chart-area actual-chart">
                <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={200}>
                  <BarChart data={actualPredicted} margin={{ top: 12, right: 8, bottom: 6, left: 2 }}>
                    <CartesianGrid vertical={false} stroke={chartColors.grid} strokeDasharray="3 5" />
                    <XAxis dataKey="label" tick={{ fill: chartColors.text, fontSize: 11 }} axisLine={false} tickLine={false} />
                    <YAxis tickFormatter={(value: number) => compactAxis(value, info.currency_symbol)} tick={{ fill: chartColors.text, fontSize: 10 }} axisLine={false} tickLine={false} width={58} />
                    <Tooltip
                      formatter={(value, name) => [fmt(Number(value)), name]}
                      labelFormatter={(_label, payload) => {
                        const row = payload?.[0]?.payload
                        if (!row) return String(_label)
                        return `Quintile ${row.price_quintile} (n=${row.count}) · MAE ${fmt(row.mean_absolute_error)}`
                      }}
                      contentStyle={{ border: `1px solid ${chartColors.grid}`, borderRadius: 6, background: '#fff', fontSize: 12 }}
                    />
                    <Legend verticalAlign="top" align="right" iconType="circle" wrapperStyle={{ fontSize: 10, paddingBottom: 12 }} />
                    <Bar dataKey="actual_mean" name="Mean actual price" fill={chartColors.forest} radius={[3, 3, 0, 0]} maxBarSize={22} />
                    <Bar dataKey="predicted_mean" name="Mean predicted price" fill={chartColors.gold} radius={[3, 3, 0, 0]} maxBarSize={22} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <p className="chart-footnote">Average actual vs. predicted sale price per quintile in {info.currency}.</p>
            </>
          ) : (
            <UnavailableBlock message="Actual-vs-predicted quintile diagnostics are unavailable." />
          )}
        </section>

        <section className="chart-panel">
          <div className="panel-heading">
            <div>
              <p className="eyebrow">Error analysis</p>
              <h2>Residual distribution</h2>
            </div>
            <span className="small-chip">Actual − prediction</span>
          </div>
          {residuals.length ? (
            <>
              <div className="residual-summary">
                <div><span>Mean residual</span><b>{fmt(residualSummary.mean)}</b></div>
                <div><span>Median residual</span><b>{fmt(residualSummary.median)}</b></div>
                <div><span>Underprediction</span><b>{(residualSummary.underprediction_fraction * 100).toFixed(1)}%</b></div>
              </div>
              <div className="chart-area residual-chart">
                <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={200}>
                  <BarChart data={residuals} layout="vertical" margin={{ top: 4, right: 24, bottom: 4, left: 2 }}>
                    <CartesianGrid horizontal={false} stroke={chartColors.grid} strokeDasharray="3 5" />
                    <XAxis type="number" tickFormatter={(value: number) => compactAxis(value, info.currency_symbol)} tick={{ fill: chartColors.text, fontSize: 10 }} axisLine={false} tickLine={false} />
                    <YAxis type="category" dataKey="label" width={44} tick={{ fill: chartColors.text, fontSize: 10 }} axisLine={false} tickLine={false} />
                    <ReferenceLine x={0} stroke="#8c918d" />
                    <Tooltip
                      formatter={(value) => fmt(Number(value))}
                      labelFormatter={(label) => `Residual ${label} percentile`}
                      contentStyle={{ border: `1px solid ${chartColors.grid}`, borderRadius: 6, background: '#fff', fontSize: 12 }}
                    />
                    <Bar dataKey="residual" name="Residual" fill={chartColors.forest} radius={[0, 3, 3, 0]} maxBarSize={16} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <p className="chart-footnote">{info.diagnostics.source}</p>
            </>
          ) : (
            <UnavailableBlock message="Residual distribution data is unavailable." />
          )}
        </section>

        <section className="chart-panel chart-panel-wide">
          <div className="panel-heading">
            <div>
              <p className="eyebrow">Permutation analysis</p>
              <h2>Features driving {country.name} predictions</h2>
            </div>
            <span className="small-chip">Mean RMSE impact ({info.currency})</span>
          </div>
          {importance.length ? (
            <>
              <div className="chart-area importance-chart">
                <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={220}>
                  <BarChart data={importance} layout="vertical" margin={{ top: 8, right: 20, bottom: 4, left: 10 }}>
                    <CartesianGrid horizontal={false} stroke={chartColors.grid} strokeDasharray="3 5" />
                    <XAxis type="number" tickFormatter={(value: number) => compactAxis(value, info.currency_symbol)} tick={{ fill: chartColors.text, fontSize: 10 }} axisLine={false} tickLine={false} />
                    <YAxis type="category" dataKey="display_label" width={175} tick={{ fill: '#4e5751', fontSize: 11 }} axisLine={false} tickLine={false} />
                    <Tooltip
                      formatter={(value, _name, item) => [
                        `${fmt(Number(value))} (± ${fmt(Number(item?.payload?.importance_std ?? 0))})`,
                        'Mean permutation importance',
                      ]}
                      labelFormatter={(_label, payload) => {
                        const row = payload?.[0]?.payload
                        return row ? `${row.display_label} (${row.feature})` : String(_label)
                      }}
                      contentStyle={{ border: `1px solid ${chartColors.grid}`, borderRadius: 6, background: '#fff', fontSize: 12 }}
                    />
                    <Bar dataKey="importance_mean" name="Mean permutation importance" fill={chartColors.forest} radius={[0, 3, 3, 0]} maxBarSize={18} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <p className="chart-footnote">{info.feature_importance_note}</p>
            </>
          ) : (
            <UnavailableBlock message="Feature importance analysis is unavailable." />
          )}
        </section>
      </div>

      {paramEntries.length > 0 && (
        <details className="params-disclosure">
          <summary>Selected model hyperparameters ({info.model.selected_algorithm})</summary>
          <dl className="params-list">
            {paramEntries.map(([key, value]) => (
              <div key={key}>
                <dt>{formatParamLabel(key)}</dt>
                <dd>{Number.isInteger(value) ? value : value.toFixed(4)}</dd>
              </div>
            ))}
          </dl>
        </details>
      )}

      <div className="content-cta">
        <div>
          <b>Try a {country.name} property estimate.</b>
          <span>
            Uses {info.model.selected_algorithm} trained strictly on {info.market_scope} records.
          </span>
        </div>
        <button className="button button-primary" type="button" onClick={() => onNavigate('valuation')}>
          Value in {country.currencyCode} <ArrowRight size={15} aria-hidden="true" />
        </button>
      </div>
    </main>
  )
}
