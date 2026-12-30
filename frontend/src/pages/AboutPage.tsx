import {
  ArrowRight,
  Database,
  FileChartColumn,
  Layers3,
  ShieldCheck,
} from 'lucide-react'
import { PageIntro } from '../components/SiteShell'
import type { CountryCode, CountryOption } from '../countrySupport'
import type { SitePage } from '../types'

export default function AboutPage({
  countries,
  onCountryChange,
  onNavigate,
}: {
  countries: readonly CountryOption[]
  onCountryChange: (code: CountryCode) => void
  onNavigate: (page: SitePage) => void
}) {
  const live = countries.filter((c) => c.modelAvailable)
  const soon = countries.filter((c) => !c.modelAvailable)

  return (
    <main id="main-content" className="page-width content-page">
      <PageIntro
        eyebrow="About EstateIQ"
        title="Transparent multi-country property estimation."
        description="EstateIQ demonstrates end-to-end supervised regression across multiple independent real-estate markets."
      />

      <section className="about-statement">
        <span className="about-statement-mark"><Layers3 size={22} aria-hidden="true" /></span>
        <div>
          <p className="eyebrow">Architecture principle</p>
          <h2>One platform, separate country models.</h2>
          <p>
            Every supported country is backed by its own dataset, cleaning rules,
            train/validation/test separation, preprocessing pipeline, and saved
            model file routed dynamically by FastAPI through a central registry.
          </p>
        </div>
      </section>

      <div className="about-grid">
        <section className="about-block">
          <span className="about-icon"><Database size={18} aria-hidden="true" /></span>
          <h2>Live datasets ({live.length})</h2>
          <p>
            {live.map((c) => `${c.flag} ${c.name} (${c.marketScope})`).join(' · ')}.
          </p>
        </section>
        <section className="about-block">
          <span className="about-icon"><FileChartColumn size={18} aria-hidden="true" /></span>
          <h2>Methodology</h2>
          <p>
            Non-US country models use a 70% / 15% / 15% train / validation /
            untouched test split comparing Ridge Regression, HistGradientBoosting,
            Random Forest, and Extra Trees. The original US Ames model is
            preserved verbatim.
          </p>
        </section>
        <section className="about-block">
          <span className="about-icon"><Layers3 size={18} aria-hidden="true" /></span>
          <h2>Technology</h2>
          <p>
            React 19, TypeScript, Tailwind CSS v4, Recharts, Lucide, FastAPI,
            Pydantic v2, pandas, pyarrow, and scikit-learn.
          </p>
        </section>
        <section className="about-block">
          <span className="about-icon"><ShieldCheck size={18} aria-hidden="true" /></span>
          <h2>Coming soon ({soon.length})</h2>
          <p>
            {soon.map((c) => `${c.flag} ${c.name}`).join(' · ')} — awaiting
            verified, open-license property transaction CSVs with local features.
          </p>
        </section>
      </div>

      <section className="registry-table-section" aria-labelledby="registry-heading">
        <h2 id="registry-heading">Dataset provenance &amp; status</h2>
        <div className="comparison-table-wrap">
          <table className="comparison-table">
            <thead>
              <tr>
                <th scope="col">Country</th>
                <th scope="col">Status</th>
                <th scope="col">Market scope</th>
                <th scope="col">Currency</th>
                <th scope="col">Model</th>
                <th scope="col">Records</th>
              </tr>
            </thead>
            <tbody>
              {countries.map((c) => (
                <tr key={c.code} className={c.modelAvailable ? undefined : 'row-soon'}>
                  <th scope="row">
                    <button
                      type="button"
                      className="table-country-link"
                      onClick={() => {
                        onCountryChange(c.code)
                        onNavigate(c.modelAvailable ? 'insights' : 'valuation')
                      }}
                    >
                      {c.flag} {c.name}
                    </button>
                  </th>
                  <td>
                    <span className={`coverage-badge ${c.modelAvailable ? 'is-live' : ''}`}>
                      {c.modelAvailable ? 'Live' : 'Coming soon'}
                    </span>
                  </td>
                  <td>{c.marketScope}</td>
                  <td>{c.currencyCode}</td>
                  <td>{c.selectedModel ?? '—'}</td>
                  <td>{c.datasetRows ? c.datasetRows.toLocaleString('en-US') : '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <div className="content-cta">
        <div>
          <b>Explore measured country diagnostics.</b>
          <span>Compare algorithms, errors, and features across every live model.</span>
        </div>
        <div className="cta-button-group">
          <button className="button button-secondary" type="button" onClick={() => onNavigate('valuation')}>
            Estimate property value
          </button>
          <button className="button button-primary" type="button" onClick={() => onNavigate('insights')}>
            View model insights <ArrowRight size={15} aria-hidden="true" />
          </button>
        </div>
      </div>
    </main>
  )
}
