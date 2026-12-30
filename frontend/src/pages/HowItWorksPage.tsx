import {
  ArrowRight,
  Database,
  Ruler,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react'
import { PageIntro } from '../components/SiteShell'
import type { CountryOption } from '../countrySupport'
import type { ModelInfo, SitePage } from '../types'

export default function HowItWorksPage({
  countries,
  info,
  onNavigate,
}: {
  countries: readonly CountryOption[]
  info: ModelInfo | null
  onNavigate: (page: SitePage) => void
}) {
  const liveCount = countries.filter((c) => c.modelAvailable).length
  const selectedModel = info?.model.selected_algorithm ?? 'the country’s selected model'

  const steps = [
    {
      number: '01',
      icon: <Database size={19} aria-hidden="true" />,
      title: 'Country-specific data & schema',
      text: `EstateIQ maintains ${liveCount} independent open datasets—never merging incompatible countries. Selecting a market automatically loads its local fields, units, and currency.`,
    },
    {
      number: '02',
      icon: <SlidersHorizontal size={19} aria-hidden="true" />,
      title: 'Leakage-free preprocessing',
      text: 'Each country fits its own imputation, scaling, and one-hot encoding strictly on its training split. Area inputs convert cleanly when a country supports both sq ft and sq m.',
    },
    {
      number: '03',
      icon: <Sparkles size={19} aria-hidden="true" />,
      title: 'Native currency valuation',
      text: `FastAPI routes the request to that market’s saved model (currently ${selectedModel}), reverses its log-target transform, and returns a genuine estimate in its native currency.`,
    },
  ]

  return (
    <main id="main-content" className="page-width content-page">
      <PageIntro
        eyebrow="The method"
        title="One registry. Independent models."
        description="Every supported country runs through its own dataset, validation split, preprocessing pipeline, and saved regression estimator."
      />
      <div className="method-steps">
        {steps.map((step) => (
          <article className="method-step" key={step.number}>
            <div className="method-step-top">
              <span className="method-number">{step.number}</span>
              <span className="method-icon">{step.icon}</span>
            </div>
            <h2>{step.title}</h2>
            <p>{step.text}</p>
          </article>
        ))}
      </div>

      <section className="method-detail">
        <div className="method-detail-copy">
          <p className="eyebrow">Strict honesty guardrails</p>
          <h2>No currency-converted US fakes.</h2>
          <p>
            Markets without a verified, open-license property transaction
            dataset (Canada, Germany, and Japan) remain marked coming soon.
            Prediction requests for unavailable countries are rejected by both
            the UI and the FastAPI backend with HTTP 422.
          </p>
        </div>
        <div className="method-detail-mark" aria-hidden="true">
          <Ruler size={30} />
        </div>
      </section>

      <div className="content-cta">
        <div>
          <b>Ready to test a live country model?</b>
          <span>Compare real property inputs and model diagnostics.</span>
        </div>
        <div className="cta-button-group">
          <button className="button button-secondary" type="button" onClick={() => onNavigate('insights')}>
            View model insights
          </button>
          <button className="button button-primary" type="button" onClick={() => onNavigate('valuation')}>
            Start valuation <ArrowRight size={15} aria-hidden="true" />
          </button>
        </div>
      </div>
    </main>
  )
}
