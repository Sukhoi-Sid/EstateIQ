import {
  ArrowRight,
  BadgeCheck,
  CircleHelp,
  LoaderCircle,
  MapPin,
  RotateCcw,
} from 'lucide-react'
import { useRef, useState, type FormEvent } from 'react'
import { formatCountryOptionLabel, formatOptionLabel } from '../amesLabels'
import {
  FormGroup,
  NumberField,
  RangeField,
  SelectField,
} from '../components/FormFields'
import { PageIntro } from '../components/SiteShell'
import {
  convertAreaValue,
  formatAreaUnit,
  getCountryOption,
  type CountryCode,
  type CountryOption,
} from '../countrySupport'
import type {
  AreaUnit,
  FieldSpec,
  FormValues,
  ModelInfo,
  SitePage,
} from '../types'
import {
  validateDynamicForm,
  validatePropertyForm,
  type FieldErrors,
} from '../validation'

export default function ValuationPage({
  info,
  loading,
  selectedCountry,
  countries,
  countryStorageWarning,
  seed,
  onCountryChange,
  onPredict,
  onNavigate,
}: {
  info: ModelInfo | null
  loading: boolean
  selectedCountry: CountryCode
  countries: readonly CountryOption[]
  countryStorageWarning: string | null
  seed: {
    country: CountryCode
    features: FormValues
    areaUnit: AreaUnit | null
    revision: number
  } | null
  onCountryChange: (country: CountryCode) => void
  onPredict: (
    features: FormValues,
    country: CountryCode,
    areaUnit: AreaUnit | null,
    labels: Record<string, string>,
  ) => Promise<void>
  onNavigate: (page: SitePage) => void
}) {
  const market = getCountryOption(selectedCountry, countries)
  const initialUnit: AreaUnit | null =
    seed?.areaUnit ?? market.nativeAreaUnit ?? market.supportedAreaUnits[0] ?? null

  const [areaUnit, setAreaUnit] = useState<AreaUnit | null>(initialUnit)
  const [formState, setFormState] = useState<FormValues | null>(
    () => seed?.features ?? null,
  )
  const [fieldErrors, setFieldErrors] = useState<FieldErrors>({})
  const [formError, setFormError] = useState<string | null>(null)
  const [requestError, setRequestError] = useState<string | null>(null)
  const [statusMessage, setStatusMessage] = useState<string | null>(
    seed ? 'Loaded property details from your session history.' : null,
  )
  const [submitting, setSubmitting] = useState(false)
  const inFlightRef = useRef(false)

  const form = formState ?? info?.form_defaults ?? null
  const isUS = selectedCountry === 'US'
  const unsupported = !market.modelAvailable
  const activeUnit: AreaUnit | null =
    market.nativeAreaUnit ? (areaUnit ?? market.nativeAreaUnit) : null

  function updateField(field: string, value: string | number) {
    setFormState((current) => {
      const base = current ?? info?.form_defaults
      if (!base) return null
      const next: FormValues = { ...base, [field]: value }
      if (isUS) {
        if (field === 'garage_type' && value === 'None') {
          next.garage_capacity = 0
          next.garage_area = 0
          setStatusMessage('Garage capacity and area set to 0 because garage type is None.')
        } else if (field === 'basement_quality' && value === 'None') {
          next.basement_area = 0
          next.basement_full_bath = 0
          next.basement_half_bath = 0
          setStatusMessage('Basement area and bathrooms set to 0 because basement quality is None.')
        } else {
          setStatusMessage(null)
        }
      } else {
        setStatusMessage(null)
      }
      return next
    })
    setFieldErrors((current) => {
      if (!Object.keys(current).length) return current
      const next = { ...current }
      delete next[field]
      if (isUS) {
        if (field === 'garage_type' || field === 'garage_capacity' || field === 'garage_area') {
          delete next.garage_type
          delete next.garage_capacity
          delete next.garage_area
        }
        if (
          field === 'basement_quality' ||
          field === 'basement_area' ||
          field === 'basement_full_bath' ||
          field === 'basement_half_bath'
        ) {
          delete next.basement_quality
          delete next.basement_area
          delete next.basement_full_bath
          delete next.basement_half_bath
        }
        if (field === 'year_built' || field === 'year_remodeled' || field === 'year_sold') {
          delete next.year_built
          delete next.year_remodeled
          delete next.year_sold
        }
      }
      return next
    })
    setFormError(null)
    setRequestError(null)
  }

  function handleUnitChange(nextUnit: AreaUnit) {
    if (!activeUnit || nextUnit === activeUnit || !info || !form) return
    const areaFields = isUS
      ? ['living_area', 'lot_area', 'basement_area', 'garage_area']
      : info.form_schema.filter((f) => f.is_area).map((f) => f.name)

    setFormState((current) => {
      const base = current ?? info.form_defaults
      const next: FormValues = { ...base }
      for (const name of areaFields) {
        const val = Number(next[name])
        if (Number.isFinite(val)) {
          next[name] = Math.round(convertAreaValue(val, activeUnit, nextUnit))
        }
      }
      return next
    })
    setAreaUnit(nextUnit)
    setStatusMessage(`Converted area fields to ${formatAreaUnit(nextUnit)}.`)
  }

  function resetToDefaults() {
    if (!info) return
    setFormState({ ...info.form_defaults })
    setAreaUnit(market.nativeAreaUnit)
    setFieldErrors({})
    setFormError(null)
    setRequestError(null)
    setStatusMessage(`Form reset to ${market.name} training-data defaults.`)
  }

  function jumpToSection(sectionId: string) {
    document.getElementById(sectionId)?.scrollIntoView({
      behavior: 'smooth',
      block: 'start',
    })
  }

  function focusField(field: string) {
    window.requestAnimationFrame(() => {
      const element = document.getElementById(field)
      if (element) {
        element.scrollIntoView({ behavior: 'smooth', block: 'center' })
        element.focus({ preventScroll: true })
      }
    })
  }

  function buildSummaryLabels(values: FormValues): Record<string, string> {
    if (!info) return {}
    if (isUS) {
      return {
        Location: formatOptionLabel('neighborhood', String(values.neighborhood)),
        'Living area': `${Number(values.living_area).toLocaleString(market.locale)} sq ft`,
        'Lot area': `${Number(values.lot_area).toLocaleString(market.locale)} sq ft`,
        Bedrooms: String(values.bedrooms),
        Bathrooms: `${values.full_bath} full · ${values.half_bath} half`,
        'Quality / condition': `${values.overall_quality} / 10 · ${values.overall_condition} / 10`,
        'Year built / remodeled': `${values.year_built} · ${values.year_remodeled}`,
        'House style': formatOptionLabel('house_style', String(values.house_style)),
        'Building type': formatOptionLabel('building_type', String(values.building_type)),
        Basement: `${Number(values.basement_area).toLocaleString(market.locale)} sq ft · ${formatOptionLabel('basement_quality', String(values.basement_quality))}`,
        Garage: `${values.garage_capacity} cars · ${Number(values.garage_area).toLocaleString(market.locale)} sq ft`,
        Kitchen: formatOptionLabel('kitchen_quality', String(values.kitchen_quality)),
      }
    }
    const labels: Record<string, string> = {}
    for (const spec of info.form_schema) {
      const raw = values[spec.name]
      if (spec.kind === 'select') {
        labels[spec.label] = formatCountryOptionLabel(
          selectedCountry,
          spec.name,
          raw,
        )
      } else if (spec.is_area && activeUnit) {
        labels[spec.label] = `${Number(raw).toLocaleString(market.locale)} ${formatAreaUnit(activeUnit)}`
      } else {
        labels[spec.label] = String(raw)
      }
    }
    return labels
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!form || !info || inFlightRef.current) return

    if (unsupported) {
      setFormError(
        market.unavailableReason ??
          `No ${market.name}-specific model is available yet.`,
      )
      return
    }

    const validation = isUS
      ? validatePropertyForm(form, info.form_options)
      : validateDynamicForm(
          form,
          info.form_schema,
          info.form_options,
          info.native_area_unit,
          activeUnit,
        )
    if (validation.summary) {
      setFieldErrors(validation.fieldErrors)
      setFormError(validation.summary)
      setStatusMessage(null)
      if (validation.firstInvalidField) focusField(validation.firstInvalidField)
      return
    }

    inFlightRef.current = true
    setSubmitting(true)
    setFieldErrors({})
    setFormError(null)
    setRequestError(null)
    setStatusMessage(null)
    try {
      await onPredict(form, selectedCountry, activeUnit, buildSummaryLabels(form))
    } catch (error) {
      setRequestError(
        error instanceof Error
          ? error.message
          : 'The estimate could not be completed. Please try again.',
      )
    } finally {
      inFlightRef.current = false
      setSubmitting(false)
    }
  }

  if (loading || (!unsupported && (!info || !form))) {
    return (
      <main id="main-content" className="page-width content-page">
        <PageIntro
          eyebrow="Property valuation"
          title="A thoughtful estimate starts with local details."
          description={`Loading ${market.name}'s trained model inputs and defaults…`}
        />
        <div className="state-panel" role="status">
          <LoaderCircle className="spin" size={20} aria-hidden="true" />
          Loading {market.name} valuation form…
        </div>
      </main>
    )
  }

  const options = info?.form_options ?? {}
  const garageMismatch =
    isUS &&
    form &&
    ((Number(form.garage_capacity) === 0 && form.garage_type !== 'None') ||
      (Number(form.garage_capacity) === 0 && Number(form.garage_area) !== 0))
  const basementMismatch =
    isUS &&
    form &&
    Number(form.basement_area) === 0 &&
    (form.basement_quality !== 'None' ||
      Number(form.basement_full_bath) > 0 ||
      Number(form.basement_half_bath) > 0)

  // Group dynamic schema fields for non-US countries
  const dynamicGroups: Array<{
    id: string
    title: string
    description: string
    fields: FieldSpec[]
  }> = []
  if (!isUS && info) {
    const byId = new Map<string, typeof dynamicGroups[number]>()
    for (const spec of info.form_schema) {
      let group = byId.get(spec.group)
      if (!group) {
        group = {
          id: `section-${spec.group}`,
          title: spec.group_title,
          description: spec.group_description,
          fields: [],
        }
        byId.set(spec.group, group)
        dynamicGroups.push(group)
      }
      group.fields.push(spec)
    }
  }

  const supportedCountries = countries.filter((c) => c.modelAvailable)

  return (
    <main id="main-content" className="page-width content-page valuation-page">
      <PageIntro
        eyebrow="Property valuation"
        title={unsupported ? `${market.name} is coming soon.` : `Value a home in ${market.name}.`}
        description={
          unsupported
            ? 'We only generate estimates using verified country-specific models—never converted US prices.'
            : `Guided by the ${market.marketScope} dataset and formatted in ${market.currencyCode} (${market.currencySymbol}).`
        }
      >
        <div className="market-selector">
          {countryStorageWarning && (
            <p className="storage-warning" role="status">
              {countryStorageWarning}
            </p>
          )}
          <label htmlFor="market-country">
            <span>Country / model coverage</span>
            <select
              id="market-country"
              value={selectedCountry}
              onChange={(event) => {
                onCountryChange(event.currentTarget.value as CountryCode)
                setFormError(null)
                setRequestError(null)
              }}
            >
              {countries.map((country) => (
                <option key={country.code} value={country.code}>
                  {country.flag} {country.name} — {country.currencyCode} ({country.currencySymbol})
                  {country.modelAvailable ? ` · ${country.marketScope}` : ' · coming soon'}
                </option>
              ))}
            </select>
          </label>
          <div className={`currency-note ${unsupported ? 'is-unsupported' : ''}`}>
            {unsupported ? (
              <CircleHelp size={17} aria-hidden="true" />
            ) : (
              <BadgeCheck size={17} aria-hidden="true" />
            )}
            <span>
              {unsupported
                ? `Currency: ${market.currencyCode} (${market.currencySymbol}). Verified open dataset not yet integrated.`
                : `Model coverage: ${market.marketScope} · Output currency: ${market.currencyCode} (${market.currencySymbol})`}
            </span>
          </div>
        </div>
      </PageIntro>

      {unsupported ? (
        <section className="unsupported-market" role="status">
          <MapPin size={22} aria-hidden="true" />
          <div>
            <h2>No verified training model is available for {market.name} yet.</h2>
            <p>
              {market.unavailableReason ??
                `We do not convert foreign model estimates into ${market.currencyCode}.`}
            </p>
            <div className="supported-jump-row">
              <span>Try a live country model:</span>
              {supportedCountries.map((c) => (
                <button
                  key={c.code}
                  className="button button-secondary button-compact"
                  type="button"
                  onClick={() => onCountryChange(c.code)}
                >
                  {c.flag} {c.name} ({c.currencyCode})
                </button>
              ))}
            </div>
          </div>
        </section>
      ) : (
        info &&
        form && (
          <div className="valuation-layout">
            <form
              className="property-form"
              onSubmit={submit}
              noValidate
              aria-busy={submitting}
            >
              <div className="form-topline">
                <div>
                  <p className="eyebrow">
                    {market.flag} {market.marketScope}
                  </p>
                  <h2>Property profile</h2>
                </div>
                <div className="form-topline-controls">
                  {market.nativeAreaUnit && market.supportedAreaUnits.length > 1 && activeUnit && (
                    <div className="metric-toggle" role="group" aria-label="Area measurement unit">
                      {market.supportedAreaUnits.map((unit) => (
                        <button
                          key={unit}
                          type="button"
                          aria-pressed={activeUnit === unit}
                          className={activeUnit === unit ? 'is-active' : undefined}
                          onClick={() => handleUnitChange(unit)}
                        >
                          {formatAreaUnit(unit)}
                        </button>
                      ))}
                    </div>
                  )}
                  <div className="form-jump-links" aria-label="Jump to form section">
                    {isUS ? (
                      <>
                        <button type="button" onClick={() => jumpToSection('section-overview')}>Overview</button>
                        <button type="button" onClick={() => jumpToSection('section-construction')}>Construction</button>
                        <button type="button" onClick={() => jumpToSection('section-features')}>Features</button>
                      </>
                    ) : (
                      dynamicGroups.map((g) => (
                        <button key={g.id} type="button" onClick={() => jumpToSection(g.id)}>
                          {g.title.replace(/^[A-Z]\.\s*/, '').split(' ')[0]}
                        </button>
                      ))
                    )}
                  </div>
                </div>
              </div>

              <p className="form-note">
                Defaults are calculated from the {market.name} training split.
                Replace them with the property&apos;s known details.
              </p>

              {statusMessage && (
                <div className="form-status" role="status">
                  {statusMessage}
                </div>
              )}

              {isUS ? (
                <>
                  <FormGroup
                    id="section-overview"
                    title="A. Property overview"
                    description="Size, layout, and overall condition"
                  >
                    <NumberField id="living_area" label="Above-grade living area" value={Number(form.living_area)} min={1} max={2_000_000} hint="Square feet" error={fieldErrors.living_area} onChange={(v) => updateField('living_area', v)} />
                    <NumberField id="lot_area" label="Lot area" value={Number(form.lot_area)} min={1} max={10_000_000} hint="Square feet" error={fieldErrors.lot_area} onChange={(v) => updateField('lot_area', v)} />
                    <NumberField id="bedrooms" label="Bedrooms above grade" value={Number(form.bedrooms)} min={0} max={50} error={fieldErrors.bedrooms} onChange={(v) => updateField('bedrooms', v)} />
                    <NumberField id="full_bath" label="Full bathrooms" value={Number(form.full_bath)} min={0} max={20} error={fieldErrors.full_bath} onChange={(v) => updateField('full_bath', v)} />
                    <NumberField id="half_bath" label="Half bathrooms" value={Number(form.half_bath)} min={0} max={20} error={fieldErrors.half_bath} onChange={(v) => updateField('half_bath', v)} />
                    <RangeField id="overall_quality" label="Overall quality" value={Number(form.overall_quality)} lowLabel="Basic" highLabel="Excellent" error={fieldErrors.overall_quality} onChange={(v) => updateField('overall_quality', v)} />
                    <RangeField id="overall_condition" label="Overall condition" value={Number(form.overall_condition)} lowLabel="Poor" highLabel="Excellent" error={fieldErrors.overall_condition} onChange={(v) => updateField('overall_condition', v)} />
                  </FormGroup>

                  <FormGroup
                    id="section-construction"
                    title="B. Construction details"
                    description="Age, style, and location"
                  >
                    <NumberField id="year_built" label="Year built" value={Number(form.year_built)} min={1800} max={2100} error={fieldErrors.year_built} onChange={(v) => updateField('year_built', v)} />
                    <NumberField id="year_remodeled" label="Year remodeled" value={Number(form.year_remodeled)} min={1800} max={2100} hint="Use build year if not remodeled" error={fieldErrors.year_remodeled} onChange={(v) => updateField('year_remodeled', v)} />
                    <NumberField id="year_sold" label="Reference sale year" value={Number(form.year_sold)} min={1800} max={2100} hint="Historical training data" error={fieldErrors.year_sold} onChange={(v) => updateField('year_sold', v)} />
                    <SelectField id="house_style" label="House style" value={String(form.house_style)} options={(options.house_styles ?? []).map((code) => ({ value: code, label: formatOptionLabel('house_style', code) }))} error={fieldErrors.house_style} onChange={(v) => updateField('house_style', String(v))} />
                    <SelectField id="building_type" label="Building type" value={String(form.building_type)} options={(options.building_types ?? []).map((code) => ({ value: code, label: formatOptionLabel('building_type', code) }))} error={fieldErrors.building_type} onChange={(v) => updateField('building_type', String(v))} />
                    <SelectField id="neighborhood" label="Ames neighborhood" value={String(form.neighborhood)} options={(options.neighborhoods ?? []).map((code) => ({ value: code, label: formatOptionLabel('neighborhood', code) }))} error={fieldErrors.neighborhood} onChange={(v) => updateField('neighborhood', String(v))} />
                    <SelectField id="ms_subclass" label="Dwelling type code" value={Number(form.ms_subclass)} options={(options.ms_subclasses ?? []).map((code) => ({ value: Number(code), label: formatOptionLabel('ms_subclass', code) }))} error={fieldErrors.ms_subclass} onChange={(v) => updateField('ms_subclass', Number(v))} />
                  </FormGroup>

                  <FormGroup
                    id="section-features"
                    title="C. Additional features"
                    description="Basement, garage, and other supported details"
                  >
                    <NumberField id="basement_area" label="Basement area" value={Number(form.basement_area)} min={0} max={2_000_000} hint="Square feet; 0 if no basement" error={fieldErrors.basement_area} onChange={(v) => updateField('basement_area', v)} />
                    <SelectField id="basement_quality" label="Basement quality" value={String(form.basement_quality)} options={(options.basement_qualities ?? []).map((code) => ({ value: code, label: formatOptionLabel('basement_quality', code) }))} error={fieldErrors.basement_quality} onChange={(v) => updateField('basement_quality', String(v))} />
                    <NumberField id="basement_full_bath" label="Basement full bathrooms" value={Number(form.basement_full_bath)} min={0} max={20} error={fieldErrors.basement_full_bath} onChange={(v) => updateField('basement_full_bath', v)} />
                    <NumberField id="basement_half_bath" label="Basement half bathrooms" value={Number(form.basement_half_bath)} min={0} max={20} error={fieldErrors.basement_half_bath} onChange={(v) => updateField('basement_half_bath', v)} />
                    <NumberField id="garage_capacity" label="Garage capacity" value={Number(form.garage_capacity)} min={0} max={20} hint="Number of cars; 0 if no garage" error={fieldErrors.garage_capacity} onChange={(v) => updateField('garage_capacity', v)} />
                    <NumberField id="garage_area" label="Garage area" value={Number(form.garage_area)} min={0} max={100_000} hint="Square feet; 0 if no garage" error={fieldErrors.garage_area} onChange={(v) => updateField('garage_area', v)} />
                    <SelectField id="garage_type" label="Garage type" value={String(form.garage_type)} options={(options.garage_types ?? []).map((code) => ({ value: code, label: formatOptionLabel('garage_type', code) }))} error={fieldErrors.garage_type} onChange={(v) => updateField('garage_type', String(v))} />
                    <SelectField id="kitchen_quality" label="Kitchen quality" value={String(form.kitchen_quality)} options={(options.kitchen_qualities ?? []).map((code) => ({ value: code, label: formatOptionLabel('kitchen_quality', code) }))} error={fieldErrors.kitchen_quality} onChange={(v) => updateField('kitchen_quality', String(v))} />
                    <SelectField id="lot_shape" label="Lot shape" value={String(form.lot_shape)} options={(options.lot_shapes ?? []).map((code) => ({ value: code, label: formatOptionLabel('lot_shape', code) }))} error={fieldErrors.lot_shape} onChange={(v) => updateField('lot_shape', String(v))} />
                    <SelectField id="central_air" label="Central air" value={String(form.central_air)} options={(options.central_air_options ?? []).map((code) => ({ value: code, label: formatOptionLabel('central_air', code) }))} error={fieldErrors.central_air} onChange={(v) => updateField('central_air', String(v))} />
                    <NumberField id="fireplaces" label="Fireplaces" value={Number(form.fireplaces)} min={0} max={20} error={fieldErrors.fireplaces} onChange={(v) => updateField('fireplaces', v)} />
                  </FormGroup>
                </>
              ) : (
                dynamicGroups.map((group) => (
                  <FormGroup
                    key={group.id}
                    id={group.id}
                    title={group.title}
                    description={group.description}
                  >
                    {group.fields.map((spec) => {
                      if (spec.kind === 'select') {
                        const rawOpts = options[spec.options_key ?? ''] ?? []
                        return (
                          <SelectField
                            key={spec.name}
                            id={spec.name}
                            label={spec.label}
                            value={String(form[spec.name] ?? '')}
                            options={rawOpts.map((code) => ({
                              value: String(code),
                              label: formatCountryOptionLabel(selectedCountry, spec.name, code),
                            }))}
                            hint={spec.hint ?? undefined}
                            error={fieldErrors[spec.name]}
                            onChange={(val) => updateField(spec.name, String(val))}
                          />
                        )
                      }
                      const displayLabel =
                        spec.is_area && activeUnit
                          ? `${spec.label} (${formatAreaUnit(activeUnit)})`
                          : spec.label
                      const displayMin =
                        spec.is_area && spec.min_value !== null && info.native_area_unit && activeUnit
                          ? Math.floor(convertAreaValue(spec.min_value, info.native_area_unit, activeUnit))
                          : (spec.min_value ?? 0)
                      const displayMax =
                        spec.is_area && spec.max_value !== null && info.native_area_unit && activeUnit
                          ? Math.ceil(convertAreaValue(spec.max_value, info.native_area_unit, activeUnit))
                          : (spec.max_value ?? 1_000_000)
                      return (
                        <NumberField
                          key={spec.name}
                          id={spec.name}
                          label={displayLabel}
                          value={Number(form[spec.name])}
                          min={displayMin}
                          max={displayMax}
                          step={spec.is_area ? 1 : (spec.step ?? 1)}
                          hint={spec.hint ?? undefined}
                          error={fieldErrors[spec.name]}
                          onChange={(val) => updateField(spec.name, val)}
                        />
                      )
                    })}
                  </FormGroup>
                ))
              )}

              {(formError || requestError) && (
                <div className="form-alert" role="alert">
                  <CircleHelp size={17} aria-hidden="true" />
                  <div className="form-alert-body">
                    <span>{formError ?? requestError}</span>
                    {(garageMismatch || basementMismatch) && (
                      <div className="form-alert-actions">
                        {garageMismatch && (
                          <button type="button" className="inline-fix-button" onClick={() => updateField('garage_type', 'None')}>
                            Set garage to none
                          </button>
                        )}
                        {basementMismatch && (
                          <button type="button" className="inline-fix-button" onClick={() => updateField('basement_quality', 'None')}>
                            Set basement to none
                          </button>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              )}

              <div className="form-submit">
                <span>
                  <span className="required-mark">*</span> Required · Predictions use the independent {market.name} model.
                </span>
                <div className="form-submit-actions">
                  <button
                    className="button button-secondary"
                    type="button"
                    disabled={submitting}
                    onClick={resetToDefaults}
                  >
                    <RotateCcw size={14} aria-hidden="true" /> Reset defaults
                  </button>
                  <button
                    className="button button-primary"
                    type="submit"
                    disabled={submitting}
                  >
                    {submitting ? (
                      <>
                        <LoaderCircle className="spin" size={16} aria-hidden="true" /> Calculating…
                      </>
                    ) : (
                      <>
                        Estimate in {market.currencyCode} <ArrowRight size={16} aria-hidden="true" />
                      </>
                    )}
                  </button>
                </div>
              </div>
            </form>

            <aside className="valuation-aside">
              <div className="aside-note">
                <p className="eyebrow">Market scope</p>
                <h2>{market.marketScope}</h2>
                <p>{info.limitation_note}</p>
                <div className="aside-data-line">
                  <MapPin size={15} aria-hidden="true" /> {market.name} <span>·</span> {market.currencyCode}
                </div>
              </div>
              <div className="aside-note aside-note-soft">
                <p className="eyebrow">Model evidence</p>
                <p>
                  Algorithm: <b>{info.model.selected_algorithm}</b>
                  <br />
                  Dataset: {info.dataset.rows.toLocaleString('en-US')} records
                  <br />
                  R² score: <b>{info.metrics.r2.toFixed(3)}</b>
                </p>
                <button
                  className="text-link aside-link"
                  type="button"
                  onClick={() => onNavigate('insights')}
                >
                  Inspect {market.name} insights <ArrowRight size={13} aria-hidden="true" />
                </button>
              </div>
              <p className="aside-disclaimer">
                An estimate for informational use only. Not an appraisal,
                lending decision, or offer to buy or sell.
              </p>
            </aside>
          </div>
        )
      )}
    </main>
  )
}
