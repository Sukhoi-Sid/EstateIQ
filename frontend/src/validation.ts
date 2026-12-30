import { convertAreaValue, formatAreaUnit } from './countrySupport'
import type { AreaUnit, FieldSpec, FormOptions, FormValues } from './types'

export type FieldErrors = Record<string, string>

export type ValidationResult = {
  fieldErrors: FieldErrors
  firstInvalidField: string | null
  summary: string | null
}

type NumericRule = {
  field: string
  label: string
  min: number
  max: number
  integerOnly?: boolean
}

const US_NUMERIC_RULES: readonly NumericRule[] = [
  { field: 'living_area', label: 'Above-grade living area', min: 1, max: 2_000_000, integerOnly: true },
  { field: 'lot_area', label: 'Lot area', min: 1, max: 10_000_000, integerOnly: true },
  { field: 'basement_area', label: 'Basement area', min: 0, max: 2_000_000, integerOnly: true },
  { field: 'bedrooms', label: 'Bedrooms above grade', min: 0, max: 50, integerOnly: true },
  { field: 'full_bath', label: 'Full bathrooms', min: 0, max: 20, integerOnly: true },
  { field: 'half_bath', label: 'Half bathrooms', min: 0, max: 20, integerOnly: true },
  { field: 'basement_full_bath', label: 'Basement full bathrooms', min: 0, max: 20, integerOnly: true },
  { field: 'basement_half_bath', label: 'Basement half bathrooms', min: 0, max: 20, integerOnly: true },
  { field: 'garage_capacity', label: 'Garage capacity', min: 0, max: 20, integerOnly: true },
  { field: 'garage_area', label: 'Garage area', min: 0, max: 100_000, integerOnly: true },
  { field: 'fireplaces', label: 'Fireplaces', min: 0, max: 20, integerOnly: true },
  { field: 'overall_quality', label: 'Overall quality', min: 1, max: 10, integerOnly: true },
  { field: 'overall_condition', label: 'Overall condition', min: 1, max: 10, integerOnly: true },
  { field: 'year_built', label: 'Year built', min: 1800, max: 2100, integerOnly: true },
  { field: 'year_remodeled', label: 'Year remodeled', min: 1800, max: 2100, integerOnly: true },
  { field: 'year_sold', label: 'Reference sale year', min: 1800, max: 2100, integerOnly: true },
]

export function validatePropertyForm(
  values: FormValues,
  options: FormOptions,
): ValidationResult {
  const fieldErrors: FieldErrors = {}
  const addError = (field: string, message: string) => {
    if (!fieldErrors[field]) fieldErrors[field] = message
  }

  for (const rule of US_NUMERIC_RULES) {
    const value = Number(values[rule.field])
    if (!Number.isFinite(value)) {
      addError(rule.field, `${rule.label} is required.`)
      continue
    }
    if (rule.integerOnly && !Number.isInteger(value)) {
      addError(rule.field, `${rule.label} must be a whole number.`)
      continue
    }
    if (value < rule.min || value > rule.max) {
      addError(
        rule.field,
        `${rule.label} must be between ${rule.min.toLocaleString('en-US')} and ${rule.max.toLocaleString('en-US')}.`,
      )
    }
  }

  const yearBuilt = Number(values.year_built)
  const yearRemodeled = Number(values.year_remodeled)
  const yearSold = Number(values.year_sold)
  if (Number.isFinite(yearBuilt) && Number.isFinite(yearSold) && yearBuilt > yearSold) {
    addError('year_built', 'Year built must be no later than the reference sale year.')
  }
  if (
    Number.isFinite(yearRemodeled) &&
    Number.isFinite(yearBuilt) &&
    Number.isFinite(yearSold) &&
    (yearRemodeled < yearBuilt || yearRemodeled > yearSold)
  ) {
    addError(
      'year_remodeled',
      'Year remodeled must be between the build year and reference sale year.',
    )
  }

  const garageCap = Number(values.garage_capacity)
  const garageArea = Number(values.garage_area)
  const garageAbsent = values.garage_type === 'None'
  if (Number.isFinite(garageCap) && (garageCap === 0) !== garageAbsent) {
    if (garageCap === 0) {
      addError('garage_type', "Choose garage type 'None' when garage capacity is zero.")
    } else {
      addError('garage_capacity', 'Garage capacity must be greater than zero when a garage type is selected.')
    }
  }
  if (garageAbsent && Number.isFinite(garageArea) && garageArea !== 0) {
    addError('garage_area', 'Garage area must be zero when there is no garage.')
  }
  if (!garageAbsent && Number.isFinite(garageArea) && garageArea <= 0) {
    addError('garage_area', 'Garage area must be greater than zero when a garage is present.')
  }

  const bsmtArea = Number(values.basement_area)
  const bsmtFull = Number(values.basement_full_bath)
  const bsmtHalf = Number(values.basement_half_bath)
  const bsmtAbsent = Number.isFinite(bsmtArea) && bsmtArea === 0
  if (Number.isFinite(bsmtArea) && (values.basement_quality === 'None') !== bsmtAbsent) {
    if (bsmtAbsent) {
      addError('basement_quality', "Choose basement quality 'None' when basement area is zero.")
    } else {
      addError('basement_area', 'Basement area must be greater than zero when a basement quality is selected.')
    }
  }
  if (bsmtAbsent && Number.isFinite(bsmtFull) && bsmtFull > 0) {
    addError('basement_full_bath', 'Basement full bathrooms must be zero when there is no basement.')
  }
  if (bsmtAbsent && Number.isFinite(bsmtHalf) && bsmtHalf > 0) {
    addError('basement_half_bath', 'Basement half bathrooms must be zero when there is no basement.')
  }

  const categoricalChecks: Array<[string, string, string]> = [
    ['neighborhood', 'neighborhoods', 'Ames neighborhood'],
    ['house_style', 'house_styles', 'House style'],
    ['building_type', 'building_types', 'Building type'],
    ['garage_type', 'garage_types', 'Garage type'],
    ['basement_quality', 'basement_qualities', 'Basement quality'],
    ['kitchen_quality', 'kitchen_qualities', 'Kitchen quality'],
    ['lot_shape', 'lot_shapes', 'Lot shape'],
    ['central_air', 'central_air_options', 'Central air'],
  ]
  for (const [field, optKey, label] of categoricalChecks) {
    const allowed = (options[optKey] ?? []).map(String)
    if (allowed.length && !allowed.includes(String(values[field]))) {
      const normalized = label.startsWith('Ames ') ? label : label.toLowerCase()
      addError(field, `Select a supported ${normalized} option.`)
    }
  }
  const subclasses = (options.ms_subclasses ?? []).map(Number)
  if (subclasses.length && !subclasses.includes(Number(values.ms_subclass))) {
    addError('ms_subclass', 'Select a supported dwelling type code.')
  }

  return finalizeValidation(fieldErrors)
}

export function validateDynamicForm(
  values: FormValues,
  schema: FieldSpec[],
  options: FormOptions,
  nativeAreaUnit: AreaUnit | null,
  selectedAreaUnit: AreaUnit | null,
): ValidationResult {
  const fieldErrors: FieldErrors = {}
  const addError = (field: string, message: string) => {
    if (!fieldErrors[field]) fieldErrors[field] = message
  }

  for (const spec of schema) {
    const raw = values[spec.name]
    if (raw === undefined || raw === null || (typeof raw === 'string' && !raw.trim())) {
      if (spec.required) addError(spec.name, `${spec.label} is required.`)
      continue
    }

    if (spec.kind === 'number' || spec.kind === 'range') {
      let num = Number(raw)
      if (!Number.isFinite(num)) {
        addError(spec.name, `${spec.label} must be a valid number.`)
        continue
      }
      if (spec.is_area && nativeAreaUnit && selectedAreaUnit) {
        num = convertAreaValue(num, selectedAreaUnit, nativeAreaUnit)
      }
      if (spec.integer_only && !spec.is_area && !Number.isInteger(num)) {
        addError(spec.name, `${spec.label} must be a whole number.`)
        continue
      }
      if (spec.min_value !== null && num < spec.min_value) {
        const displayMin =
          spec.is_area && nativeAreaUnit && selectedAreaUnit
            ? `${Math.round(convertAreaValue(spec.min_value, nativeAreaUnit, selectedAreaUnit)).toLocaleString('en-US')} ${formatAreaUnit(selectedAreaUnit)}`
            : spec.min_value.toLocaleString('en-US')
        addError(spec.name, `${spec.label} must be at least ${displayMin}.`)
      } else if (spec.max_value !== null && num > spec.max_value) {
        const displayMax =
          spec.is_area && nativeAreaUnit && selectedAreaUnit
            ? `${Math.round(convertAreaValue(spec.max_value, nativeAreaUnit, selectedAreaUnit)).toLocaleString('en-US')} ${formatAreaUnit(selectedAreaUnit)}`
            : spec.max_value.toLocaleString('en-US')
        addError(spec.name, `${spec.label} must be no greater than ${displayMax}.`)
      }
    } else if (spec.kind === 'select' && spec.options_key) {
      const allowed = (options[spec.options_key] ?? []).map(String)
      if (allowed.length && !allowed.includes(String(raw))) {
        addError(spec.name, `Select a supported ${spec.label.toLowerCase()} option.`)
      }
    }
  }

  return finalizeValidation(fieldErrors)
}

function finalizeValidation(fieldErrors: FieldErrors): ValidationResult {
  const keys = Object.keys(fieldErrors)
  const firstInvalidField = keys[0] ?? null
  const summary =
    keys.length === 0
      ? null
      : keys.length === 1
        ? fieldErrors[firstInvalidField!] ?? 'Please fix the highlighted field.'
        : `Please review the ${keys.length} highlighted fields below before calculating an estimate.`
  return { fieldErrors, firstInvalidField, summary }
}
