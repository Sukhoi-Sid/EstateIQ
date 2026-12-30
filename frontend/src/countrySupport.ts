import type { AreaUnit, CountrySummary } from './types'

export type CountryCode =
  | 'US'
  | 'IN'
  | 'GB'
  | 'CA'
  | 'AU'
  | 'DE'
  | 'FR'
  | 'AE'
  | 'JP'
  | 'SG'

export type CountryOption = {
  code: CountryCode
  name: string
  flag: string
  currencyCode: string
  currencySymbol: string
  locale: string
  marketScope: string
  modelAvailable: boolean
  supportedAreaUnits: AreaUnit[]
  nativeAreaUnit: AreaUnit | null
  limitationNote?: string
  unavailableReason?: string | null
  datasetRows?: number | null
  selectedModel?: string | null
  datasetSource?: string | null
  datasetLicense?: string | null
}

export const COUNTRY_OPTIONS: readonly CountryOption[] = [
  { code: 'US', name: 'United States', flag: '🇺🇸', currencyCode: 'USD', currencySymbol: '$', locale: 'en-US', marketScope: 'Ames, Iowa', modelAvailable: true, supportedAreaUnits: ['sqft'], nativeAreaUnit: 'sqft' },
  { code: 'IN', name: 'India', flag: '🇮🇳', currencyCode: 'INR', currencySymbol: '₹', locale: 'en-IN', marketScope: 'Bengaluru, Karnataka', modelAvailable: false, supportedAreaUnits: ['sqft', 'sqm'], nativeAreaUnit: 'sqft' },
  { code: 'GB', name: 'United Kingdom', flag: '🇬🇧', currencyCode: 'GBP', currencySymbol: '£', locale: 'en-GB', marketScope: 'England & Wales', modelAvailable: false, supportedAreaUnits: ['sqft', 'sqm'], nativeAreaUnit: null },
  { code: 'CA', name: 'Canada', flag: '🇨🇦', currencyCode: 'CAD', currencySymbol: 'C$', locale: 'en-CA', marketScope: 'Coming soon', modelAvailable: false, supportedAreaUnits: ['sqft', 'sqm'], nativeAreaUnit: 'sqft' },
  { code: 'AU', name: 'Australia', flag: '🇦🇺', currencyCode: 'AUD', currencySymbol: 'A$', locale: 'en-AU', marketScope: 'Melbourne, Victoria', modelAvailable: false, supportedAreaUnits: ['sqm'], nativeAreaUnit: 'sqm' },
  { code: 'DE', name: 'Germany', flag: '🇩🇪', currencyCode: 'EUR', currencySymbol: '€', locale: 'de-DE', marketScope: 'Coming soon', modelAvailable: false, supportedAreaUnits: ['sqm'], nativeAreaUnit: 'sqm' },
  { code: 'FR', name: 'France', flag: '🇫🇷', currencyCode: 'EUR', currencySymbol: '€', locale: 'fr-FR', marketScope: 'Paris, Lyon, Bordeaux & Toulouse', modelAvailable: false, supportedAreaUnits: ['sqm'], nativeAreaUnit: 'sqm' },
  { code: 'AE', name: 'United Arab Emirates', flag: '🇦🇪', currencyCode: 'AED', currencySymbol: 'د.إ', locale: 'en-AE', marketScope: 'Dubai (DLD)', modelAvailable: false, supportedAreaUnits: ['sqm', 'sqft'], nativeAreaUnit: 'sqm' },
  { code: 'JP', name: 'Japan', flag: '🇯🇵', currencyCode: 'JPY', currencySymbol: '¥', locale: 'ja-JP', marketScope: 'Coming soon', modelAvailable: false, supportedAreaUnits: ['sqm'], nativeAreaUnit: 'sqm' },
  { code: 'SG', name: 'Singapore', flag: '🇸🇬', currencyCode: 'SGD', currencySymbol: 'S$', locale: 'en-SG', marketScope: 'Singapore (HDB Resale)', modelAvailable: false, supportedAreaUnits: ['sqm', 'sqft'], nativeAreaUnit: 'sqm' },
]

export const SQFT_PER_SQM = 10.763910416709722

const SESSION_COUNTRY_KEY = 'estateiq-country'

export function mapCountrySummaries(summaries: CountrySummary[]): CountryOption[] {
  return summaries.map((item) => ({
    code: item.code,
    name: item.name,
    flag: item.flag,
    currencyCode: item.currency_code,
    currencySymbol: item.currency_symbol,
    locale: item.locale,
    marketScope: item.market_scope,
    modelAvailable: item.model_available,
    supportedAreaUnits: item.supported_area_units,
    nativeAreaUnit: item.native_area_unit,
    limitationNote: item.limitation_note,
    unavailableReason: item.unavailable_reason,
    datasetRows: item.dataset_rows,
    selectedModel: item.selected_model,
    datasetSource: item.dataset_source,
    datasetLicense: item.dataset_license,
  }))
}

export function getCountryOption(
  code: CountryCode,
  list: readonly CountryOption[] = COUNTRY_OPTIONS,
): CountryOption {
  return list.find((country) => country.code === code) ?? COUNTRY_OPTIONS[0]
}

export function isCountryCode(value: string): value is CountryCode {
  return COUNTRY_OPTIONS.some((country) => country.code === value)
}

export function formatCurrency(
  value: number,
  code: CountryCode,
  decimals = 0,
): string {
  const country = getCountryOption(code)
  return formatCurrencyByMeta(value, country.currencyCode, country.locale, decimals)
}

export function formatCurrencyByMeta(
  value: number,
  currencyCode: string,
  locale: string,
  decimals = 0,
): string {
  return new Intl.NumberFormat(locale, {
    style: 'currency',
    currency: currencyCode,
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(value)
}

export function formatNumber(value: number, code: CountryCode): string {
  const country = getCountryOption(code)
  return new Intl.NumberFormat(country.locale, {
    maximumFractionDigits: 1,
  }).format(value)
}

export function convertAreaValue(
  value: number,
  from: AreaUnit,
  to: AreaUnit,
): number {
  if (from === to) return value
  if (from === 'sqft' && to === 'sqm') return value / SQFT_PER_SQM
  return value * SQFT_PER_SQM
}

export function formatAreaUnit(unit: AreaUnit): string {
  return unit === 'sqft' ? 'sq ft' : 'sq m'
}

export function readSessionCountry(): {
  country: CountryCode
  warning: string | null
} {
  try {
    const stored = window.sessionStorage.getItem(SESSION_COUNTRY_KEY)
    return {
      country: stored && isCountryCode(stored) ? stored : 'US',
      warning: null,
    }
  } catch {
    return {
      country: 'US',
      warning: 'Session storage is unavailable; your country choice will only last until this page is closed.',
    }
  }
}

export function persistSessionCountry(code: CountryCode): string | null {
  try {
    window.sessionStorage.setItem(SESSION_COUNTRY_KEY, code)
    return null
  } catch {
    return 'Session storage is unavailable; your country choice will only last until this page is closed.'
  }
}
