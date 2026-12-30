import { isCountryCode, type CountryCode } from './countrySupport'
import type { AreaUnit, CompletedPrediction, FormValues } from './types'

const SESSION_HISTORY_KEY = 'estateiq-prediction-history-v1'
const MAX_HISTORY_ENTRIES = 20

function isValidValuesObject(value: unknown): value is FormValues {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false
  return Object.values(value).every(
    (item) =>
      (typeof item === 'number' && Number.isFinite(item)) ||
      typeof item === 'string',
  )
}

function isValidHistoryEntry(value: unknown): value is CompletedPrediction {
  if (typeof value !== 'object' || value === null) return false
  const entry = value as Record<string, unknown>
  if (
    typeof entry.id !== 'string' ||
    typeof entry.createdAt !== 'string' ||
    typeof entry.country !== 'string' ||
    !isCountryCode(entry.country)
  ) {
    return false
  }
  const result = entry.result
  if (typeof result !== 'object' || result === null) return false
  const r = result as Record<string, unknown>
  return (
    typeof r.country_code === 'string' &&
    isCountryCode(r.country_code) &&
    typeof r.currency === 'string' &&
    typeof r.locale === 'string' &&
    typeof r.prediction === 'number' &&
    Number.isFinite(r.prediction) &&
    r.prediction >= 0 &&
    typeof r.selected_model === 'string' &&
    typeof r.note === 'string' &&
    isValidValuesObject(entry.features)
  )
}

export function createPropertyFingerprint(
  features: FormValues,
  country: CountryCode,
  areaUnit: AreaUnit | null,
): string {
  const sortedKeys = Object.keys(features).sort()
  const ordered: Record<string, unknown> = { country, areaUnit }
  for (const key of sortedKeys) {
    ordered[key] = features[key]
  }
  return JSON.stringify(ordered)
}

export function createHistoryId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID()
  }
  return `pred-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
}

export function readPredictionHistory(): {
  entries: CompletedPrediction[]
  warning: string | null
} {
  try {
    const raw = window.sessionStorage.getItem(SESSION_HISTORY_KEY)
    if (!raw) return { entries: [], warning: null }
    const parsed: unknown = JSON.parse(raw)
    if (!Array.isArray(parsed)) return { entries: [], warning: null }
    const valid = parsed.filter(isValidHistoryEntry).slice(0, MAX_HISTORY_ENTRIES)
    return { entries: valid, warning: null }
  } catch {
    return {
      entries: [],
      warning:
        'Session storage is unavailable; prediction history will only last until this page is closed.',
    }
  }
}

export function persistPredictionHistory(
  entries: CompletedPrediction[],
): string | null {
  try {
    window.sessionStorage.setItem(
      SESSION_HISTORY_KEY,
      JSON.stringify(entries.slice(0, MAX_HISTORY_ENTRIES)),
    )
    return null
  } catch {
    return 'Session storage is unavailable; prediction history will only last until this page is closed.'
  }
}

export function clearSessionPredictionHistory(): string | null {
  try {
    window.sessionStorage.removeItem(SESSION_HISTORY_KEY)
    return null
  } catch {
    return 'Session storage is unavailable; prediction history could not be cleared from browser storage.'
  }
}

export function addHistoryEntry(
  entries: CompletedPrediction[],
  next: CompletedPrediction,
): CompletedPrediction[] {
  return [next, ...entries.filter((item) => item.id !== next.id)].slice(
    0,
    MAX_HISTORY_ENTRIES,
  )
}
