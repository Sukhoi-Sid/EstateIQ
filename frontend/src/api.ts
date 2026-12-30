import type { CountryCode } from './countrySupport'
import type {
  ApiHealth,
  AreaUnit,
  CountriesResponse,
  FormValues,
  ModelInfo,
  PredictionResult,
} from './types'

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.replace(/\/$/, '') ??
  'http://127.0.0.1:8000'

const REQUEST_TIMEOUT_MS = 20_000

function formatErrorLocation(loc: unknown): string {
  if (!Array.isArray(loc)) return ''
  return loc
    .filter((part): part is string => typeof part === 'string' && part !== 'body')
    .map((part) =>
      part.replace(/_/g, ' ').replace(/\b\w/g, (char) => char.toUpperCase()),
    )
    .join(' → ')
}

function readErrorMessage(body: unknown, status: number): string {
  if (typeof body === 'object' && body !== null && 'detail' in body) {
    const detail = body.detail
    if (typeof detail === 'string' && detail.trim()) return detail
    if (Array.isArray(detail)) {
      const messages = detail
        .map((item) => {
          if (typeof item !== 'object' || item === null) return ''
          const msg =
            'msg' in item && typeof item.msg === 'string' ? item.msg : ''
          if (!msg) return ''
          const loc = 'loc' in item ? formatErrorLocation(item.loc) : ''
          return loc ? `${loc}: ${msg}` : msg
        })
        .filter(Boolean)
      if (messages.length) return messages.join(' ')
    }
  }
  return `The API request failed (HTTP ${status}). Please try again.`
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const controller = new AbortController()
  const timeoutId = window.setTimeout(
    () => controller.abort(),
    REQUEST_TIMEOUT_MS,
  )

  let response: Response
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      signal: controller.signal,
      headers: {
        Accept: 'application/json',
        ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
        ...init?.headers,
      },
    })
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') {
      throw new Error(
        'The prediction API timed out. Verify the FastAPI service is running and try again.',
      )
    }
    throw new Error(
      'Could not reach the prediction API. Start the FastAPI service and check VITE_API_BASE_URL.',
    )
  } finally {
    window.clearTimeout(timeoutId)
  }

  const body: unknown = await response.json().catch(() => null)
  if (!response.ok) {
    throw new Error(readErrorMessage(body, response.status))
  }
  if (body === null) {
    throw new Error(
      'The API returned an unexpected non-JSON response. Check VITE_API_BASE_URL.',
    )
  }
  return body as T
}

export function getCountries(): Promise<CountriesResponse> {
  return requestJson<CountriesResponse>('/api/countries')
}

export function getModelInfo(countryCode: CountryCode = 'US'): Promise<ModelInfo> {
  return requestJson<ModelInfo>(`/api/model-info?country=${encodeURIComponent(countryCode)}`)
}

export function getApiHealth(): Promise<ApiHealth> {
  return requestJson<ApiHealth>('/api/health')
}

export function requestPrediction(
  countryCode: CountryCode,
  features: FormValues,
  areaUnit: AreaUnit | null,
): Promise<PredictionResult> {
  return requestJson<PredictionResult>('/api/predict', {
    method: 'POST',
    body: JSON.stringify({
      country_code: countryCode,
      area_unit: areaUnit,
      features,
    }),
  })
}
