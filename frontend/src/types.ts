import type { CountryCode } from './countrySupport'

export type AreaUnit = 'sqft' | 'sqm'

export type CountrySummary = {
  code: CountryCode
  name: string
  flag: string
  currency_code: string
  currency_symbol: string
  locale: string
  market_scope: string
  native_area_unit: AreaUnit | null
  supported_area_units: AreaUnit[]
  model_available: boolean
  status: 'available' | 'coming_soon'
  selected_model: string | null
  dataset_rows: number | null
  metrics_summary: {
    mae: number
    rmse: number
    r2: number
    rmsle: number
    label: string
  } | null
  dataset_source: string | null
  dataset_url: string | null
  dataset_license: string | null
  limitation_note: string
  unavailable_reason: string | null
}

export type CountriesResponse = {
  countries: CountrySummary[]
  supported_count: number
  total_count: number
}

export type FieldSpec = {
  name: string
  label: string
  kind: 'number' | 'select' | 'range'
  group: string
  group_title: string
  group_description: string
  required: boolean
  min_value: number | null
  max_value: number | null
  step: number | null
  integer_only: boolean
  is_area: boolean
  options_key: string | null
  hint: string | null
  low_label: string | null
  high_label: string | null
}

export type FormOptions = Record<string, Array<string | number>>

export type FormValues = Record<string, string | number>

export type ModelComparison = {
  model: string
  cv_rmse_mean?: number
  cv_rmse_std?: number
  validation_rmse: number
  validation_mae: number
  validation_r2: number
  validation_rmsle?: number
}

export type FeatureImportance = {
  feature: string
  importance_mean: number
  importance_std: number
}

export type ModelDiagnostics = {
  source: string
  actual_vs_predicted_by_quintile: Array<{
    price_quintile: number
    count: number
    actual_mean: number
    predicted_mean: number
    mean_actual_minus_predicted: number
    mean_absolute_error: number
  }>
  residual_summary: {
    definition: string
    mean: number
    median: number
    underprediction_fraction: number
    quantiles: Array<{
      percentile: number
      residual: number
    }>
  }
}

export type ModelInfo = {
  country_code: CountryCode
  country_name: string
  currency: string
  currency_symbol: string
  locale: string
  market_scope: string
  native_area_unit: AreaUnit | null
  supported_area_units: AreaUnit[]
  limitation_note: string
  model: {
    selected_algorithm: string
    best_parameters: Record<string, number>
    artifact: string | null
  }
  dataset: {
    source: string
    rows: number
    train_rows?: number
    validation_rows?: number
    test_rows?: number
    predictor_count: number
    target: string
    kaggle_test_csv_used: boolean
    license?: string | null
    url?: string | null
  }
  metrics: {
    mae: number
    rmse: number
    r2: number
    rmsle: number
  }
  metrics_label: string
  selection_metric: string
  final_holdout: {
    status: string
    metrics: Record<string, number> | null
    reason: string
  }
  comparison: ModelComparison[]
  available_algorithms: string[]
  feature_importance: FeatureImportance[]
  feature_importance_note: string
  diagnostics: ModelDiagnostics
  form_schema: FieldSpec[]
  form_options: FormOptions
  form_defaults: FormValues
}

export type PredictionResult = {
  country_code: CountryCode
  country_name: string
  market_scope: string
  prediction: number
  prediction_usd?: number
  selected_model: string
  currency: string
  currency_symbol: string
  locale: string
  area_unit_used: AreaUnit | null
  metrics_summary: {
    mae: number
    rmse: number
    r2: number
    rmsle: number
    label: string
  } | null
  note: string
  is_official_valuation: false
}

export type ApiHealth = {
  status: string
  model_loaded: boolean
  selected_model: string
  available_countries?: CountryCode[]
  supported_count?: number
}

export type SitePage =
  | 'home'
  | 'valuation'
  | 'results'
  | 'how-it-works'
  | 'insights'
  | 'about'

export type CompletedPrediction = {
  id: string
  createdAt: string
  result: PredictionResult
  features: FormValues
  areaUnit: AreaUnit | null
  country: CountryCode
  labels: Record<string, string>
}
