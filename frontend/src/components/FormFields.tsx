import { ChevronDown } from 'lucide-react'
import type { ReactNode } from 'react'

export function FormGroup({
  id,
  title,
  description,
  children,
}: {
  id?: string
  title: string
  description: string
  children: ReactNode
}) {
  return (
    <fieldset className="form-group" id={id}>
      <legend>
        <span>{title}</span>
        <small>{description}</small>
      </legend>
      <div className="form-grid">{children}</div>
    </fieldset>
  )
}

export function NumberField({
  id,
  label,
  value,
  min,
  max,
  step = 1,
  hint,
  error,
  onChange,
}: {
  id: string
  label: string
  value: number
  min: number
  max: number
  step?: number
  hint?: string
  error?: string
  onChange: (value: number) => void
}) {
  const hintId = hint ? `${id}-hint` : undefined
  const errorId = error ? `${id}-error` : undefined
  const describedBy = [hintId, errorId].filter(Boolean).join(' ') || undefined

  return (
    <label className={`field ${error ? 'has-error' : ''}`} htmlFor={id}>
      <span className="field-label">
        {label}{' '}
        <span className="required-mark" aria-hidden="true">
          *
        </span>
      </span>
      <input
        id={id}
        name={id}
        type="number"
        inputMode="numeric"
        min={min}
        max={max}
        step={step}
        required
        aria-invalid={error ? true : undefined}
        aria-describedby={describedBy}
        value={Number.isFinite(value) ? value : ''}
        onChange={(event) => {
          const raw = event.currentTarget.value.trim()
          onChange(raw === '' ? Number.NaN : Number(raw))
        }}
      />
      {error && (
        <span id={errorId} className="field-error" role="alert">
          {error}
        </span>
      )}
      {hint && (
        <span id={hintId} className="field-hint">
          {hint}
        </span>
      )}
    </label>
  )
}

export type SelectOption =
  | string
  | number
  | { value: string | number; label: string }

export function SelectField({
  id,
  label,
  value,
  options,
  hint,
  error,
  onChange,
}: {
  id: string
  label: string
  value: string | number
  options: SelectOption[]
  hint?: string
  error?: string
  onChange: (value: string | number) => void
}) {
  const hintId = hint ? `${id}-hint` : undefined
  const errorId = error ? `${id}-error` : undefined
  const describedBy = [hintId, errorId].filter(Boolean).join(' ') || undefined

  return (
    <label className={`field ${error ? 'has-error' : ''}`} htmlFor={id}>
      <span className="field-label">
        {label}{' '}
        <span className="required-mark" aria-hidden="true">
          *
        </span>
      </span>
      <span className="select-wrap">
        <select
          id={id}
          name={id}
          required
          aria-invalid={error ? true : undefined}
          aria-describedby={describedBy}
          value={value}
          onChange={(event) =>
            onChange(
              typeof value === 'number'
                ? Number(event.currentTarget.value)
                : event.currentTarget.value,
            )
          }
        >
          {options.map((option) => {
            const optionValue =
              typeof option === 'object' ? option.value : option
            const optionLabel =
              typeof option === 'object' ? option.label : String(option)
            return (
              <option key={optionValue} value={optionValue}>
                {optionLabel}
              </option>
            )
          })}
        </select>
        <ChevronDown size={16} aria-hidden="true" />
      </span>
      {error && (
        <span id={errorId} className="field-error" role="alert">
          {error}
        </span>
      )}
      {hint && (
        <span id={hintId} className="field-hint">
          {hint}
        </span>
      )}
    </label>
  )
}

export function RangeField({
  id,
  label,
  value,
  lowLabel,
  highLabel,
  error,
  onChange,
}: {
  id: string
  label: string
  value: number
  lowLabel: string
  highLabel: string
  error?: string
  onChange: (value: number) => void
}) {
  const safeValue = Number.isFinite(value) ? value : 5
  const errorId = error ? `${id}-error` : undefined

  return (
    <label className={`field range-field ${error ? 'has-error' : ''}`} htmlFor={id}>
      <span className="range-heading">
        <span className="field-label">
          {label}{' '}
          <span className="required-mark" aria-hidden="true">
            *
          </span>
        </span>
        <b>{safeValue} / 10</b>
      </span>
      <input
        id={id}
        name={id}
        type="range"
        min={1}
        max={10}
        step={1}
        aria-invalid={error ? true : undefined}
        aria-describedby={errorId}
        value={safeValue}
        onChange={(event) => onChange(Number(event.currentTarget.value))}
      />
      <span className="range-hint">
        <span>{lowLabel}</span>
        <span>{highLabel}</span>
      </span>
      {error && (
        <span id={errorId} className="field-error" role="alert">
          {error}
        </span>
      )}
    </label>
  )
}
