/**
 * Human-readable presentation labels for dataset category codes across countries.
 * API requests always send the exact raw code string/number expected by each model.
 */

const NEIGHBORHOOD_LABELS: Record<string, string> = {
  Blmngtn: 'Bloomington Heights',
  Blueste: 'Bluestem',
  BrDale: 'Briardale',
  BrkSide: 'Brookside',
  ClearCr: 'Clear Creek',
  CollgCr: 'College Creek',
  Crawfor: 'Crawford',
  Edwards: 'Edwards',
  Gilbert: 'Gilbert',
  IDOTRR: 'Iowa DOT & Rail Road',
  MeadowV: 'Meadow Village',
  Mitchel: 'Mitchell',
  NAmes: 'North Ames',
  NoRidge: 'Northridge',
  NPkVill: 'Northpark Villa',
  NridgHt: 'Northridge Heights',
  NWAmes: 'Northwest Ames',
  OldTown: 'Old Town',
  Sawyer: 'Sawyer',
  SawyerW: 'Sawyer West',
  Somerst: 'Somerset',
  StoneBr: 'Stone Brook',
  SWISU: 'South & West of ISU',
  Timber: 'Timberland',
  Veenker: 'Veenker',
}

const HOUSE_STYLE_LABELS: Record<string, string> = {
  '1Story': '1 Story',
  '1.5Fin': '1.5 Story (Finished)',
  '1.5Unf': '1.5 Story (Unfinished)',
  '2Story': '2 Story',
  '2.5Fin': '2.5 Story (Finished)',
  '2.5Unf': '2.5 Story (Unfinished)',
  SFoyer: 'Split Foyer',
  SLvl: 'Split Level',
}

const BUILDING_TYPE_LABELS: Record<string, string> = {
  '1Fam': 'Single-family detached',
  '2fmCon': 'Two-family conversion',
  Duplex: 'Duplex',
  TwnhsE: 'Townhouse end unit',
  Twnhs: 'Townhouse inside unit',
}

const GARAGE_TYPE_LABELS: Record<string, string> = {
  None: 'None (No garage)',
  '2Types': 'More than one type',
  Attchd: 'Attached to home',
  Basment: 'Basement garage',
  BuiltIn: 'Built-in (part of house)',
  CarPort: 'Carport',
  Detchd: 'Detached from home',
}

const QUALITY_LABELS: Record<string, string> = {
  None: 'None (No basement)',
  Ex: 'Excellent',
  Gd: 'Good',
  TA: 'Typical / Average',
  Fa: 'Fair',
  Po: 'Poor',
}

const LOT_SHAPE_LABELS: Record<string, string> = {
  Reg: 'Regular',
  IR1: 'Slightly irregular',
  IR2: 'Moderately irregular',
  IR3: 'Irregular',
}

const CENTRAL_AIR_LABELS: Record<string, string> = {
  Y: 'Yes',
  N: 'No',
}

const MS_SUBCLASS_LABELS: Record<number, string> = {
  20: '1-Story 1946 & newer',
  30: '1-Story 1945 & older',
  40: '1-Story with finished attic',
  45: '1.5-Story unfinished',
  50: '1.5-Story finished',
  60: '2-Story 1946 & newer',
  70: '2-Story 1945 & older',
  75: '2.5-Story all ages',
  80: 'Split or multi-level',
  85: 'Split foyer',
  90: 'Duplex (all styles & ages)',
  120: '1-Story PUD 1946 & newer',
  150: '1.5-Story PUD all ages',
  160: '2-Story PUD 1946 & newer',
  180: 'PUD multilevel / split foyer',
  190: '2-Family conversion',
}

const UK_PROPERTY_LABELS: Record<string, string> = {
  D: 'Detached',
  S: 'Semi-Detached',
  T: 'Terraced',
  F: 'Flat / Maisonette',
}

const UK_DURATION_LABELS: Record<string, string> = {
  F: 'Freehold',
  L: 'Leasehold',
}

const UK_OLD_NEW_LABELS: Record<string, string> = {
  Y: 'New build',
  N: 'Established residential',
}

const AU_TYPE_LABELS: Record<string, string> = {
  h: 'House / Cottage / Villa',
  u: 'Unit / Apartment / Duplex',
  t: 'Townhouse',
}

const FR_DEPT_LABELS: Record<string, string> = {
  '75': '75 — Paris',
  '69': '69 — Rhône (Lyon)',
  '33': '33 — Gironde (Bordeaux)',
  '31': '31 — Haute-Garonne (Toulouse)',
}

const FEATURE_LABELS: Record<string, string> = {
  // US Ames
  OverallQual: 'Overall Quality',
  OverallCond: 'Overall Condition',
  GrLivArea: 'Above-Grade Living Area',
  TotalBsmtSF: 'Total Basement Area',
  GarageCars: 'Garage Capacity',
  GarageArea: 'Garage Area',
  YearRemodAdd: 'Year Remodeled',
  YearBuilt: 'Year Built',
  FullBath: 'Full Bathrooms',
  HalfBath: 'Half Bathrooms',
  LotArea: 'Lot Area',
  BsmtFullBath: 'Basement Full Baths',
  BsmtHalfBath: 'Basement Half Baths',
  BsmtFinSF1: 'Finished Basement (Type 1)',
  BsmtExposure: 'Basement Exposure',
  Fireplaces: 'Fireplaces',
  Neighborhood: 'Neighborhood',
  KitchenQual: 'Kitchen Quality',
  // Singapore
  floor_area_sqm: 'Floor Area (sq m)',
  storey_midpoint: 'Storey Level',
  lease_commence_date: 'Lease Commence Year',
  sale_year: 'Transaction Year',
  sale_month: 'Transaction Month',
  town: 'HDB Town',
  flat_type: 'Flat Type',
  flat_model: 'Flat Model',
  // France
  surface_reelle_bati: 'Living Area (sq m)',
  nombre_pieces_principales: 'Main Rooms (pièces)',
  surface_terrain: 'Land Area (sq m)',
  code_departement: 'Department',
  nom_commune: 'Commune / Arrondissement',
  type_local: 'Property Type',
  // UK
  county: 'County / Authority',
  postcode_area: 'Postcode Area',
  property_type: 'Property Type',
  duration: 'Tenure',
  old_new: 'Build Status',
  // Australia
  Suburb: 'Suburb',
  Regionname: 'Melbourne Region',
  Type: 'Property Type',
  Distance: 'Distance from CBD (km)',
  Rooms: 'Total Rooms',
  Bathroom: 'Bathrooms',
  Car: 'Car Spaces',
  Landsize: 'Land Size (sq m)',
  BuildingArea: 'Building Area (sq m)',
  // India
  total_sqft: 'Total Area (sq ft)',
  bhk: 'Bedrooms (BHK)',
  bath: 'Bathrooms',
  balcony: 'Balconies',
  location: 'Bengaluru Locality',
  area_type: 'Area Type',
  // UAE
  area_sqm: 'Built-up Area (sq m)',
  rooms_bucket: 'Bedrooms',
  area_name_en: 'Dubai Community',
  property_type_label: 'Property Type',
  reg_type_label: 'Registration Status',
  has_parking: 'Dedicated Parking',
}

export type AmesLabelGroup =
  | 'neighborhood'
  | 'house_style'
  | 'building_type'
  | 'garage_type'
  | 'basement_quality'
  | 'kitchen_quality'
  | 'lot_shape'
  | 'central_air'
  | 'ms_subclass'

export function formatOptionLabel(
  group: AmesLabelGroup,
  value: string | number,
): string {
  if (value === 'Other / not listed') return value
  const key = String(value)
  switch (group) {
    case 'neighborhood':
      return NEIGHBORHOOD_LABELS[key] ? `${NEIGHBORHOOD_LABELS[key]} (${key})` : key
    case 'house_style':
      return HOUSE_STYLE_LABELS[key] ? `${HOUSE_STYLE_LABELS[key]} (${key})` : key
    case 'building_type':
      return BUILDING_TYPE_LABELS[key] ? `${BUILDING_TYPE_LABELS[key]} (${key})` : key
    case 'garage_type':
      return GARAGE_TYPE_LABELS[key] ? GARAGE_TYPE_LABELS[key] : key
    case 'basement_quality':
    case 'kitchen_quality':
      return QUALITY_LABELS[key] ? `${QUALITY_LABELS[key]} (${key})` : key
    case 'lot_shape':
      return LOT_SHAPE_LABELS[key] ? `${LOT_SHAPE_LABELS[key]} (${key})` : key
    case 'central_air':
      return CENTRAL_AIR_LABELS[key] ? CENTRAL_AIR_LABELS[key] : key
    case 'ms_subclass': {
      const code = Number(value)
      return MS_SUBCLASS_LABELS[code] ? `${code} — ${MS_SUBCLASS_LABELS[code]}` : key
    }
  }
}

export function formatCountryOptionLabel(
  countryCode: string,
  fieldName: string,
  value: string | number,
): string {
  const key = String(value)
  if (key === 'Other / not listed') return key
  if (countryCode === 'GB') {
    if (fieldName === 'property_type' && UK_PROPERTY_LABELS[key]) {
      return `${UK_PROPERTY_LABELS[key]} (${key})`
    }
    if (fieldName === 'duration' && UK_DURATION_LABELS[key]) {
      return `${UK_DURATION_LABELS[key]} (${key})`
    }
    if (fieldName === 'old_new' && UK_OLD_NEW_LABELS[key]) {
      return `${UK_OLD_NEW_LABELS[key]} (${key})`
    }
  }
  if (countryCode === 'AU' && fieldName === 'Type' && AU_TYPE_LABELS[key]) {
    return `${AU_TYPE_LABELS[key]} (${key})`
  }
  if (countryCode === 'FR' && fieldName === 'code_departement' && FR_DEPT_LABELS[key]) {
    return FR_DEPT_LABELS[key]
  }
  return key
}

export function formatFeatureLabel(feature: string): string {
  if (FEATURE_LABELS[feature]) return FEATURE_LABELS[feature]
  return feature
    .replace(/_/g, ' ')
    .replace(/([a-z])([A-Z])/g, '$1 $2')
    .replace(/([A-Za-z])(\d)/g, '$1 $2')
    .replace(/\b\w/g, (char) => char.toUpperCase())
}

export function formatParamLabel(name: string): string {
  const cleaned = name.replace(/^regressor__estimator__/, '').replace(/_/g, ' ')
  return cleaned.charAt(0).toUpperCase() + cleaned.slice(1)
}
