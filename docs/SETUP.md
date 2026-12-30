# EstateIQ Local Setup Guide (Windows)

## Prerequisites
- Windows 10/11 with PowerShell
- Python **3.12**
- Node.js **20+ LTS** (verified with `v26.15.1`)

## 1. Python Environment & Dependencies
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 2. Environment Files (Optional Overrides)
```powershell
Copy-Item .env.example .env
Copy-Item frontend\.env.example frontend\.env
```
- `ESTATEIQ_CORS_ORIGINS` (backend): defaults to `http://localhost:5173,http://127.0.0.1:5173`.
- `VITE_API_BASE_URL` (frontend): defaults to `http://127.0.0.1:8000`.

## 3. Frontend Dependencies
```powershell
Set-Location frontend
npm install
Set-Location ..
```

## 4. Download Datasets & Train Models (Only When Not Already Present)
```powershell
# US Ames Housing (preserved pipeline)
.\.venv\Scripts\python.exe scripts\download_data.py
.\.venv\Scripts\python.exe src\train.py
.\.venv\Scripts\python.exe src\evaluate.py

# Multi-country datasets & models (SG, FR, GB, AU, IN, AE)
.\.venv\Scripts\python.exe scripts\download_country_data.py
.\.venv\Scripts\python.exe scripts\train_country_models.py
```

## 5. Run Locally (Two Separate PowerShell Terminals)
Terminal 1 — Backend:
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 — Frontend:
```powershell
Set-Location frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173/`.

## 6. Verification
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
npm --prefix frontend run typecheck
npm --prefix frontend run lint
npm --prefix frontend run build
npm --prefix frontend audit --omit=dev
```
