@echo off
cd /d "%~dp0"
if not exist backend\.env (
  copy backend\.env.example backend\.env >nul
  echo Created backend\.env - add your ANTHROPIC_API_KEY there for the full Claude review.
)
start "Django backend" cmd /k "cd backend && python manage.py runserver 8000"
timeout /t 4 >nul
cd frontend
python -m streamlit run app.py
