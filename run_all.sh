#!/usr/bin/env bash
# Starts the Django backend (port 8000) and the Streamlit frontend (port 8501).
set -e
cd "$(dirname "$0")"

if [ ! -f backend/.env ]; then
  cp backend/.env.example backend/.env
  echo "Created backend/.env  (add your ANTHROPIC_API_KEY there for the full Claude review)"
fi

(cd backend && python manage.py runserver 8000) &
BACK=$!
trap "kill $BACK 2>/dev/null" EXIT
sleep 3
cd frontend && python -m streamlit run app.py
