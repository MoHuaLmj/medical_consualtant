#!/bin/bash
set -e

echo "Starting Medical Consultant System..."
echo "======================================"

echo "[1/2] Starting FastAPI backend (port 8000)..."
cd "$(dirname "$0")/.."
PYTHONPATH=. uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload &
BACKEND_PID=$!

sleep 2

echo "[2/2] Starting Streamlit frontend (port 8501)..."
PYTHONPATH=. streamlit run frontend/app.py --server.port 8501 --server.address 0.0.0.0 &
FRONTEND_PID=$!

echo ""
echo "Backend:  http://localhost:8000 (API docs: http://localhost:8000/docs)"
echo "Frontend: http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop both services"

trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; exit 0" SIGINT SIGTERM
wait
