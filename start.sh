#!/bin/bash
# Quick start script for Hybrid EA Analysis Server

cd "$(dirname "$0")"

if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
else
    source venv/bin/activate
fi

if [ ! -f ".env" ]; then
    echo "Creating .env from example..."
    cp .env.example .env
    echo ""
    echo "⚠️  IMPORTANT: Edit .env and set your API_KEY and OPENAI_API_KEY"
    echo ""
fi

echo "Starting Hybrid EA Analysis Server..."
python main.py
