@echo off
rem Newspaper OCR: 로컬 GPU LLM(Ollama) + Streamlit UI 동시 기동 (창을 닫으면 함께 종료)
cd /d "%~dp0"
".venv\Scripts\newspaper-ocr.exe" serve %*
if errorlevel 1 pause
