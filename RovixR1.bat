@echo off
echo Starting Rovix R1 Backend and Frontend...

:: Set the project root path based on the batch script's location
set "PROJECT_ROOT=%~dp0"

:: Start Backend
:: Opens a new command prompt, navigates to backend, activates venv, and starts uvicorn
start "Rovix R1 Backend" cmd /k "cd /d "%PROJECT_ROOT%" && call "%PROJECT_ROOT%qlora_env\Scripts\activate.bat" && python -m uvicorn backend.main:app --port 8000"

:: Start Frontend
:: Opens a new command prompt, navigates to frontend, and starts the dev server
start "Rovix R1 Frontend" cmd /k "cd /d "%PROJECT_ROOT%robo-gpt-ui" && npm run dev"

echo Successfully spawned backend and frontend windows!
echo This launcher window will close in 5 seconds...
timeout /t 5 >nul
exit
