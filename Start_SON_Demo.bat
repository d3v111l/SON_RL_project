@echo off

setlocal EnableExtensions

chcp 65001 >nul 2>&1

cd /d "%~dp0"



set "ST=%~dp0.venv\Scripts\streamlit.exe"



if not exist "%ST%" (

    echo.

    echo   Помилка: не знайдено .venv\Scripts\streamlit.exe

    echo.

    echo   Спочатку встановіть залежності:

    echo     python -m venv .venv

    echo     .venv\Scripts\pip install -r requirements.txt

    echo.

    pause

    exit /b 1

)



echo.

echo   LTE SON RL Demo

echo   ---------------

echo   Відкриваю http://localhost:8501

echo   Зупинити: закрийте це вікно або натисніть Ctrl+C

echo.



start "" "http://localhost:8501"



"%ST%" run "%~dp0streamlit_app.py" --server.headless true



if errorlevel 1 (

    echo.

    echo   Streamlit завершився з помилкою.

    pause

)


