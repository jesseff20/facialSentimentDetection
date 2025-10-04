@echo off
echo ========================================
echo  Sistema de Detecao de Sentimentos Faciais
echo ========================================
echo.

REM Verificar se o ambiente virtual existe
if not exist ".venv\Scripts\python.exe" (
    echo [ERRO] Ambiente virtual nao encontrado!
    echo Execute primeiro: python setup.py
    pause
    exit /b 1
)

echo [INFO] Ativando ambiente virtual...
call .venv\Scripts\activate.bat

echo [INFO] Executando aplicativo...
echo.
.venv\Scripts\python.exe src/app.py

echo.
echo [INFO] Aplicativo finalizado.
pause