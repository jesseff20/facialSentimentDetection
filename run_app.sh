#!/bin/bash

echo "========================================"
echo " Sistema de Detecao de Sentimentos Faciais"
echo "========================================"
echo

# Verificar se o ambiente virtual existe
if [ ! -f ".venv/bin/python" ]; then
    echo "[ERRO] Ambiente virtual não encontrado!"
    echo "Execute primeiro: python setup.py"
    exit 1
fi

echo "[INFO] Ativando ambiente virtual..."
source .venv/bin/activate

echo "[INFO] Executando aplicativo..."
echo
python src/app.py

echo
echo "[INFO] Aplicativo finalizado."