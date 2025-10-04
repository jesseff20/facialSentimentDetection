#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Setup otimizado para projeto FER (Facial Emotion Recognition).
Executar: python setup.py
Instala dependências e configura ambiente sem recriar arquivos existentes.
"""

import sys
import os
import subprocess
from pathlib import Path
import platform

MIN_PY = (3, 8)

def run(cmd, check=True):
    """Executa comando no terminal"""
    print(f"[RUN] {' '.join(cmd)}")
    return subprocess.run(cmd, check=check)

def ensure_directory(path):
    """Garante que o diretório existe"""
    path.mkdir(parents=True, exist_ok=True)
    print(f"[DIR] {path}")

def check_file_exists(path, description):
    """Verifica se arquivo existe"""
    if path.exists():
        print(f"[OK] {description} já existe: {path}")
        return True
    else:
        print(f"[INFO] {description} não encontrado: {path}")
        return False

def check_virtual_env():
    """Verifica se está rodando no ambiente virtual correto"""
    venv_path = Path.cwd() / ".venv"
    current_python = Path(sys.executable)
    
    if os.name == "nt":
        venv_python = venv_path / "Scripts" / "python.exe"
    else:
        venv_python = venv_path / "bin" / "python"
    
    # Verifica se está usando o Python do ambiente virtual
    if venv_python.exists() and current_python.resolve() == venv_python.resolve():
        return True
    return False

def show_activation_instructions():
    """Mostra instruções para ativar o ambiente virtual"""
    print("\n" + "="*60)
    print("⚠️  ATENÇÃO: AMBIENTE VIRTUAL NÃO ATIVADO")
    print("="*60)
    print("\nPara usar o projeto, você precisa ativar o ambiente virtual:")
    print("\n🔧 INSTRUÇÕES:")
    
    if os.name == "nt":
        print("   1. No PowerShell ou CMD:")
        print("      .venv\\Scripts\\activate")
        print("\n   2. Ou execute diretamente:")
        print("      .venv\\Scripts\\python.exe src/app.py")
    else:
        print("   1. No terminal:")
        print("      source .venv/bin/activate")
        print("\n   2. Ou execute diretamente:")
        print("      .venv/bin/python src/app.py")
    
    print("\n   3. Depois execute:")
    print("      python src/app.py")
    
    print("\n💡 DICA: Você saberá que está no ambiente virtual quando")
    print("   aparecer (.venv) no início da linha de comando.")
    
    print("\n🚫 ERRO COMUM: 'ModuleNotFoundError: No module named cv2'")
    print("   Significa que você está usando o Python do sistema,")
    print("   não o Python do ambiente virtual com as dependências.")
    print("="*60)

def main():
    """Setup otimizado focado apenas no essencial"""
    # 1) Verificação de versão Python
    if sys.version_info < MIN_PY:
        print(f"[ERRO] Python {MIN_PY[0]}.{MIN_PY[1]}+ é necessário. Versão atual: {platform.python_version()}")
        sys.exit(1)

    root = Path.cwd()
    print(f"[INFO] Configurando projeto em: {root}")

    # 2) Verificar arquivos essenciais
    essential_files = [
        (root / "src" / "app.py", "App principal"),
        (root / "requirements.txt", "Lista de dependências"),
        (root / "README.md", "Documentação")
    ]
    
    missing_files = []
    for file_path, description in essential_files:
        if not check_file_exists(file_path, description):
            missing_files.append((file_path, description))
    
    if missing_files:
        print("\n[AVISO] Arquivos essenciais não encontrados:")
        for file_path, description in missing_files:
            print(f"  - {description}: {file_path}")
        print("\nO projeto pode não funcionar corretamente sem estes arquivos.")
    
    # 3) Criar/verificar ambiente virtual
    venv_dir = root / ".venv"
    if not venv_dir.exists():
        print("[INFO] Criando ambiente virtual .venv ...")
        run([sys.executable, "-m", "venv", ".venv"])
    else:
        print("[INFO] Ambiente virtual .venv já existe ✓")

    # 4) Configurar caminhos do pip
    if os.name == "nt":
        pip = venv_dir / "Scripts" / "pip.exe"
        python_bin = venv_dir / "Scripts" / "python.exe"
    else:
        pip = venv_dir / "bin" / "pip"
        python_bin = venv_dir / "bin" / "python"

    # 5) Instalar dependências se requirements.txt existir
    req_file = root / "requirements.txt"
    if req_file.exists():
        print("[INFO] Instalando dependências...")
        run([str(pip), "install", "--upgrade", "pip", "wheel", "setuptools"])
        run([str(pip), "install", "-r", str(req_file)])
    else:
        print("[AVISO] requirements.txt não encontrado. Instalando dependências básicas...")
        basic_deps = [
            "fer>=22.5.0",
            "opencv-python>=4.8.0.76", 
            "numpy>=1.23",
            "Pillow>=9.5"
        ]
        for dep in basic_deps:
            run([str(pip), "install", dep])

    # 6) Criar diretórios necessários
    directories = [
        root / "data" / "input_images",
        root / "data" / "input_videos", 
        root / "outputs"
    ]
    
    for directory in directories:
        ensure_directory(directory)

    # 7) Verificar instalação
    print("\n[INFO] Testando instalação...")
    try:
        run([str(python_bin), "-c", "import cv2, numpy, fer; print('✓ Dependências principais OK')"])
    except subprocess.CalledProcessError:
        print("[AVISO] Algumas dependências podem não estar funcionando corretamente")

    # 8) Mensagens finais
    print("\n" + "="*60)
    print("🚀 SETUP CONCLUÍDO!")
    print("="*60)
    
    print("\n📋 PRÓXIMOS PASSOS:")
    print("  1. Ative o ambiente virtual:")
    if os.name == "nt":
        print("     .venv\\Scripts\\activate")
    else:
        print("     source .venv/bin/activate")
    
    print("\n  2. Execute o aplicativo:")
    print("     python src/app.py")
    
    print("\n  3. Adicione seus arquivos:")
    print("     • Imagens em: data/input_images/")
    print("     • Vídeos em: data/input_videos/")
    
    print("\n  4. Resultados serão salvos em: outputs/")
    
    print(f"\n📁 Diretórios criados: {len(directories)}")
    print(f"🐍 Python: {platform.python_version()}")
    print(f"📦 Ambiente virtual: {venv_dir}")
    
    if not missing_files:
        print("\n✅ Projeto pronto para uso!")
    else:
        print(f"\n⚠️  {len(missing_files)} arquivo(s) essencial(is) não encontrado(s)")
    
    # Verificar se o usuário está no ambiente virtual correto
    if not check_virtual_env():
        show_activation_instructions()
    else:
        print("\n🎯 VOCÊ ESTÁ NO AMBIENTE VIRTUAL CORRETO!")
        print("   Pode executar: python src/app.py")
    
    print("\n[LGPD] Lembre-se: use com consentimento adequado para dados biométricos.")

if __name__ == "__main__":
    main()