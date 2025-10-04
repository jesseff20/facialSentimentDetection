#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script de teste para verificar se as dependências básicas estão funcionando
"""

import cv2
import numpy as np
from pathlib import Path

def test_basic_opencv():
    """Testa funcionalidades básicas do OpenCV"""
    print("[TEST] Testando OpenCV...")
    
    # Criar uma imagem teste
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[25:75, 25:75] = [0, 255, 0]  # Quadrado verde
    
    # Testar detecção de face com Haar cascades
    try:
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        print("✓ Haar cascade carregado com sucesso")
    except Exception as e:
        print(f"✗ Erro ao carregar Haar cascade: {e}")
        return False
    
    print("✓ OpenCV funcionando corretamente")
    return True

def test_webcam_access():
    """Testa acesso à webcam"""
    print("[TEST] Testando acesso à webcam...")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("✗ Não foi possível acessar a webcam")
        return False
    
    ret, frame = cap.read()
    cap.release()
    
    if ret:
        print(f"✓ Webcam funcionando - Frame shape: {frame.shape}")
        return True
    else:
        print("✗ Não foi possível capturar frame da webcam")
        return False

def test_mtcnn():
    """Testa importação do MTCNN"""
    print("[TEST] Testando MTCNN...")
    
    try:
        from mtcnn import MTCNN
        detector = MTCNN(min_face_size=20)
        print("✓ MTCNN importado e inicializado com sucesso")
        return True
    except Exception as e:
        print(f"✗ Erro ao importar MTCNN: {e}")
        return False

def test_moviepy():
    """Testa importação do moviepy"""
    print("[TEST] Testando MoviePy...")
    
    try:
        from moviepy.editor import VideoFileClip
        print("✓ MoviePy importado com sucesso")
        return True
    except Exception as e:
        print(f"✗ Erro ao importar MoviePy: {e}")
        return False

def test_fer():
    """Testa importação do FER"""
    print("[TEST] Testando FER...")
    
    try:
        from fer import FER
        detector = FER(mtcnn=False)  # Usar sem MTCNN primeiro
        print("✓ FER importado e inicializado com sucesso (sem MTCNN)")
        
        # Tentar com MTCNN
        try:
            detector_mtcnn = FER(mtcnn=True)
            print("✓ FER com MTCNN funcionando")
        except Exception as e:
            print(f"⚠ FER com MTCNN falhou (usando fallback): {e}")
        
        return True
    except Exception as e:
        print(f"✗ Erro ao importar FER: {e}")
        return False

def main():
    """Executa todos os testes"""
    print("=== DIAGNÓSTICO DO SISTEMA FER ===\n")
    
    tests = [
        test_basic_opencv,
        test_webcam_access,
        test_moviepy,
        test_mtcnn,
        test_fer
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"✗ Erro inesperado no teste: {e}")
            results.append(False)
        print()
    
    # Resumo
    passed = sum(results)
    total = len(results)
    
    print("=== RESUMO ===")
    print(f"Testes passados: {passed}/{total}")
    
    if passed == total:
        print("✓ Sistema completamente funcional!")
    elif passed >= 3:
        print("⚠ Sistema parcialmente funcional - alguns recursos podem não funcionar")
    else:
        print("✗ Sistema com problemas graves - requer troubleshooting")
    
    return passed == total

if __name__ == "__main__":
    main()