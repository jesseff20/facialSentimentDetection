#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Bootstrap de projeto FER (Facial Emotion Recognition) plug-and-play.
Executar:  python setup.py
Criará venv, instalará dependências e gerará a estrutura com um CLI (src/app.py).
"""

import sys
import os
import subprocess
from pathlib import Path
from textwrap import dedent
import platform
import json
import shutil

MIN_PY = (3, 8)

REQS = dedent("""
fer>=22.5.0
mtcnn>=0.1.1
opencv-python>=4.8.0.76
numpy>=1.23
Pillow>=9.5
moviepy>=1.0.3
tensorflow>=2.10.0
scikit-learn>=1.1.0
matplotlib>=3.5.0
""").strip()  # dependências completas para FER com moviepy



APP_PY = dedent(r"""
# -*- coding: utf-8 -*-
import argparse
import cv2
import json
import os
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
from fer import FER

OUT_DIR = Path("outputs")
IMG_DIR = Path("data/input_images")
VID_DIR = Path("data/input_videos")

def ensure_dirs():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    VID_DIR.mkdir(parents=True, exist_ok=True)

def get_detector() -> FER:
    """
    Cria o detector FER. Tenta usar MTCNN (melhor para rostos), faz fallback se indisponível.
    """
    try:
        # mtcnn=True requer pacote 'mtcnn' instalado
        detector = FER(mtcnn=True)
        _ = "mtcnn enabled"
    except Exception:
        detector = FER(mtcnn=False)
        _ = "mtcnn fallback"
    return detector

def analyze_frame(detector: FER, frame_bgr: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """
    Recebe um frame BGR, roda detecção de emoções e retorna (frame_anotado, resultados).
    resultados: lista com dicts {'box': (x, y, w, h), 'emotions': {emo: prob, ...}}
    """
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results = detector.detect_emotions(frame_rgb)

    annotated = frame_bgr.copy()
    for r in results:
        (x, y, w, h) = r.get("box", (0, 0, 0, 0))
        emotions = r.get("emotions", {})
        if not emotions:
            continue
        # emoção dominante
        dom = max(emotions, key=emotions.get)
        score = emotions[dom]
        # desenha caixa
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
        label = f"{dom.upper()} {score:.2f}"
        cv2.putText(annotated, label, (x, max(0, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
    return annotated, results

def cmd_image(args):
    ensure_dirs()
    detector = get_detector()

    img_path = Path(args.input)
    if not img_path.exists():
        raise FileNotFoundError(f"Imagem não encontrada: {img_path}")

    img = cv2.imread(str(img_path))
    if img is None:
        raise RuntimeError(f"Falha ao ler a imagem: {img_path}")

    annotated, results = analyze_frame(detector, img)

    # salva imagem anotada
    out_img = OUT_DIR / f"annotated_{img_path.stem}.jpg"
    cv2.imwrite(str(out_img), annotated)

    # salva JSON com probabilidades por emoção
    out_json = OUT_DIR / f"{img_path.stem}_emotions.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"[OK] Saídas salvas:\n  - {out_img}\n  - {out_json}")

    if not args.no_show:
        cv2.imshow("FER - Resultado (pressione q para fechar)", annotated)
        while True:
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cv2.destroyAllWindows()

def cmd_webcam(args):
    ensure_dirs()
    detector = get_detector()

    cam_index = args.camera_index
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir a webcam index {cam_index}")

    print("[INFO] Pressione 'q' para encerrar a janela.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        annotated, _ = analyze_frame(detector, frame)
        cv2.imshow("FER - Webcam (pressione q para fechar)", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def cmd_video(args):
    ensure_dirs()
    detector = get_detector()

    vid_path = Path(args.input)
    if not vid_path.exists():
        raise FileNotFoundError(f"Vídeo não encontrado: {vid_path}")

    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo: {vid_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1 or np.isnan(fps):
        fps = 24.0
    w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_path = OUT_DIR / f"annotated_{vid_path.stem}.mp4"
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    print("[INFO] Processando vídeo... (pressione Ctrl+C para abortar)")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            annotated, _ = analyze_frame(detector, frame)
            writer.write(annotated)
            cv2.imshow("FER - Vídeo (pressione q para fechar)", annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    print(f"[OK] Vídeo anotado salvo em: {out_path}")

def build_argparser():
    p = argparse.ArgumentParser(prog="fer-app", description="FER (Facial Emotion Recognition) plug-and-play")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_img = sub.add_parser("image", help="Analisar imagem")
    sp_img.add_argument("--input", required=True, help="Caminho da imagem (jpg/png)")
    sp_img.add_argument("--no-show", action="store_true", help="Não abrir janela de visualização")
    sp_img.set_defaults(func=cmd_image)

    sp_web = sub.add_parser("webcam", help="Rodar em webcam em tempo real")
    sp_web.add_argument("--camera-index", type=int, default=0, help="Índice da webcam (default=0)")
    sp_web.set_defaults(func=cmd_webcam)

    sp_vid = sub.add_parser("video", help="Analisar vídeo e salvar anotado")
    sp_vid.add_argument("--input", required=True, help="Caminho do vídeo (mp4/avi)")
    sp_vid.set_defaults(func=cmd_video)

    return p

def main():
    parser = build_argparser()
    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
""").strip()

GITIGNORE = dedent("""
# Python
__pycache__/
*.pyc
*.pyo
*.pyd
*.egg-info/
.venv/
.env
.env.*

# IDEs
.vscode/
.idea/

# Data/outputs
outputs/
*.mp4
*.jpg
*.json

# OS
.DS_Store
Thumbs.db
""").strip()

SCRIPT_IMAGE_SH = dedent("""
#!/usr/bin/env bash
set -e
source .venv/bin/activate
python -m src.app image --input "$1"
""").strip()

SCRIPT_VIDEO_SH = dedent("""
#!/usr/bin/env bash
set -e
source .venv/bin/activate
python -m src.app video --input "$1"
""").strip()

SCRIPT_WEBCAM_SH = dedent("""
#!/usr/bin/env bash
set -e
source .venv/bin/activate
python -m src.app webcam
""").strip()

SCRIPT_IMAGE_BAT = dedent(r"""
@echo off
call .venv\Scripts\activate
python -m src.app image --input %1
""").strip()

SCRIPT_VIDEO_BAT = dedent(r"""
@echo off
call .venv\Scripts\activate
python -m src.app video --input %1
""").strip()

SCRIPT_WEBCAM_BAT = dedent(r"""
@echo off
call .venv\Scripts\activate
python -m src.app webcam
""").strip()

def run(cmd, env=None, check=True):
    print(f"[RUN] {' '.join(cmd)}")
    return subprocess.run(cmd, check=check, env=env)

def write(path: Path, content: str, make_executable: bool = False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    if make_executable and os.name != "nt":
        os.chmod(path, 0o755)
    print(f"[WRITE] {path}")

def main():
    # 1) Checagem de versão Python
    if sys.version_info < MIN_PY:
        print(f"[ERRO] Python {MIN_PY[0]}.{MIN_PY[1]}+ é necessário. Versão atual: {platform.python_version()}")
        sys.exit(1)

    root = Path.cwd()
    print(f"[INFO] Pasta do projeto: {root}")

    # 2) Criar venv
    venv_dir = root / ".venv"
    if not venv_dir.exists():
        print("[INFO] Criando ambiente virtual .venv ...")
        run([sys.executable, "-m", "venv", ".venv"])
    else:
        print("[INFO] Ambiente virtual .venv já existe (pulando criação).")

    # 3) PIP dentro da venv
    if os.name == "nt":
        pip = venv_dir / "Scripts" / "pip.exe"
        python_bin = venv_dir / "Scripts" / "python.exe"
    else:
        pip = venv_dir / "bin" / "pip"
        python_bin = venv_dir / "bin" / "python"

    # 4) requirements.txt
    req_file = root / "requirements.txt"
    write(req_file, REQS)

    # 5) Instalar dependências
    print("[INFO] Instalando dependências...")
    run([str(pip), "install", "--upgrade", "pip", "wheel", "setuptools"])
    run([str(pip), "install", "-r", str(req_file)])

    # 6) Estrutura de diretórios e arquivos
    write(root / ".gitignore", GITIGNORE)

    write(root / "src" / "__init__.py", "")
    write(root / "src" / "app.py", APP_PY)

    # pastas de dados/saída
    (root / "data" / "input_images").mkdir(parents=True, exist_ok=True)
    (root / "data" / "input_videos").mkdir(parents=True, exist_ok=True)
    (root / "outputs").mkdir(parents=True, exist_ok=True)

    # scripts
    write(root / "scripts" / "run_image.sh", SCRIPT_IMAGE_SH, make_executable=True)
    write(root / "scripts" / "run_video.sh", SCRIPT_VIDEO_SH, make_executable=True)
    write(root / "scripts" / "run_webcam.sh", SCRIPT_WEBCAM_SH, make_executable=True)

    write(root / "scripts" / "run_image.bat", SCRIPT_IMAGE_BAT)
    write(root / "scripts" / "run_video.bat", SCRIPT_VIDEO_BAT)
    write(root / "scripts" / "run_webcam.bat", SCRIPT_WEBCAM_BAT)

    # 7) Mensagens finais
    print("\n[OK] Projeto criado com sucesso!\n")
    print("Próximos passos:")
    if os.name == "nt":
        print("  1) Executar webcam: scripts\\run_webcam.bat")
        print("  2) Imagem única:  scripts\\run_image.bat data\\input_images\\minha_foto.jpg")
        print("  3) Vídeo:         scripts\\run_video.bat data\\input_videos\\meu_video.mp4")
    else:
        print("  1) Executar webcam: bash scripts/run_webcam.sh")
        print("  2) Imagem única:   bash scripts/run_image.sh data/input_images/minha_foto.jpg")
        print("  3) Vídeo:          bash scripts/run_video.sh data/input_videos/meu_video.mp4")

    print("\n[LGPD/Ética] Utilize com consentimento, evite persistir dados sensíveis e documente os controles de segurança.")
    print("\nBom uso! :)")

if __name__ == "__main__":
    main()
