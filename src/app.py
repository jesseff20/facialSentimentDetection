# -*- coding: utf-8 -*-
import cv2
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
from fer import FER

# Configurações globais
OUT_DIR = Path("outputs")
IMG_DIR = Path("data/input_images")
VID_DIR = Path("data/input_videos")

class FacialSentimentApp:
    """Aplicação interativa para detecção de sentimentos faciais"""
    
    def __init__(self):
        self.detector = None
        self.ensure_directories()
        
    def ensure_directories(self):
        """Garante que os diretórios necessários existam"""
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        IMG_DIR.mkdir(parents=True, exist_ok=True)
        VID_DIR.mkdir(parents=True, exist_ok=True)
    
    def get_detector(self) -> FER:
        """Inicializa o detector FER com fallback para MTCNN"""
        if self.detector is None:
            print("Inicializando detector de emoções...")
            try:
                self.detector = FER(mtcnn=True)
                print("✓ Detector MTCNN carregado com sucesso")
            except Exception:
                self.detector = FER(mtcnn=False)
                print("✓ Detector padrão carregado (MTCNN indisponível)")
        return self.detector
    
    def analyze_frame(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Analisa um frame e retorna resultado anotado"""
        detector = self.get_detector()
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = detector.detect_emotions(frame_rgb)
        
        annotated = frame_bgr.copy()
        for result in results:
            box = result.get("box", (0, 0, 0, 0))
            emotions = result.get("emotions", {})
            
            if not emotions:
                continue
                
            # Encontra emoção dominante
            dominant_emotion = max(emotions, key=emotions.get)
            confidence = emotions[dominant_emotion]
            
            # Desenha caixa e rótulo
            x, y, w, h = box
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            label = f"{dominant_emotion.upper()} ({confidence:.1%})"
            cv2.putText(annotated, label, (x, max(0, y - 10)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        
        return annotated, results
    
    def clear_screen(self):
        """Limpa a tela do terminal"""
        os.system('cls' if os.name == 'nt' else 'clear')
    
    def print_header(self):
        """Imprime o cabeçalho da aplicação"""
        print("=" * 60)
        print("    DETECÇÃO DE SENTIMENTOS FACIAIS")
        print("    Sistema de Reconhecimento de Emoções")
        print("=" * 60)
        print()
    
    def print_menu(self):
        """Imprime o menu principal"""
        print("OPÇÕES DISPONÍVEIS:")
        print()
        print("1. Analisar Imagem")
        print("2. Analisar Vídeo")
        print("3. Webcam em Tempo Real")
        print("4. Listar Arquivos Disponíveis")
        print("5. Visualizar Resultados Anteriores")
        print("0. Sair")
        print()
        print("-" * 60)
    
    def get_input(self, prompt: str, valid_options: Optional[List[str]] = None) -> str:
        """Obtém entrada do usuário com validação"""
        while True:
            try:
                choice = input(prompt).strip()
                if valid_options and choice not in valid_options:
                    print(f"Opção inválida. Escolha entre: {', '.join(valid_options)}")
                    continue
                return choice
            except KeyboardInterrupt:
                print("\nOperação cancelada pelo usuário.")
                return "0"
    
    def list_files(self, directory: Path, extensions: List[str]) -> List[Path]:
        """Lista arquivos com extensões específicas em um diretório"""
        files = []
        for ext in extensions:
            files.extend(directory.glob(f"*{ext}"))
        return sorted(files)
    
    def analyze_image(self):
        """Menu para análise de imagens"""
        self.clear_screen()
        self.print_header()
        print("ANÁLISE DE IMAGEM")
        print()
        
        # Lista imagens disponíveis
        image_files = self.list_files(IMG_DIR, ['.jpg', '.jpeg', '.png', '.bmp'])
        
        if not image_files:
            print(f"Nenhuma imagem encontrada em {IMG_DIR}")
            print("Coloque suas imagens na pasta data/input_images/")
            input("\nPressione Enter para continuar...")
            return
        
        print("Imagens disponíveis:")
        for i, img_file in enumerate(image_files, 1):
            print(f"{i}. {img_file.name}")
        
        print("0. Voltar ao menu principal")
        print()
        
        choice = self.get_input("Escolha uma imagem (número): ")
        
        if choice == "0":
            return
        
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(image_files):
                selected_file = image_files[idx]
                self.process_image(selected_file)
            else:
                print("Número inválido!")
                input("Pressione Enter para continuar...")
        except ValueError:
            print("Por favor, digite um número válido!")
            input("Pressione Enter para continuar...")
    
    def process_image(self, img_path: Path):
        """Processa uma imagem específica"""
        print(f"\nProcessando: {img_path.name}")
        print("Carregando imagem...")
        
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Erro ao carregar a imagem: {img_path}")
            input("Pressione Enter para continuar...")
            return
        
        print("Analisando emoções...")
        annotated, results = self.analyze_frame(img)
        
        # Salva resultados
        output_img = OUT_DIR / f"annotated_{img_path.stem}.jpg"
        output_json = OUT_DIR / f"{img_path.stem}_emotions.json"
        
        cv2.imwrite(str(output_img), annotated)
        
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"\n✓ Resultados salvos:")
        print(f"  - Imagem: {output_img}")
        print(f"  - Dados: {output_json}")
        
        # Mostra estatísticas
        if results:
            print(f"\n📊 ESTATÍSTICAS:")
            print(f"   Rostos detectados: {len(results)}")
            
            for i, result in enumerate(results, 1):
                emotions = result.get("emotions", {})
                if emotions:
                    dominant = max(emotions, key=emotions.get)
                    confidence = emotions[dominant]
                    print(f"   Rosto {i}: {dominant} ({confidence:.1%})")
        else:
            print("\n⚠️  Nenhum rosto detectado na imagem")
        
        show_result = self.get_input("\nDeseja visualizar o resultado? (s/n): ", ["s", "n", "S", "N"])
        
        if show_result.lower() == "s":
            cv2.imshow(f"Resultado - {img_path.name} (Pressione Q para fechar)", annotated)
            print("\nPressione 'Q' na janela da imagem para fechar...")
            
            while True:
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            cv2.destroyAllWindows()
        
        input("\nPressione Enter para continuar...")
    
    def analyze_video(self):
        """Menu para análise de vídeos"""
        self.clear_screen()
        self.print_header()
        print("ANÁLISE DE VÍDEO")
        print()
        
        video_files = self.list_files(VID_DIR, ['.mp4', '.avi', '.mov', '.mkv'])
        
        if not video_files:
            print(f"Nenhum vídeo encontrado em {VID_DIR}")
            print("Coloque seus vídeos na pasta data/input_videos/")
            input("\nPressione Enter para continuar...")
            return
        
        print("Vídeos disponíveis:")
        for i, vid_file in enumerate(video_files, 1):
            print(f"{i}. {vid_file.name}")
        
        print("0. Voltar ao menu principal")
        print()
        
        choice = self.get_input("Escolha um vídeo (número): ")
        
        if choice == "0":
            return
        
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(video_files):
                selected_file = video_files[idx]
                self.process_video(selected_file)
            else:
                print("Número inválido!")
                input("Pressione Enter para continuar...")
        except ValueError:
            print("Por favor, digite um número válido!")
            input("Pressione Enter para continuar...")
    
    def process_video(self, vid_path: Path):
        """Processa um vídeo específico"""
        print(f"\nProcessando: {vid_path.name}")
        
        cap = cv2.VideoCapture(str(vid_path))
        if not cap.isOpened():
            print(f"Erro ao abrir o vídeo: {vid_path}")
            input("Pressione Enter para continuar...")
            return
        
        # Propriedades do vídeo
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"📹 Propriedades do vídeo:")
        print(f"   Resolução: {width}x{height}")
        print(f"   FPS: {fps:.1f}")
        print(f"   Total de frames: {total_frames}")
        
        # Configuração de saída
        output_path = OUT_DIR / f"annotated_{vid_path.stem}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        print(f"\n🎬 Processando vídeo...")
        print("Pressione 'Q' na janela para interromper o processamento")
        
        frame_count = 0
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                annotated, _ = self.analyze_frame(frame)
                writer.write(annotated)
                
                # Mostra preview
                cv2.imshow(f"Processando - {vid_path.name} (Q para parar)", annotated)
                
                frame_count += 1
                
                # Atualiza progresso a cada 30 frames
                if frame_count % 30 == 0:
                    progress = (frame_count / total_frames) * 100 if total_frames > 0 else 0
                    elapsed = time.time() - start_time
                    fps_processing = frame_count / elapsed if elapsed > 0 else 0
                    print(f"Progresso: {progress:.1f}% | FPS: {fps_processing:.1f}")
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\nProcessamento interrompido pelo usuário")
                    break
                    
        finally:
            cap.release()
            writer.release()
            cv2.destroyAllWindows()
        
        elapsed_time = time.time() - start_time
        print(f"\n✓ Processamento concluído!")
        print(f"  - Tempo total: {elapsed_time:.1f}s")
        print(f"  - Frames processados: {frame_count}")
        print(f"  - Arquivo salvo: {output_path}")
        
        input("\nPressione Enter para continuar...")
    
    def webcam_analysis(self):
        """Análise em tempo real via webcam"""
        self.clear_screen()
        self.print_header()
        print("ANÁLISE EM TEMPO REAL - WEBCAM")
        print()
        
        print("📷 Testando acesso à webcam...")
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Erro: Não foi possível acessar a webcam")
            print("Verifique se:")
            print("- A webcam está conectada")
            print("- Nenhum outro programa está usando a webcam")
            print("- Os drivers estão instalados corretamente")
            input("\nPressione Enter para continuar...")
            return
        
        print("✓ Webcam conectada com sucesso!")
        print("\n🎥 Iniciando análise em tempo real...")
        print("Pressione 'Q' na janela para parar")
        
        input("\nPressione Enter para começar...")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Erro ao capturar frame da webcam")
                    break
                
                annotated, results = self.analyze_frame(frame)
                
                # Adiciona informações na tela
                cv2.putText(annotated, "Pressione 'Q' para sair", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                if results:
                    cv2.putText(annotated, f"Rostos: {len(results)}", (10, 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                
                cv2.imshow("Detecção de Emoções - Webcam", annotated)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        finally:
            cap.release()
            cv2.destroyAllWindows()
        
        print("\n✓ Análise em tempo real finalizada")
        input("Pressione Enter para continuar...")
    
    def list_available_files(self):
        """Lista todos os arquivos disponíveis"""
        self.clear_screen()
        self.print_header()
        print("ARQUIVOS DISPONÍVEIS")
        print()
        
        # Imagens
        images = self.list_files(IMG_DIR, ['.jpg', '.jpeg', '.png', '.bmp'])
        print(f"📸 IMAGENS ({len(images)} arquivos):")
        if images:
            for img in images:
                size_mb = img.stat().st_size / (1024 * 1024)
                print(f"   • {img.name} ({size_mb:.1f} MB)")
        else:
            print("   Nenhuma imagem encontrada")
        
        print()
        
        # Vídeos
        videos = self.list_files(VID_DIR, ['.mp4', '.avi', '.mov', '.mkv'])
        print(f"🎬 VÍDEOS ({len(videos)} arquivos):")
        if videos:
            for vid in videos:
                size_mb = vid.stat().st_size / (1024 * 1024)
                print(f"   • {vid.name} ({size_mb:.1f} MB)")
        else:
            print("   Nenhum vídeo encontrado")
        
        print()
        print("📁 Para adicionar arquivos:")
        print(f"   Imagens: {IMG_DIR.absolute()}")
        print(f"   Vídeos: {VID_DIR.absolute()}")
        
        input("\nPressione Enter para continuar...")
    
    def view_previous_results(self):
        """Visualiza resultados anteriores"""
        self.clear_screen()
        self.print_header()
        print("RESULTADOS ANTERIORES")
        print()
        
        # Lista arquivos de resultado
        results = self.list_files(OUT_DIR, ['.jpg', '.mp4', '.json'])
        
        if not results:
            print("Nenhum resultado anterior encontrado")
            print(f"Execute algumas análises para gerar resultados em: {OUT_DIR.absolute()}")
            input("\nPressione Enter para continuar...")
            return
        
        print(f"📊 Resultados encontrados ({len(results)} arquivos):")
        print()
        
        images = [f for f in results if f.suffix in ['.jpg', '.jpeg', '.png']]
        videos = [f for f in results if f.suffix in ['.mp4', '.avi']]
        jsons = [f for f in results if f.suffix == '.json']
        
        if images:
            print(f"🖼️  Imagens processadas ({len(images)}):")
            for img in images:
                print(f"   • {img.name}")
        
        if videos:
            print(f"\n🎥 Vídeos processados ({len(videos)}):")
            for vid in videos:
                size_mb = vid.stat().st_size / (1024 * 1024)
                print(f"   • {vid.name} ({size_mb:.1f} MB)")
        
        if jsons:
            print(f"\n📄 Dados de análise ({len(jsons)}):")
            for json_file in jsons:
                print(f"   • {json_file.name}")
        
        print(f"\n📁 Localização: {OUT_DIR.absolute()}")
        
        input("\nPressione Enter para continuar...")
    
    def run(self):
        """Loop principal da aplicação"""
        while True:
            self.clear_screen()
            self.print_header()
            self.print_menu()
            
            choice = self.get_input("Escolha uma opção: ", ["0", "1", "2", "3", "4", "5"])
            
            if choice == "0":
                print("\nObrigado por usar o sistema de detecção de sentimentos faciais!")
                print("Até logo!")
                break
            elif choice == "1":
                self.analyze_image()
            elif choice == "2":
                self.analyze_video()
            elif choice == "3":
                self.webcam_analysis()
            elif choice == "4":
                self.list_available_files()
            elif choice == "5":
                self.view_previous_results()

def main():
    """Ponto de entrada principal"""
    try:
        app = FacialSentimentApp()
        app.run()
    except KeyboardInterrupt:
        print("\n\nPrograma interrompido pelo usuário.")
        print("Até logo!")
    except Exception as e:
        print(f"\nErro inesperado: {e}")
        print("Por favor, verifique sua instalação e tente novamente.")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())