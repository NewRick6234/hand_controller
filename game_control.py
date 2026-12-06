import os
import time
import warnings
import cv2
import joblib
import mediapipe as mp
import numpy as np
import pyautogui

# Ignora avisos desnecessários no terminal
warnings.filterwarnings("ignore")

# Configuração de segurança e delay do PyAutoGUI
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0.02  # Pausa curta entre comandos do PyAutoGUI

# Carrega o modelo treinado
MODEL_PATH = "hand_model.pkl"
TASK_PATH = "hand_landmarker.task"

if not os.path.exists(MODEL_PATH):
  raise FileNotFoundError(
      "Modelo 'hand_model.pkl' não encontrado. Execute o 'train_model.py'"
      " primeiro!"
  )

modelo = joblib.load(MODEL_PATH)
print("Modelo carregado com sucesso!")
print(f"Classes do modelo: {list(modelo.classes_)}")

if (
    "apontar_esquerda" not in modelo.classes_
    or "apontar_direita" not in modelo.classes_
):
  print("\n[AVISO] O modelo atual ainda contem as classes antigas.")
  print(
      "Lembre-se de rodar 'collect_data.py' e 'train_model.py' para registrar"
      " os novos gestos.\n"
  )

# Configurações da Câmera (otimizadas para menor atraso)
CAMERA_INDEX = 0
camera = cv2.VideoCapture(CAMERA_INDEX)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not camera.isOpened():
  raise RuntimeError("Não foi possível abrir a webcam.")

# Configuração do MediaPipe Tasks na CPU
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=TASK_PATH),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

# Conexões dos dedos para visualização
conexoes = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
]

# Configurações de controle e pulo
DELAY_COMANDO = 0.12  # Intervalo mínimo (em segundos) entre ações de movimento
TOLERANCIA_INCERTEZA_PULO = 0.15  # Evita soltar o pulo em oscilações rápidas de confiança
TECLAS_PULO = ("space", "up")  # Ajuste conforme o jogo (ex.: ("space",) ou ("up",))
TECLA_SECUNDARIA = "z"  # Tecla segurada quando a segunda mão estiver fechada

ultimo_comando_tempo = 0.0
ultimo_pulo_confirmado_tempo = 0.0
tecla_atual = None
pulando = False
segurando_z = False
pulso_principal = None

inicio = time.monotonic()
ultimo_timestamp = 0
texto_status = "Iniciando..."
texto_acao = "PARADO"
texto_mao_secundaria = "Mao 2: Nenhuma"

print("\nIniciando controle por gestos...")
print("Pressione 'Q' na janela do OpenCV para sair.")


def soltar_tecla_atual(forcar=False):
  global tecla_atual
  if tecla_atual is not None:
    pyautogui.keyUp(tecla_atual)
    tecla_atual = None
  if forcar:
    pyautogui.keyUp("right")
    pyautogui.keyUp("left")


def iniciar_pulo():
  global pulando
  if not pulando:
    for tecla in TECLAS_PULO:
      pyautogui.keyDown(tecla)
    pulando = True
    return True
  return False


def soltar_pulo(forcar=False):
  global pulando
  if pulando or forcar:
    for tecla in TECLAS_PULO:
      pyautogui.keyUp(tecla)
    pulando = False


def segurar_z():
  global segurando_z
  if not segurando_z:
    pyautogui.keyDown(TECLA_SECUNDARIA)
    segurando_z = True
    return True
  return False


def soltar_z(forcar=False):
  global segurando_z
  if segurando_z or forcar:
    pyautogui.keyUp(TECLA_SECUNDARIA)
    segurando_z = False


def desenhar_mao(frame, landmarks, cor_pontos=(0, 255, 0), cor_linhas=(255, 0, 0)):
  altura, largura, _ = frame.shape
  pontos_tela = []
  for p in landmarks:
    px = int(p.x * largura)
    py = int(p.y * altura)
    pontos_tela.append((px, py))
    cv2.circle(frame, (px, py), 4, cor_pontos, -1)

  for a, b in conexoes:
    cv2.line(frame, pontos_tela[a], pontos_tela[b], cor_linhas, 2)


def prever_gesto(landmarks):
  pulso = landmarks[0]
  escala = max(
      max(abs(p.x - pulso.x), abs(p.y - pulso.y)) for p in landmarks
  )
  escala = max(escala, 0.0001)

  dados = []
  for p in landmarks:
    x = (p.x - pulso.x) / escala
    y = (p.y - pulso.y) / escala
    z = (p.z - pulso.z) / escala
    dados.extend([x, y, z])

  predicao = modelo.predict([dados])[0]
  probabilidades = modelo.predict_proba([dados])[0]
  confianca = max(probabilidades)
  return predicao, confianca


def separar_maos(maos_detectadas):
  """Define qual é a mão principal e qual é a segunda mão."""
  global pulso_principal
  if len(maos_detectadas) == 1:
    mao_principal = maos_detectadas[0]
    mao_secundaria = None
  else:
    mao0, mao1 = maos_detectadas[0], maos_detectadas[1]
    if pulso_principal is not None:
      d0 = (mao0[0].x - pulso_principal[0]) ** 2 + (mao0[0].y - pulso_principal[1]) ** 2
      d1 = (mao1[0].x - pulso_principal[0]) ** 2 + (mao1[0].y - pulso_principal[1]) ** 2
      if d0 <= d1:
        mao_principal, mao_secundaria = mao0, mao1
      else:
        mao_principal, mao_secundaria = mao1, mao0
    else:
      # Se duas mãos aparecerem juntas de início, prioriza a da direita na tela
      if mao0[0].x >= mao1[0].x:
        mao_principal, mao_secundaria = mao0, mao1
      else:
        mao_principal, mao_secundaria = mao1, mao0

  pulso_principal = (mao_principal[0].x, mao_principal[0].y)
  return mao_principal, mao_secundaria


try:
  with HandLandmarker.create_from_options(options) as detector:
    while True:
      sucesso, frame = camera.read()
      if not sucesso or frame is None:
        break

      # Espelha a imagem para ficar natural
      frame = cv2.flip(frame, 1)

      # Conversão eficiente para o MediaPipe
      rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
      imagem_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

      timestamp = int((time.monotonic() - inicio) * 1000)
      timestamp = max(timestamp, ultimo_timestamp + 1)
      ultimo_timestamp = timestamp

      resultado = detector.detect_for_video(imagem_mp, timestamp)

      if resultado.hand_landmarks:
        mao_principal, mao_secundaria = separar_maos(resultado.hand_landmarks)

        # Desenha e classifica a mão principal (movimento / pulo)
        desenhar_mao(frame, mao_principal)
        predicao, confianca = prever_gesto(mao_principal)

        # --- AÇÕES PARA O JOGO (MÃO PRINCIPAL) ---
        agora = time.monotonic()

        if confianca > 0.65:
          texto_status = f"Gesto: {predicao} ({confianca * 100:.1f}%)"

          # PULO: Mao fechada (mantem pressionado enquanto o gesto durar)
          if predicao == "fechada":
            soltar_tecla_atual()
            if iniciar_pulo():
              print(f">>> PULO INICIADO! (confianca: {confianca:.2f})")
            ultimo_pulo_confirmado_tempo = agora
            texto_acao = "PULANDO [Espaco / Up]"

          else:
            soltar_pulo()

            if (agora - ultimo_comando_tempo) >= DELAY_COMANDO:
              # Movimento para DIREITA
              if predicao in ["apontar_direita", "dois_dedos"]:
                if tecla_atual != "right":
                  pyautogui.keyUp("left")
                  pyautogui.keyDown("right")
                  tecla_atual = "right"
                ultimo_comando_tempo = agora
                texto_acao = "DIREITA [->]"

              # Movimento para ESQUERDA
              elif predicao in ["apontar_esquerda", "indicador"]:
                if tecla_atual != "left":
                  pyautogui.keyUp("right")
                  pyautogui.keyDown("left")
                  tecla_atual = "left"
                ultimo_comando_tempo = agora
                texto_acao = "ESQUERDA [<-]"

              # NEUTRO / PARADO: Mao aberta
              elif predicao == "aberta":
                soltar_tecla_atual()
                texto_acao = "PARADO (Neutro)"

              else:
                soltar_tecla_atual()
                texto_acao = "PARADO"
        else:
          texto_status = f"Incerto ({predicao}: {confianca * 100:.1f}%)"
          soltar_tecla_atual()
          # Mantém o pulo durante oscilações rápidas de confiança
          if (
              pulando
              and (agora - ultimo_pulo_confirmado_tempo)
              < TOLERANCIA_INCERTEZA_PULO
          ):
            texto_acao = "PULANDO [Espaco / Up]"
          else:
            soltar_pulo()
            texto_acao = "PARADO"

        # --- SEGUNDA MÃO (TECLA Z) ---
        if mao_secundaria is not None:
          desenhar_mao(
              frame,
              mao_secundaria,
              cor_pontos=(0, 165, 255),
              cor_linhas=(255, 255, 0),
          )
          pred_sec, conf_sec = prever_gesto(mao_secundaria)
          if conf_sec > 0.65:
            if pred_sec == "fechada":
              if segurar_z():
                print(f">>> TECLA Z SEGURADA! (confianca: {conf_sec:.2f})")
              texto_mao_secundaria = (
                  f"Mao 2: fechada ({conf_sec * 100:.0f}%) -> [Z]"
              )
            else:
              soltar_z()
              texto_mao_secundaria = (
                  f"Mao 2: {pred_sec} ({conf_sec * 100:.0f}%)"
              )
          else:
            soltar_z()
            texto_mao_secundaria = "Mao 2: Incerto"
        else:
          soltar_z()
          texto_mao_secundaria = "Mao 2: Nenhuma"
      else:
        pulso_principal = None
        texto_status = "Nenhuma mao detectada"
        soltar_tecla_atual()
        soltar_pulo()
        soltar_z()
        texto_acao = "PARADO"
        texto_mao_secundaria = "Mao 2: Nenhuma"

      # Exibe informações na janela do vídeo
      cv2.putText(
          frame,
          texto_status,
          (10, 35),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.7,
          (0, 255, 0),
          2,
      )
      cv2.putText(
          frame,
          f"Acao: {texto_acao}",
          (10, 68),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.65,
          (255, 255, 0),
          2,
      )
      cv2.putText(
          frame,
          texto_mao_secundaria,
          (10, 100),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.65,
          (0, 165, 255),
          2,
      )
      cv2.imshow("Hand Controller - Jogo", frame)

      # Fecha se apertar 'q'
      if cv2.waitKey(1) & 0xFF == ord("q"):
        break
finally:
  soltar_tecla_atual(forcar=True)
  soltar_pulo(forcar=True)
  soltar_z(forcar=True)
  camera.release()
  cv2.destroyAllWindows()
  print("Encerrado.")