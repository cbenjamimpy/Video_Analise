import importlib.metadata

for pkg in ["streamlit", "opencv-python-headless", "pandas", "matplotlib"]:
    try:
        print(f"VERSAO_DEPLOY {pkg}=={importlib.metadata.version(pkg)}")
    except importlib.metadata.PackageNotFoundError:
        print(f"VERSAO_DEPLOY {pkg}=nao_instalado")

import os
import tempfile

import cv2
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Análise de Vídeo - Movimentos",
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 Análise de Vídeo e Detecção de Movimentos")
st.markdown("Envie um vídeo para detectar automaticamente os intervalos de movimento e calcular tempos.")
st.markdown("Atenção BETA: Aplicação ainda em desenvolvimento.")

if "df_movimentos" not in st.session_state:
    st.session_state.df_movimentos = None

if "video_atual" not in st.session_state:
    st.session_state.video_atual = None

uploaded_file = st.file_uploader(
    "Selecione um arquivo de vídeo",
    type=["mp4", "avi", "mov", "mkv"],
)

if uploaded_file is not None:
    identificador_video = (uploaded_file.name, uploaded_file.size)
    if st.session_state.video_atual != identificador_video:
        st.session_state.video_atual = identificador_video
        st.session_state.df_movimentos = None

    col_video, _ = st.columns([1, 2])
    with col_video:
        st.video(uploaded_file)

    col1, col2 = st.columns(2)
    with col1:
        limiar_movimento = st.slider(
            "Limiar de sensibilidade de movimento (%)",
            min_value=0.1,
            max_value=15.0,
            value=2.0,
            step=0.1,
            help="Percentual mínimo de pixels alterados entre frames para considerar movimento.",
        )
    with col2:
        duracao_minima = st.slider(
            "Duração mínima do movimento (segundos)",
            min_value=0.1,
            max_value=5.0,
            value=0.5,
            step=0.1,
            help="Ignora movimentos mais curtos que esse tempo.",
        )

    if st.button("🔍 Analisar Movimentos", type="primary"):
        caminho_temp = None
        cap = None

        try:
            extensao = os.path.splitext(uploaded_file.name)[1] or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=extensao) as temp_file:
                temp_file.write(uploaded_file.getvalue())
                caminho_temp = temp_file.name

            cap = cv2.VideoCapture(caminho_temp)
            if not cap.isOpened():
                st.error("Não foi possível abrir o vídeo enviado.")
            else:
                fps = cap.get(cv2.CAP_PROP_FPS)
                if not fps or fps <= 0:
                    fps = 30.0

                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                barra_progresso = st.progress(0)
                status_texto = st.empty()

                frame_anterior = None
                em_movimento = False
                tempo_inicio = 0.0
                ultimo_tempo = 0.0
                frame_idx = 0
                movimentos = []

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    frame_idx += 1
                    tempo_atual = frame_idx / fps
                    ultimo_tempo = tempo_atual

                    cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    cinza = cv2.GaussianBlur(cinza, (21, 21), 0)

                    if frame_anterior is not None:
                        diff = cv2.absdiff(frame_anterior, cinza)
                        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                        pixels_alterados = cv2.countNonZero(thresh)
                        total_pixels = thresh.size
                        pct_movimento = (pixels_alterados / total_pixels) * 100

                        if pct_movimento > limiar_movimento:
                            if not em_movimento:
                                tempo_inicio = tempo_atual
                                em_movimento = True
                        else:
                            if em_movimento:
                                duracao = tempo_atual - tempo_inicio
                                if duracao >= duracao_minima:
                                    idx_mov = len(movimentos) + 1
                                    movimentos.append({
                                        "Movimento": idx_mov,
                                        "Atividade": f"Atividade {idx_mov}",
                                        "Início (s)": round(tempo_inicio, 2),
                                        "Fim (s)": round(tempo_atual, 2),
                                        "Duração (s)": round(duracao, 2),
                                    })
                                em_movimento = False

                    frame_anterior = cinza

                    if total_frames > 0 and frame_idx % 10 == 0:
                        progresso = min(frame_idx / total_frames, 1.0)
                        barra_progresso.progress(progresso)
                        status_texto.text(f"Processando frame {frame_idx} de {total_frames}...")

                if em_movimento:
                    duracao = ultimo_tempo - tempo_inicio
                    if duracao >= duracao_minima:
                        idx_mov = len(movimentos) + 1
                        movimentos.append({
                            "Movimento": idx_mov,
                            "Atividade": f"Atividade {idx_mov}",
                            "Início (s)": round(tempo_inicio, 2),
                            "Fim (s)": round(ultimo_tempo, 2),
                            "Duração (s)": round(duracao, 2),
                        })

                barra_progresso.progress(1.0)
                status_texto.text("Análise concluída!")

                st.session_state.df_movimentos = pd.DataFrame(movimentos)

        except Exception as e:
            st.error(f"Ocorreu um erro durante o processamento: {e}")

        finally:
            if cap is not None:
                cap.release()
            if caminho_temp and os.path.exists(caminho_temp):
                try:
                    os.remove(caminho_temp)
                except OSError:
                    pass

    df_resultado = st.session_state.df_movimentos
    if df_resultado is not None:
        if df_resultado.empty:
            st.warning(
                "Nenhum movimento atendeu aos critérios configurados. "
                "Tente diminuir o limiar de movimento ou a duração mínima."
            )
        else:
            st.subheader("📋 Tabela de Movimentos Detectados")
            st.caption("Você pode renomear a coluna 'Atividade' diretamente na tabela.")

            df_editado = st.data_editor(
                df_resultado,
                column_config={
                    "Movimento": st.column_config.NumberColumn(disabled=True),
                    "Atividade": st.column_config.TextColumn("Atividade"),
                    "Início (s)": st.column_config.NumberColumn(format="%.2f", disabled=True),
                    "Fim (s)": st.column_config.NumberColumn(format="%.2f", disabled=True),
                    "Duração (s)": st.column_config.NumberColumn(format="%.2f", disabled=True),
                },
                use_container_width=True,
                hide_index=True,
                key="editor_movimentos",
            )
            st.session_state.df_movimentos = df_editado

            st.subheader("📊 Métricas Gerais")
            c1, c2, c3 = st.columns(3)
            c1.metric("Quantidade de Movimentos", len(df_editado))
            c2.metric("Tempo Médio por Movimento", f"{df_editado['Duração (s)'].mean():.2f} s")
            c3.metric("Tempo Total em Movimento", f"{df_editado['Duração (s)'].sum():.2f} s")

            st.subheader("📈 Duração por Movimento / Atividade")
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.bar(df_editado["Atividade"], df_editado["Duração (s)"], color="#2b6cb0")
            ax.set_xlabel("Atividade")
            ax.set_ylabel("Duração (s)")
            ax.set_title("Tempo de duração de cada movimento detectado")
            plt.xticks(rotation=25, ha="right")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            csv_bytes = df_editado.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="💾 Baixar Resultados em CSV",
                data=csv_bytes,
                file_name="movimentos_detectados.csv",
                mime="text/csv",
            )
else:
    st.info("👆 Faça o upload de um vídeo para iniciar a análise.")