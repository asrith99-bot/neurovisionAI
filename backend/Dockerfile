# NeuroVision AI backend. Build from repo root:  docker build -f backend/Dockerfile .
FROM python:3.12-slim
WORKDIR /app
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt
COPY backend ./backend
COPY experiments/real_out/tiny_vit.pt ./experiments/real_out/tiny_vit.pt
COPY experiments/prod_out ./experiments/prod_out
COPY experiments/compare_2d.py ./experiments/compare_2d.py
COPY stage2_cognitive ./stage2_cognitive
COPY stage3_multimodal/fusion_model.py ./stage3_multimodal/fusion_model.py
COPY stage3_multimodal/posterior_fusion.pt ./stage3_multimodal/posterior_fusion.pt
COPY stage4_explain ./stage4_explain
WORKDIR /app/backend
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
