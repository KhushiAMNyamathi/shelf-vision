# Shelf Vision — Price & Promotion Extractor
TCS AMD Hackathon | MULTIMODAL 009

## What it does
Upload a shelf photo or promotional flyer → AI extracts all prices and promotions → structured JSON output

## Stack
- Qwen2-VL-7B (vision-language model)
- vLLM on AMD ROCm MI300X
- OpenCV preprocessing
- Gradio UI + FastAPI backend

## Run locally (UI only, no model)
pip install -r requirements.txt
python app/main.py

## Run on AMD notebook
git clone https://github.com/YOURNAME/shelf-vision
pip install vllm==0.7.1
python app/main.py