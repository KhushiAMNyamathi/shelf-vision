import base64
import json
import time
from io import BytesIO

import gradio as gr
from PIL import Image

from preprocessor import ShelfImagePreprocessor

# ── Model loader ──────────────────────────────
def load_model():
    from vllm import LLM
    print("Loading Qwen2-VL-7B...")
    llm = LLM(
        model="Qwen/Qwen2-VL-7B-Instruct",
        dtype="float16",
        max_model_len=4096,
        gpu_memory_utilization=0.4,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 1},
    )
    print("Model ready!")
    return llm


# ── Core processing ───────────────────────────
def process_image(image, use_exposure, use_denoise, use_sharpen):
    if image is None:
        return None, "Please upload an image.", "{}", []

    start = time.time()

    # Convert PIL to bytes
    buf = BytesIO()
    image.save(buf, format="JPEG")
    img_bytes = buf.getvalue()

    # Preprocess
    preprocessor = ShelfImagePreprocessor()
    img_b64 = preprocessor.process(img_bytes)

    # Show preprocessed image
    img_data = base64.b64decode(img_b64)
    processed_pil = Image.open(BytesIO(img_data))

    # Run model if loaded, else show demo output
    try:
        from extractor import ShelfExtractor
        extractor = ShelfExtractor(llm)
        result = extractor.extract(img_b64)
    except Exception as e:
        result = {
            "products": [
                {
                    "name": "Demo Product A",
                    "brand": "BrandX",
                    "mrp": "₹199",
                    "sale_price": "₹149",
                    "discount": "25% off",
                    "promotion": None,
                    "currency": "INR",
                    "confidence": "high"
                },
                {
                    "name": "Demo Product B",
                    "brand": "BrandY",
                    "mrp": "₹299",
                    "sale_price": "₹299",
                    "discount": None,
                    "promotion": "Buy 2 Get 1 Free",
                    "currency": "INR",
                    "confidence": "medium"
                }
            ],
            "store_offers": "Weekend Sale — Up to 40% off",
            "image_quality": "good",
            "notes": f"Demo mode — {str(e)[:60]}"
        }

    elapsed = time.time() - start

    # Summary
    products = result.get("products", [])
    n = len(products)
    discounts = [p for p in products if p.get("discount")]
    promos = [p for p in products if p.get("promotion")]
    store = result.get("store_offers")

    summary = f"✅ Found {n} product(s) in {elapsed:.1f}s\n"
    summary += f"🏷️  {len(discounts)} with discounts\n"
    summary += f"🎁  {len(promos)} with promotions\n"
    if store:
        summary += f"🏪  Store offer: {store}\n"
    summary += f"📷  Image quality: {result.get('image_quality', 'unknown')}"

    # Table
    table = []
    for p in products:
        table.append([
            p.get("name", "—"),
            p.get("brand", "—"),
            p.get("mrp", "—"),
            p.get("sale_price", "—"),
            p.get("discount", "—"),
            p.get("promotion", "—"),
            p.get("confidence", "—"),
        ])

    json_str = json.dumps(result, indent=2)

    return processed_pil, summary, json_str, table


# ── Gradio UI ─────────────────────────────────
def build_ui():
    with gr.Blocks(title="Shelf Vision", theme=gr.themes.Soft()) as demo:

        gr.Markdown("""
        # 🛒 Shelf Vision — Price & Promotion Extractor
        **TCS AMD Hackathon | MULTIMODAL 009**
        Upload a shelf photo or promotional flyer to extract all pricing and promotional data automatically.
        """)

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(
                    type="pil",
                    label="Upload shelf image or flyer",
                    height=280,
                )
                with gr.Row():
                    use_exposure = gr.Checkbox(label="Exposure fix", value=True)
                    use_denoise  = gr.Checkbox(label="Denoise",       value=True)
                    use_sharpen  = gr.Checkbox(label="Sharpen",       value=True)

                run_btn = gr.Button(
                    "Extract Prices & Promotions",
                    variant="primary",
                    size="lg"
                )

            with gr.Column(scale=1):
                processed_img = gr.Image(
                    label="Preprocessed image (what AI sees)",
                    height=280,
                )
                summary_out = gr.Textbox(
                    label="Summary",
                    lines=6,
                    interactive=False,
                )

        gr.Markdown("### 📋 Extracted Products")
        table_out = gr.Dataframe(
            headers=["Product", "Brand", "MRP", "Sale Price", "Discount", "Promotion", "Confidence"],
            datatype=["str"] * 7,
            interactive=False,
            wrap=True,
        )

        gr.Markdown("### 🔧 Raw JSON Output")
        json_out = gr.Code(
            language="json",
            label="Full extraction result",
            lines=12,
        )

        run_btn.click(
            fn=process_image,
            inputs=[image_input, use_exposure, use_denoise, use_sharpen],
            outputs=[processed_img, summary_out, json_out, table_out],
        )

        gr.Markdown("""
        ---
        **Pipeline:** Image → Exposure fix → Denoise → Sharpen → Qwen2-VL-7B (AMD MI300X) → JSON
        """)

    return demo


# ── Entry point ───────────────────────────────
if __name__ == "__main__":
    # Try to load model (works on AMD notebook, skips on laptop)
    try:
        llm = load_model()
    except Exception as e:
        print(f"No GPU model loaded: {e}")
        print("Running in demo mode...")
        llm = None

    ui = build_ui()
    ui.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
    )