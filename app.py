import gradio as gr
from PIL import Image
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

# ----------------------------
# Load model directly from HF Hub
# ----------------------------
processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# ----------------------------
# Prediction Function
# ----------------------------
def predict(image):
    if image is None:
        return "Please upload an image."

    image = Image.fromarray(image).convert("RGB")

    pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)

    generated_ids = model.generate(pixel_values)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    return text

# ----------------------------
# Gradio UI
# ----------------------------
interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Upload Handwritten Text"),
    outputs=gr.Textbox(label="Recognized Text"),
    title="✍️ Handwritten Text Recognition (OCR)",
    description="Upload handwritten notes, digits, or paragraphs. Powered by TrOCR."
)

# ----------------------------
# Launch
# ----------------------------
if __name__ == "__main__":
    interface.launch()