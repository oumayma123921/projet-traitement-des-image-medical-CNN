from flask import Flask, render_template, request
from PIL import Image
import torch
import torchvision.transforms as transforms
from transformers import T5Tokenizer, T5ForConditionalGeneration
from torchvision import models
import torch.nn as nn
import os
import uuid

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Charger modèle texte (T5)
tokenizer_t5 = T5Tokenizer.from_pretrained("modele/t5_medical")
model_t5 = T5ForConditionalGeneration.from_pretrained("modele/t5_medical")

# Charger modèle image (ResNet50)
NUM_CLASSES = 170  # Change si tu as un nombre de classes différent
model_img = models.resnet50(pretrained=False)
model_img.fc = nn.Linear(model_img.fc.in_features, NUM_CLASSES)
model_img.load_state_dict(torch.load("modele/model_image_resnet50.pth", map_location='cpu'))
model_img.eval()

# Charger labels depuis fichier texte
with open("modele/labels.txt", "r", encoding="utf-8") as f:
    lines = f.read().splitlines()
idx2label = {i: label for i, label in enumerate(lines)}

# Transformations image
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def predict_treatment_from_text(text):
    input_text = "analyse médicale: " + text
    inputs = tokenizer_t5.encode(input_text, return_tensors="pt", max_length=512, truncation=True)
    outputs = model_t5.generate(inputs, max_length=128, num_beams=4, early_stopping=True)
    return tokenizer_t5.decode(outputs[0], skip_special_tokens=True)

def predict_treatment_from_image(image_path):
    image = Image.open(image_path).convert("RGB")
    img_tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model_img(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        print(f"DEBUG - Classe prédite (index): {pred}")
        print(f"DEBUG - Label prédite: {idx2label.get(pred, 'Classe inconnue')}")
    return idx2label.get(pred, "Classe inconnue")

@app.route("/", methods=["GET", "POST"])
def index():
    treatment = ""
    error = None

    if request.method == "POST":
        desc = request.form.get("description", "").strip()
        image_file = request.files.get("image", None)

        if desc:
            treatment = predict_treatment_from_text(desc)
        elif image_file and image_file.filename != "":
            ext = os.path.splitext(image_file.filename)[1]
            filename = f"{uuid.uuid4().hex}{ext}"
            image_path = os.path.join(UPLOAD_FOLDER, filename)
            image_file.save(image_path)
            treatment = predict_treatment_from_image(image_path)
        else:
            error = "Veuillez entrer une description ou uploader une image."

    return render_template("index.html", treatment=treatment, error=error)

if __name__ == "__main__":
    app.run(debug=True)
