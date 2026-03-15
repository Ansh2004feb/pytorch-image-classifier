# main.py - AI Image Classifier with Vision Transformer

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import torch
import timm
from PIL import Image
import io
import os
import urllib.request

# Create app
app = FastAPI(title="AI Image Classifier")

# Create static folder
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# ============================================
# LOAD MODERN AI MODEL (Vision Transformer)
# ============================================
print("🔄 Loading Vision Transformer model... This may take a moment...")

# Use Vision Transformer (much more accurate than ResNet18)
model = timm.create_model('vit_base_patch16_224', pretrained=True)
model.eval()
print("✅ Vision Transformer loaded successfully!")

# Get the right preprocessing for this model
data_config = timm.data.resolve_model_data_config(model)
transform = timm.data.create_transform(**data_config)
print("✅ Image preprocessing configured")

# ============================================
# LOAD AND CLEAN CLASS NAMES
# ============================================
print("🔄 Loading class names...")

# Download ImageNet class labels
url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
with urllib.request.urlopen(url) as response:
    raw_classes = [line.decode('utf-8').strip() for line in response.readlines()]

# Create cleaner, more readable class names
classes = []
for c in raw_classes:
    # Take first part before comma
    clean = c.split(',')[0]
    # Remove parentheses and content inside
    if '(' in clean:
        clean = clean.split('(')[0]
    # Remove special characters and extra spaces
    clean = ' '.join(clean.split())
    # Capitalize properly
    clean = clean.strip().capitalize()
    classes.append(clean)

print(f"✅ Loaded {len(classes)} cleaned categories")
print(f"📋 Sample: {classes[0:5]}")

# ============================================
# CATEGORY MAPPING for better results
# ============================================
def get_general_category(class_name, confidence):
    """Map specific classes to general categories with emojis"""
    
    class_lower = class_name.lower()
    
    # Animals
    if any(word in class_lower for word in ['dog', 'retriever', 'poodle', 'terrier', 'spaniel', 'husky', 'wolf']):
        return f"🐕 Dog ({class_name})"
    elif any(word in class_lower for word in ['cat', 'kitty', 'tabby', 'siamese', 'persian', 'leopard', 'lion', 'tiger']):
        return f"🐈 Cat/Feline ({class_name})"
    elif any(word in class_lower for word in ['bird', 'eagle', 'hawk', 'sparrow', 'robin', 'finch', 'parrot', 'crow']):
        return f"🦅 Bird ({class_name})"
    elif any(word in class_lower for word in ['horse', 'pony', 'zebra', 'donkey']):
        return f"🐎 Horse ({class_name})"
    elif any(word in class_lower for word in ['cow', 'bull', 'calf', 'bison']):
        return f"🐄 Cow ({class_name})"
    elif any(word in class_lower for word in ['fish', 'shark', 'tuna', 'salmon', 'goldfish']):
        return f"🐠 Fish ({class_name})"
    
    # Vehicles
    elif any(word in class_lower for word in ['car', 'sedan', 'coupe', 'convertible', 'limousine', 'beach wagon']):
        return f"🚗 Car ({class_name})"
    elif any(word in class_lower for word in ['truck', 'pickup', 'lorry', 'ambulance', 'fire engine']):
        return f"🚚 Truck/Vehicle ({class_name})"
    elif any(word in class_lower for word in ['motorcycle', 'scooter', 'moped']):
        return f"🏍️ Motorcycle ({class_name})"
    elif any(word in class_lower for word in ['airplane', 'airliner', 'jet', 'aircraft']):
        return f"✈️ Airplane ({class_name})"
    elif any(word in class_lower for word in ['boat', 'ship', 'yacht', 'canoe', 'raft']):
        return f"🚢 Boat ({class_name})"
    elif any(word in class_lower for word in ['bicycle', 'bike']):
        return f"🚲 Bicycle ({class_name})"
    
    # Furniture & Household
    elif any(word in class_lower for word in ['chair', 'seat', 'stool', 'throne']):
        return f"🪑 Chair ({class_name})"
    elif any(word in class_lower for word in ['table', 'desk', 'counter', 'bench']):
        return f"🪑 Table/Desk ({class_name})"
    elif any(word in class_lower for word in ['sofa', 'couch', 'loveseat']):
        return f"🛋️ Sofa ({class_name})"
    elif any(word in class_lower for word in ['bed', 'bunk', 'cot']):
        return f"🛏️ Bed ({class_name})"
    elif any(word in class_lower for word in ['lamp', 'light', 'chandelier']):
        return f"💡 Lamp ({class_name})"
    
    # Food
    elif any(word in class_lower for word in ['pizza', 'pie', 'calzone']):
        return f"🍕 Pizza ({class_name})"
    elif any(word in class_lower for word in ['burger', 'hamburger', 'cheeseburger']):
        return f"🍔 Burger ({class_name})"
    elif any(word in class_lower for word in ['fries', 'french fries']):
        return f"🍟 French Fries ({class_name})"
    elif any(word in class_lower for word in ['sandwich', 'sub', 'wrap']):
        return f"🥪 Sandwich ({class_name})"
    elif any(word in class_lower for word in ['cake', 'pastry', 'dessert', 'cupcake']):
        return f"🍰 Cake/Dessert ({class_name})"
    elif any(word in class_lower for word in ['fruit', 'apple', 'banana', 'orange', 'strawberry', 'grape']):
        return f"🍎 Fruit ({class_name})"
    
    # Flowers & Plants
    elif any(word in class_lower for word in ['flower', 'rose', 'sunflower', 'daisy', 'tulip', 'orchid', 'lily']):
        return f"🌸 Flower ({class_name})"
    elif any(word in class_lower for word in ['tree', 'oak', 'palm', 'pine', 'maple']):
        return f"🌲 Tree ({class_name})"
    elif any(word in class_lower for word in ['plant', 'leaf', 'fern', 'moss']):
        return f"🌿 Plant ({class_name})"
    
    # Weather & Nature
    elif any(word in class_lower for word in ['rainbow']):
        return f"🌈 Rainbow ({class_name})"
    elif any(word in class_lower for word in ['snow', 'ice', 'glacier']):
        return f"❄️ Snow/Ice ({class_name})"
    elif any(word in class_lower for word in ['mountain', 'volcano', 'cliff']):
        return f"🏔️ Mountain ({class_name})"
    elif any(word in class_lower for word in ['ocean', 'sea', 'lake', 'river', 'water']):
        return f"💧 Water ({class_name})"
    
    # People
    elif any(word in class_lower for word in ['person', 'man', 'woman', 'boy', 'girl', 'human']):
        return f"👤 Person ({class_name})"
    elif any(word in class_lower for word in ['baby', 'infant']):
        return f"👶 Baby ({class_name})"
    
    # Electronics
    elif any(word in class_lower for word in ['computer', 'laptop', 'notebook']):
        return f"💻 Computer ({class_name})"
    elif any(word in class_lower for word in ['phone', 'smartphone', 'cell']):
        return f"📱 Phone ({class_name})"
    elif any(word in class_lower for word in ['camera', 'photograph']):
        return f"📷 Camera ({class_name})"
    elif any(word in class_lower for word in ['tv', 'television', 'monitor', 'screen']):
        return f"📺 TV/Screen ({class_name})"
    
    # Books & Documents
    elif any(word in class_lower for word in ['book', 'magazine', 'journal', 'library']):
        return f"📚 Book ({class_name})"
    elif any(word in class_lower for word in ['newspaper', 'paper', 'document']):
        return f"📰 Newspaper ({class_name})"
    
    # Default: return original but cleaned
    return f"{class_name}"

# ============================================
# API ENDPOINTS
# ============================================

@app.get("/", response_class=HTMLResponse)
async def read_root():
    with open("static/index.html", "r", encoding='utf-8', errors='ignore') as f:
        return f.read()

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        
        # Apply preprocessing
        image_tensor = transform(image).unsqueeze(0)
        
        # Make prediction
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            top5_prob, top5_indices = torch.topk(probabilities, 5)
        
        # Format results
        results = []
        for i in range(5):
            idx = top5_indices[i].item()
            conf = top5_prob[i].item() * 100
            
            # Get original class name
            original_class = classes[idx] if idx < len(classes) else f"Class {idx}"
            
            # Convert to general category with emoji
            display_class = get_general_category(original_class, conf)
            
            results.append({
                "class": display_class,
                "original": original_class,
                "confidence": round(conf, 2)
            })
        
        # Print to terminal for debugging
        print(f"\n🔍 PREDICTIONS for {file.filename}:")
        for r in results:
            print(f"  • {r['class']}: {r['confidence']}%")
        
        return {
            "success": True, 
            "predictions": results,
            "model": "Vision Transformer"
        }
    
    except Exception as e:
        print(f"❌ ERROR: {str(e)}")
        return {"success": False, "error": str(e)}

@app.get("/health")
async def health():
    return {
        "status": "healthy", 
        "model": "Vision Transformer",
        "classes": len(classes)
    }

@app.get("/model-info")
async def model_info():
    return {
        "model": "vit_base_patch16_224",
        "description": "Vision Transformer - much more accurate than ResNet18",
        "classes": len(classes),
        "transform": str(transform)
    }