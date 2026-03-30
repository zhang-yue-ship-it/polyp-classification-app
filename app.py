import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os

# ==================== Page Config ====================
st.set_page_config(
    page_title="Colorectal Polyp Classification System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== Title ====================
st.title("🔬 Colorectal Polyp Classification & Risk Stratification System")
st.markdown("---")

# ==================== Sidebar ====================
with st.sidebar:
    st.header("📋 Instructions")
    st.markdown("""
    1. Upload an endoscopic image (white-light or NBI)
    2. Optional: Enter clinical features
    3. Click **Predict**
    4. View prediction results and treatment recommendations
    """)
    st.markdown("---")
    st.header("⚠️ Disclaimer")
    st.markdown("""
    This system is for **research demonstration only** and **cannot replace clinical diagnosis**.
    Final diagnosis should be based on histopathological examination.
    """)
    st.markdown("---")
    st.header("📊 Model Information")
    st.markdown("""
    - Architecture: MobileNetV2
    - Input size: 224×224
    - Classes: 5 pathological subtypes
    - Validation AUC: 0.8789
    """)

# ==================== Model Definition ====================
class PolypClassifierMobileNet(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.backbone = models.mobilenet_v2(weights=None)
        self.backbone.classifier = nn.Identity()
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(1280, num_classes)
        self.advanced_head = nn.Linear(1280, 2)
        
    def forward(self, x):
        features = self.backbone(x)
        features = self.dropout(features)
        return self.classifier(features), self.advanced_head(features)

@st.cache_resource
def load_model():
    """Load pretrained model"""
    model = PolypClassifierMobileNet(num_classes=5)
    model_path = 'best_model_mobilenet.pth'
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
    else:
        st.warning("Model file not found, using random initialization")
    model.eval()
    return model

# Load model
with st.spinner("Loading model..."):
    model = load_model()
    st.success("Model loaded successfully!")

# Class mapping
class_names = {
    0: "SSL (Sessile Serrated Lesion)",
    1: "HP (Hyperplastic Polyp)",
    2: "TSA (Traditional Serrated Adenoma)",
    3: "TA (Tubular Adenoma)",
    4: "VA (Villous Adenoma)"
}

# Treatment recommendations
treatment_advice = {
    "SSL": {
        "low_risk": "Recommend endoscopic mucosal resection (EMR) or ESD; follow-up colonoscopy in 3-5 years",
        "high_risk": "Recommend ESD; follow-up colonoscopy in 3-6 months"
    },
    "HP": {
        "low_risk": "If <5mm: follow-up; if >5mm or right colon: consider resection",
        "high_risk": "Recommend resection; follow-up in 5-10 years"
    },
    "TSA": {
        "low_risk": "Recommend ESD; follow-up in 3-5 years",
        "high_risk": "Recommend ESD; follow-up in 1-2 years"
    },
    "TA": {
        "low_risk": "Recommend snare polypectomy or EMR; follow-up in 3-5 years",
        "high_risk": "Recommend EMR; follow-up in 1-3 years"
    },
    "VA": {
        "low_risk": "Recommend EMR or ESD; follow-up in 1-3 years",
        "high_risk": "Recommend ESD; follow-up in 6-12 months"
    }
}

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ==================== Main Interface ====================
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📸 Upload Endoscopic Image")
    uploaded_file = st.file_uploader(
        "Select an image (JPG, PNG)",
        type=["jpg", "jpeg", "png"],
        help="Please upload a clear endoscopic image with visible lesion"
    )
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption='Uploaded Image', use_column_width=True)

with col2:
    st.subheader("📊 Clinical Features (Optional)")
    
    col_age, col_size = st.columns(2)
    with col_age:
        age = st.number_input("Age (years)", min_value=18, max_value=100, value=55)
    with col_size:
        size = st.number_input("Lesion size (cm)", min_value=0.1, max_value=10.0, value=1.0, step=0.1)
    
    location = st.selectbox("Lesion location", ["Ileocecal & ascending", "Transverse", "Descending, sigmoid, rectum"])
    
    # Location encoding
    location_binary = 1 if location == "Descending, sigmoid, rectum" else 0
    
    bloody_stool = st.selectbox("Bloody stool", ["No", "Yes"])

# ==================== Prediction Button ====================
if st.button("🔍 Predict", type="primary", use_container_width=True):
    if uploaded_file is None:
        st.warning("Please upload an image first")
    else:
        with st.spinner("Analyzing..."):
            # Image preprocessing
            img_tensor = transform(image).unsqueeze(0)
            
            # Clinical features
            clinical = torch.tensor([
                age / 100.0,
                size / 10.0,
                location_binary
            ], dtype=torch.float32).unsqueeze(0)
            
            # Prediction
            with torch.no_grad():
                class_out, adv_out = model(img_tensor)
                class_probs = torch.softmax(class_out, dim=1)[0]
                pred_class = torch.argmax(class_out, dim=1).item()
                adv_prob = torch.softmax(adv_out, dim=1)[0][1].item()
            
            # Prediction results
            pred_name = class_names[pred_class].split(" ")[0]
            pred_full = class_names[pred_class]
            pred_conf = class_probs[pred_class].item()
            is_advanced = adv_prob > 0.5
            
            # ==================== Display Results ====================
            st.markdown("---")
            st.subheader("📈 Prediction Results")
            
            # Result cards
            col_res1, col_res2, col_res3 = st.columns(3)
            
            with col_res1:
                st.metric("Pathology Type", pred_full, f"{pred_conf:.1%}")
            with col_res2:
                risk_color = "🔴" if is_advanced else "🟢"
                risk_text = f"{risk_color} {adv_prob:.1%}"
                st.metric("Advanced Risk", risk_text)
            with col_res3:
                st.metric("Confidence", f"{pred_conf:.1%}")
            
            # ==================== Treatment Recommendations ====================
            st.markdown("---")
            st.subheader("💊 Clinical Recommendations")
            
            if is_advanced:
                advice = treatment_advice.get(pred_name, {}).get("high_risk", "Recommend endoscopic resection")
                st.error(f"⚠️ **High-Risk Lesion**: {advice}")
            else:
                advice = treatment_advice.get(pred_name, {}).get("low_risk", "Consider follow-up")
                st.success(f"✅ **Low-Risk Lesion**: {advice}")
            
            # ==================== Probability Distribution ====================
            st.markdown("---")
            st.subheader("📊 Probability Distribution")
            
            fig, ax = plt.subplots(figsize=(8, 4))
            names = [class_names[i].split(" ")[0] for i in range(5)]
            colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
            bars = ax.bar(names, class_probs.numpy(), color=colors)
            ax.set_ylim(0, 1)
            ax.set_ylabel('Probability')
            ax.set_title('Probability Distribution by Pathology Type')
            for bar, prob in zip(bars, class_probs.numpy()):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                        f'{prob:.1%}', ha='center', va='bottom', fontsize=9)
            st.pyplot(fig)
            plt.close()
            
            # ==================== Interpretation Guide ====================
            with st.expander("📖 Interpretation Guide"):
                st.markdown("""
                **Pathology Types:**
                - **SSL**: Sessile serrated lesion; has malignant potential, recommend resection
                - **HP**: Hyperplastic polyp; benign, can be followed
                - **TSA**: Traditional serrated adenoma; high-risk lesion, recommend resection
                - **TA**: Tubular adenoma; common adenoma, recommend resection
                - **VA**: Villous adenoma; high-risk lesion, recommend resection
                
                **Advanced Risk:**
                - High Risk (>50%): Recommend aggressive intervention
                - Low Risk (≤50%): Consider follow-up or routine resection
                """)
