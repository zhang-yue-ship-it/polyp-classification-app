import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import os

# ==================== 页面配置 ====================
st.set_page_config(
    page_title="结直肠息肉病理分型系统",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== 标题 ====================
st.title("🔬 结直肠息肉病理分型智能辅助系统")
st.markdown("---")

# ==================== 侧边栏 ====================
with st.sidebar:
    st.header("📋 使用说明")
    st.markdown("""
    1. 上传内镜图片（白光或NBI）
    2. 可选：输入临床特征
    3. 点击「开始预测」
    4. 查看预测结果和治疗建议
    """)
    st.markdown("---")
    st.header("⚠️ 免责声明")
    st.markdown("""
    本系统仅供研究演示，**不能替代临床诊断**。
    最终诊断请以病理检查为准。
    """)
    st.markdown("---")
    st.header("📊 模型信息")
    st.markdown("""
    - 模型架构: MobileNetV2
    - 输入尺寸: 224×224
    - 分类类别: 5种病理类型
    - 验证集AUC: 0.8789
    """)


# ==================== 模型定义 ====================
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
    """加载预训练模型"""
    model = PolypClassifierMobileNet(num_classes=5)
    model_path = 'best_model_mobilenet.pth'
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
    else:
        st.warning("模型文件不存在，使用随机初始化")
    model.eval()
    return model


# 加载模型
with st.spinner("加载模型中..."):
    model = load_model()
    st.success("模型加载成功！")

# 类别映射
class_names = {
    0: "SSL (无蒂锯齿状病变)",
    1: "HP (增生性息肉)",
    2: "TSA (传统锯齿状腺瘤)",
    3: "TA (管状腺瘤)",
    4: "VA (绒毛管状腺瘤)"
}

# 治疗建议
treatment_advice = {
    "SSL": {
        "low_risk": "建议内镜下黏膜切除术（EMR）或ESD，3-5年复查肠镜",
        "high_risk": "建议ESD，3-6个月复查肠镜"
    },
    "HP": {
        "low_risk": "若<5mm可随访，若>5mm或右半结肠可考虑切除",
        "high_risk": "建议切除，5-10年复查"
    },
    "TSA": {
        "low_risk": "建议ESD切除，3-5年复查",
        "high_risk": "建议ESD，1-2年复查"
    },
    "TA": {
        "low_risk": "建议圈套器或EMR切除，3-5年复查",
        "high_risk": "建议EMR，1-3年复查"
    },
    "VA": {
        "low_risk": "建议EMR或ESD，1-3年复查",
        "high_risk": "建议ESD，6-12个月复查"
    }
}

# 图像预处理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ==================== 主界面 ====================
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📸 上传内镜图片")
    uploaded_file = st.file_uploader(
        "选择图片 (支持 JPG, PNG)",
        type=["jpg", "jpeg", "png"],
        help="请上传清晰的内镜图片，病灶应清晰可见"
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption='上传的图片', use_column_width=True)

with col2:
    st.subheader("📊 临床特征 (可选)")

    col_age, col_size = st.columns(2)
    with col_age:
        age = st.number_input("年龄 (岁)", min_value=18, max_value=100, value=55)
    with col_size:
        size = st.number_input("病灶大小 (cm)", min_value=0.1, max_value=10.0, value=1.0, step=0.1)

    location = st.selectbox("病灶位置", ["回盲部及升结肠", "横结肠", "降结肠及乙状结肠、直肠"])

    # 位置编码
    location_map = {
        "回盲部及升结肠": 0,
        "横结肠": 1,
        "降结肠及乙状结肠、直肠": 2
    }
    location_binary = 1 if location == "降结肠及乙状结肠、直肠" else 0

    bloody_stool = st.selectbox("血便", ["无", "有"])

# ==================== 预测按钮 ====================
if st.button("🔍 开始预测", type="primary", use_container_width=True):
    if uploaded_file is None:
        st.warning("请先上传图片")
    else:
        with st.spinner("正在分析..."):
            # 图像预处理
            img_tensor = transform(image).unsqueeze(0)

            # 临床特征
            clinical = torch.tensor([
                age / 100.0,
                size / 10.0,
                location_binary
            ], dtype=torch.float32).unsqueeze(0)

            # 预测
            with torch.no_grad():
                class_out, adv_out = model(img_tensor)
                class_probs = torch.softmax(class_out, dim=1)[0]
                pred_class = torch.argmax(class_out, dim=1).item()
                adv_prob = torch.softmax(adv_out, dim=1)[0][1].item()

            # 预测结果
            pred_name = class_names[pred_class].split(" ")[0]  # 提取缩写
            pred_full = class_names[pred_class]
            pred_conf = class_probs[pred_class].item()
            is_advanced = adv_prob > 0.5

            # ==================== 显示结果 ====================
            st.markdown("---")
            st.subheader("📈 预测结果")

            # 结果卡片
            col_res1, col_res2, col_res3 = st.columns(3)

            with col_res1:
                st.metric("病理类型", pred_full, f"{pred_conf:.1%}")
            with col_res2:
                risk_color = "🔴" if is_advanced else "🟢"
                risk_text = f"{risk_color} {adv_prob:.1%}"
                st.metric("进展期风险", risk_text)
            with col_res3:
                st.metric("置信度", f"{pred_conf:.1%}")

            # ==================== 治疗建议 ====================
            st.markdown("---")
            st.subheader("💊 临床建议")

            if is_advanced:
                advice = treatment_advice.get(pred_name, {}).get("high_risk", "建议内镜下切除")
                st.error(f"⚠️ **高风险病变**：{advice}")
            else:
                advice = treatment_advice.get(pred_name, {}).get("low_risk", "建议定期随访")
                st.success(f"✅ **低风险病变**：{advice}")

            # ==================== 概率分布图 ====================
            st.markdown("---")
            st.subheader("📊 各类别概率分布")

            fig, ax = plt.subplots(figsize=(8, 4))
            names = [class_names[i].split(" ")[0] for i in range(5)]
            colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
            bars = ax.bar(names, class_probs.numpy(), color=colors)
            ax.set_ylim(0, 1)
            ax.set_ylabel('概率')
            ax.set_title('病理类型概率分布')
            for bar, prob in zip(bars, class_probs.numpy()):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                        f'{prob:.1%}', ha='center', va='bottom', fontsize=9)
            st.pyplot(fig)
            plt.close()

            # ==================== 置信度说明 ====================
            with st.expander("📖 结果解读说明"):
                st.markdown("""
                **病理类型说明：**
                - **SSL**：无蒂锯齿状病变，有恶变潜能，建议切除
                - **HP**：增生性息肉，良性，可随访
                - **TSA**：传统锯齿状腺瘤，高危病变，建议切除
                - **TA**：管状腺瘤，常见腺瘤，建议切除
                - **VA**：绒毛管状腺瘤，高危病变，建议切除

                **进展期风险：**
                - 高风险 (>50%)：建议积极干预
                - 低风险 (≤50%)：可考虑随访或常规切除
                """)