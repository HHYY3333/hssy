import streamlit as st
import numpy as np
from PIL import Image
import io
import cv2
import tensorflow as tf
from tensorflow.keras.utils import img_to_array

# ✅ 修复导入：把 model 换成正确的 attention_multiscale_gan
from unet_baseline import build_basic_unet, calculate_psnr, calculate_ssim
from unet_cbam import build_unet_cbam
from multiscale_gan_no_att import build_multiscale_gan_no_att
from attention_multiscale_gan import build_improved_attention_multiscale_gan  # 这里修复
from data import simulate_rock_art_damage

# 页面基础配置
st.set_page_config(
    page_title="花山岩画修复系统",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义样式
st.markdown("""
    <style>
    .main-title {
        font-size: 32px;
        color: #2E8B57;
        font-weight: bold;
        text-align: center;
        margin-bottom: 20px;
    }
    .model-card {
        padding: 15px;
        border-radius: 8px;
        background-color: #f0f8f5;
        margin-bottom: 10px;
    }
    .model-title {
        font-size: 18px;
        color: #235542;
        font-weight: 600;
    }
    .img-caption {
        font-size: 16px;
        color: #183d2e;
        font-weight: 500;
        text-align: center;
        margin-top: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# 加载模型
@st.cache_resource
def load_repair_model(model_name):
    IMG_SIZE = 256
    if model_name == "传统图像补全模型":
        model = build_basic_unet(input_shape=(IMG_SIZE, IMG_SIZE, 3))
        model.load_weights("./models/unet_best.weights.h5")
    elif model_name == "CNN纹理修复模型":
        model = build_unet_cbam(input_shape=(IMG_SIZE, IMG_SIZE, 3))
        model.load_weights("./models/unet_cbam_best.weights.h5")
    elif model_name == "GAN风格迁移模型":
        model = build_multiscale_gan_no_att(input_shape=(IMG_SIZE, IMG_SIZE, 3))
        model.load_weights("./models/multiscale_gan_no_att_best.weights.h5")
    elif model_name == "注意力增强多尺度GAN修复模型":
        model = build_improved_attention_multiscale_gan(input_shape=(IMG_SIZE, IMG_SIZE, 3))
        model.load_weights("./models/improved_attention_gan_best.weights.h5")
    return model

# 图像预处理
def preprocess_image(image):
    IMG_SIZE = 256
    image = image.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
    img_array = img_to_array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array, image

# 标题
st.markdown('<div class="main-title">花山岩画修复系统</div>', unsafe_allow_html=True)

# 侧边栏
with st.sidebar:
    st.header("📌 修复模型选择")
    
    st.markdown('<div class="model-card">', unsafe_allow_html=True)
    st.markdown('<div class="model-title">1. 传统图像补全模型</div>', unsafe_allow_html=True)
    st.write("基于U-Net的基础修复，适配岩画基础缺损修复")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="model-card">', unsafe_allow_html=True)
    st.markdown('<div class="model-title">2. CNN纹理修复模型</div>', unsafe_allow_html=True)
    st.write("U-Net+CBAM注意力机制，精准还原岩画笔触细节")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="model-card">', unsafe_allow_html=True)
    st.markdown('<div class="model-title">3. GAN风格迁移模型</div>', unsafe_allow_html=True)
    st.write("多尺度GAN（无注意力），还原岩画原始色彩与风格")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="model-card">', unsafe_allow_html=True)
    st.markdown('<div class="model-title">4. 注意力增强多尺度GAN修复模型</div>', unsafe_allow_html=True)
    st.write("改进版注意力增强多尺度GAN，全方位修复缺损区域")
    st.markdown('</div>', unsafe_allow_html=True)

    selected_model = st.selectbox(
        "请选择修复模型",
        ["传统图像补全模型", "CNN纹理修复模型", "GAN风格迁移模型", "注意力增强多尺度GAN修复模型"]
    )

    st.subheader("⚙️ 修复参数")
    repair_strength = st.slider("修复强度", 0.1, 1.0, 0.7)
    detail_preserve = st.slider("细节保留度", 0.1, 1.0, 0.8)

# 三列布局
col1, col2, col3 = st.columns(3, gap="large")

# 初始化状态
if "original_image" not in st.session_state:
    st.session_state["original_image"] = None
if "degraded_image" not in st.session_state:
    st.session_state["degraded_image"] = None
if "repaired_image" not in st.session_state:
    st.session_state["repaired_image"] = None
if "metrics" not in st.session_state:
    st.session_state["metrics"] = None

# 原始图像
with col1:
    st.subheader("📤 原始岩画图像")
    uploaded_file = st.file_uploader(
        "支持格式：JPG、PNG、BMP", 
        type=["jpg", "png", "bmp"],
        key="original_uploader"
    )
    
    if uploaded_file is not None:
        original_image = Image.open(uploaded_file).convert("RGB")
        st.session_state["original_image"] = original_image
        st.image(original_image, caption="原始岩画", use_column_width=True)
        
        _, processed_original = preprocess_image(original_image)
        degraded_array = simulate_rock_art_damage(
            img_to_array(processed_original)/255.0, 
            img_size=256
        )
        degraded_image = Image.fromarray((degraded_array * 255).astype(np.uint8))
        st.session_state["degraded_image"] = degraded_image
    else:
        st.info("请上传岩画图片以开始处理")
        st.session_state["original_image"] = None
        st.session_state["degraded_image"] = None
        st.session_state["repaired_image"] = None
        st.session_state["metrics"] = None

# 退化图像
with col2:
    st.subheader("📉 退化岩画图像")
    if st.session_state["degraded_image"] is not None:
        st.image(
            st.session_state["degraded_image"], 
            caption="模拟风化破损后的岩画", 
            use_column_width=True
        )
        degraded_buffer = io.BytesIO()
        st.session_state["degraded_image"].save(degraded_buffer, format="PNG")
        degraded_buffer.seek(0)
        st.download_button(
            label="下载退化图像",
            data=degraded_buffer,
            file_name="花山岩画_退化图像.png",
            mime="image/png"
        )
    else:
        st.info("上传原始图像后自动生成退化图像")

# 修复图像
with col3:
    st.subheader("🎨 修复结果图像")
    repair_btn = st.button(
        "开始修复", 
        type="primary", 
        disabled=st.session_state["degraded_image"] is None
    )
    
    if repair_btn:
        with st.spinner("加载修复模型..."):
            model = load_repair_model(selected_model)
        
        degraded_array, _ = preprocess_image(st.session_state["degraded_image"])
        
        with st.spinner("正在修复中...请稍候"):
            repaired_array = model.predict(degraded_array, verbose=0)[0]
            repaired_array = repaired_array * repair_strength + degraded_array[0] * (1 - repair_strength)
            repaired_array = np.clip(repaired_array, 0, 1)
            repaired_image = Image.fromarray((repaired_array * 255).astype(np.uint8))
            st.session_state["repaired_image"] = repaired_image
            
            original_array, _ = preprocess_image(st.session_state["original_image"])
            psnr = calculate_psnr(original_array, np.expand_dims(repaired_array, axis=0))
            ssim_val = calculate_ssim(original_array, np.expand_dims(repaired_array, axis=0))
            st.session_state["metrics"] = {
                "psnr": round(psnr, 2),
                "ssim": round(ssim_val, 4),
                "model": selected_model,
                "repair_strength": repair_strength,
                "detail_preserve": detail_preserve
            }
        
        st.image(
            repaired_image, 
            caption=f"{selected_model}修复结果", 
            use_column_width=True
        )
        
        repaired_buffer = io.BytesIO()
        repaired_image.save(repaired_buffer, format="PNG")
        repaired_buffer.seek(0)
        st.download_button(
            label="下载修复后的图片",
            data=repaired_buffer,
            file_name=f"花山岩画_修复结果_{selected_model}.png",
            mime="image/png"
        )
    else:
        if st.session_state["repaired_image"] is not None:
            st.image(
                st.session_state["repaired_image"], 
                caption=f"{selected_model}修复结果", 
                use_column_width=True
            )
        else:
            st.info("点击「开始修复」生成修复结果")

# 评估指标
st.subheader("📊 修复效果评估")
if st.session_state["metrics"] is not None:
    metrics = st.session_state["metrics"]
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    with col_m1:
        st.metric("选择模型", metrics["model"])
    with col_m2:
        st.metric("PSNR（峰值信噪比）", f"{metrics['psnr']} dB")
    with col_m3:
        st.metric("SSIM（结构相似性）", metrics["ssim"])
    with col_m4:
        st.metric("修复强度", metrics["repair_strength"])
    
    with st.expander("查看详细修复日志"):
        st.write(f"""
        修复完成时间：{st.session_state.get('repair_time', '2025-01-01 12:00:00')}
        - 使用模型：{metrics['model']}
        - 修复强度：{metrics['repair_strength']}
        - 细节保留度：{metrics['detail_preserve']}
        - PSNR（峰值信噪比）：{metrics['psnr']} dB（数值越高，修复效果越好）
        - SSIM（结构相似性）：{metrics['ssim']}（越接近1，结构还原越精准）
        """)
else:
    st.info("修复完成后将展示评估指标（PSNR/SSIM）")