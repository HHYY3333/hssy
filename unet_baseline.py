# -*- coding: utf-8 -*-
"""
Created on Thu Jan 29 05:03:08 2026

@author: 黄艳
"""

# -*- coding: utf-8 -*-
"""
传统U-Net模型：花山岩画修复基准模型
"""
import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import layers, Model, losses
from skimage.metrics import structural_similarity as ssim
# 导入自定义数据加载模块
from data import load_rock_art_data

# 全局配置
IMG_SIZE = 256
BATCH_SIZE = 4
EPOCHS = 50
DATA_DIR = r"D:\biye\tx"  # 替换为你的数据集路径

# ===================== 传统U-Net模型构建 =====================
def build_basic_unet(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    inputs = layers.Input(input_shape)
    
    # 编码器
    c1 = layers.Conv2D(64, 3, padding='same', activation='relu')(inputs)
    c1 = layers.BatchNormalization()(c1)
    c1 = layers.Conv2D(64, 3, padding='same', activation='relu')(c1)
    c1 = layers.BatchNormalization()(c1)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = layers.Conv2D(128, 3, padding='same', activation='relu')(p1)
    c2 = layers.BatchNormalization()(c2)
    c2 = layers.Conv2D(128, 3, padding='same', activation='relu')(c2)
    c2 = layers.BatchNormalization()(c2)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = layers.Conv2D(256, 3, padding='same', activation='relu')(p2)
    c3 = layers.BatchNormalization()(c3)
    c3 = layers.Conv2D(256, 3, padding='same', activation='relu')(c3)
    c3 = layers.BatchNormalization()(c3)
    p3 = layers.MaxPooling2D((2, 2))(c3)

    c4 = layers.Conv2D(512, 3, padding='same', activation='relu')(p3)
    c4 = layers.BatchNormalization()(c4)
    c4 = layers.Conv2D(512, 3, padding='same', activation='relu')(c4)
    c4 = layers.BatchNormalization()(c4)
    p4 = layers.MaxPooling2D((2, 2))(c4)

    # 瓶颈层
    c5 = layers.Conv2D(1024, 3, padding='same', activation='relu')(p4)
    c5 = layers.BatchNormalization()(c5)
    c5 = layers.Conv2D(1024, 3, padding='same', activation='relu')(c5)
    c5 = layers.BatchNormalization()(c5)

    # 解码器
    u6 = layers.Conv2DTranspose(512, (2, 2), strides=(2, 2), padding='same')(c5)
    u6 = layers.concatenate([u6, c4])
    c6 = layers.Conv2D(512, 3, padding='same', activation='relu')(u6)
    c6 = layers.BatchNormalization()(c6)
    c6 = layers.Conv2D(512, 3, padding='same', activation='relu')(c6)
    c6 = layers.BatchNormalization()(c6)

    u7 = layers.Conv2DTranspose(256, (2, 2), strides=(2, 2), padding='same')(c6)
    u7 = layers.concatenate([u7, c3])
    c7 = layers.Conv2D(256, 3, padding='same', activation='relu')(u7)
    c7 = layers.BatchNormalization()(c7)
    c7 = layers.Conv2D(256, 3, padding='same', activation='relu')(c7)
    c7 = layers.BatchNormalization()(c7)

    u8 = layers.Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(c7)
    u8 = layers.concatenate([u8, c2])
    c8 = layers.Conv2D(128, 3, padding='same', activation='relu')(u8)
    c8 = layers.BatchNormalization()(c8)
    c8 = layers.Conv2D(128, 3, padding='same', activation='relu')(c8)
    c8 = layers.BatchNormalization()(c8)

    u9 = layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(c8)
    u9 = layers.concatenate([u9, c1])
    c9 = layers.Conv2D(64, 3, padding='same', activation='relu')(u9)
    c9 = layers.BatchNormalization()(c9)
    c9 = layers.Conv2D(64, 3, padding='same', activation='relu')(c9)
    c9 = layers.BatchNormalization()(c9)

    # 输出层
    outputs = layers.Conv2D(3, 1, activation='sigmoid')(c9)

    model = Model(inputs=[inputs], outputs=[outputs])
    return model

# ===================== 评估指标计算 =====================
def calculate_psnr(original, predicted):
    """计算PSNR（峰值信噪比）"""
    original = np.clip(original * 255.0, 0, 255).astype(np.uint8)
    predicted = np.clip(predicted * 255.0, 0, 255).astype(np.uint8)
    
    psnr_values = []
    for o, p in zip(original, predicted):
        o_gray = cv2.cvtColor(o, cv2.COLOR_RGB2GRAY)
        p_gray = cv2.cvtColor(p, cv2.COLOR_RGB2GRAY)
        psnr = cv2.PSNR(o_gray, p_gray)
        if not np.isinf(psnr):
            psnr_values.append(psnr)
    return np.mean(psnr_values) if psnr_values else 0.0

def calculate_ssim(original, predicted):
    """计算SSIM（结构相似性）"""
    original = np.clip(original * 255.0, 0, 255).astype(np.uint8)
    predicted = np.clip(predicted * 255.0, 0, 255).astype(np.uint8)
    
    ssim_values = []
    for o, p in zip(original, predicted):
        o_gray = cv2.cvtColor(o, cv2.COLOR_RGB2GRAY)
        p_gray = cv2.cvtColor(p, cv2.COLOR_RGB2GRAY)
        s = ssim(o_gray, p_gray, data_range=255)
        ssim_values.append(s)
    return np.mean(ssim_values) if ssim_values else 0.0

# ===================== 训练与评估 =====================
def train_unet():
    # 加载数据
    print("加载花山岩画数据集...")
    train_degraded, train_original, val_degraded, val_original = load_rock_art_data(
        data_dir=DATA_DIR,
        img_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        test_size=0.2
    )
    print(f"训练集数量：{len(train_degraded)}, 验证集数量：{len(val_degraded)}")

    # 构建模型
    model = build_basic_unet()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),
        loss=losses.MeanSquaredError(),
        metrics=['mae']
    )
    model.summary()

    # 回调函数
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            "./models/unet_best.weights.h5",
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True
        )
    ]

    # 训练模型
    print("开始训练传统U-Net模型...")
    history = model.fit(
        train_degraded, train_original,
        validation_data=(val_degraded, val_original),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        shuffle=True
    )

    # 评估模型
    print("开始评估模型...")
    val_pred = model.predict(val_degraded, batch_size=BATCH_SIZE, verbose=0)
    psnr = calculate_psnr(val_original, val_pred)
    ssim_val = calculate_ssim(val_original, val_pred)
    
    print("="*50)
    print(f"传统U-Net模型评估结果：")
    print(f"PSNR: {psnr:.4f} dB")
    print(f"SSIM: {ssim_val:.4f}")
    print("="*50)

    return model, history

if __name__ == "__main__":
    # 校验数据集路径
    if not os.path.exists(DATA_DIR):
        print(f"错误：数据集路径 {DATA_DIR} 不存在！")
    else:
        train_unet()