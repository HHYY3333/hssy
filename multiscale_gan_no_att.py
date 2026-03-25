# -*- coding: utf-8 -*-
"""
Created on Thu Jan 29 05:04:34 2026

@author: 黄艳
"""

# -*- coding: utf-8 -*-
"""
多尺度GAN模型（无注意力增强）：花山岩画修复对比模型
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

# ===================== 多尺度特征融合模块（无注意力） =====================
def multiscale_fusion_block(inputs):
    """仅多尺度卷积融合，无注意力权重"""
    branch1 = layers.Conv2D(32, 3, padding='same', dilation_rate=1, activation='gelu')(inputs)
    branch2 = layers.Conv2D(32, 5, padding='same', dilation_rate=2, activation='gelu')(inputs)
    
    # 无注意力加权，直接拼接
    fused = layers.Concatenate(axis=-1)([branch1, branch2])
    fused = layers.Conv2D(64, 1, padding='same', activation='gelu')(fused)
    fused = layers.BatchNormalization()(fused)
    return fused

# ===================== 多尺度GAN生成器（无注意力增强） =====================
def build_multiscale_gan_no_att(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    inputs = layers.Input(input_shape)
    
    # 多尺度输入融合（无注意力）
    fused_inputs = multiscale_fusion_block(inputs)
    
    # 编码器（移除CBAM）
    c1 = layers.Conv2D(64, 3, padding='same')(fused_inputs)
    c1 = layers.BatchNormalization()(c1)
    c1 = layers.Activation('gelu')(c1)
    p1 = layers.MaxPooling2D()(c1)
    
    c2 = layers.Conv2D(128, 3, padding='same')(p1)
    c2 = layers.BatchNormalization()(c2)
    c2 = layers.Activation('gelu')(c2)
    p2 = layers.MaxPooling2D()(c2)
    
    c3 = layers.Conv2D(256, 3, padding='same')(p2)
    c3 = layers.BatchNormalization()(c3)
    c3 = layers.Activation('gelu')(c3)
    p3 = layers.MaxPooling2D()(c3)
    
    c4 = layers.Conv2D(512, 3, padding='same')(p3)
    c4 = layers.BatchNormalization()(c4)
    c4 = layers.Activation('gelu')(c4)
    p4 = layers.MaxPooling2D()(c4)
    
    # 瓶颈（移除CBAM）
    c5 = layers.Conv2D(1024, 3, padding='same')(p4)
    c5 = layers.BatchNormalization()(c5)
    c5 = layers.Activation('gelu')(c5)
    
    # 解码器（移除CBAM）
    u6 = layers.Conv2DTranspose(512, 2, strides=2, padding='same')(c5)
    u6 = layers.concatenate([u6, c4])
    c6 = layers.Conv2D(512, 3, padding='same')(u6)
    c6 = layers.BatchNormalization()(c6)
    c6 = layers.Activation('gelu')(c6)
    
    u7 = layers.Conv2DTranspose(256, 2, strides=2, padding='same')(c6)
    u7 = layers.concatenate([u7, c3])
    c7 = layers.Conv2D(256, 3, padding='same')(u7)
    c7 = layers.BatchNormalization()(c7)
    c7 = layers.Activation('gelu')(c7)
    
    u8 = layers.Conv2DTranspose(128, 2, strides=2, padding='same')(c7)
    u8 = layers.concatenate([u8, c2])
    c8 = layers.Conv2D(128, 3, padding='same')(u8)
    c8 = layers.BatchNormalization()(c8)
    c8 = layers.Activation('gelu')(c8)
    
    u9 = layers.Conv2DTranspose(64, 2, strides=2, padding='same')(c8)
    u9 = layers.concatenate([u9, c1])
    c9 = layers.Conv2D(64, 3, padding='same')(u9)
    c9 = layers.BatchNormalization()(c9)
    c9 = layers.Activation('gelu')(c9)
    
    # 输出层
    outputs = layers.Conv2D(3, 1, activation='sigmoid')(c9)
    return Model(inputs=inputs, outputs=outputs)

# ===================== 损失函数 =====================
def perceptual_texture_loss(y_true, y_pred):
    # 仅MSE+SSIM损失，无额外优化
    mse_loss = losses.MeanSquaredError()(y_true, y_pred)
    
    @tf.function
    def ssim_loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true * 255, tf.uint8)
        y_pred = tf.cast(y_pred * 255, tf.uint8)
        y_true_gray = tf.image.rgb_to_grayscale(y_true)
        y_pred_gray = tf.image.rgb_to_grayscale(y_pred)
        ssim_val = tf.image.ssim(y_true_gray, y_pred_gray, max_val=255)
        return 1 - tf.reduce_mean(ssim_val)
    
    ssim_loss = ssim_loss_fn(y_true, y_pred)
    return 0.3 * mse_loss + 0.7 * ssim_loss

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
def train_multiscale_gan_no_att():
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
    model = build_multiscale_gan_no_att()
    # 优化器与原注意力增强版保持一致
    LEARNING_RATE = 5e-5
    decay_steps = EPOCHS * (len(train_degraded) // BATCH_SIZE)
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=LEARNING_RATE,
            decay_steps=decay_steps,
            alpha=1e-6
        ),
        beta_1=0.5,
        beta_2=0.999
    )
    model.compile(
        optimizer=optimizer,
        loss=perceptual_texture_loss,
        metrics=['mae']
    )
    model.summary()

    # 回调函数
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            "./models/multiscale_gan_no_att_best.weights.h5",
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
    print("开始训练多尺度GAN（无注意力增强）模型...")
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
    print(f"多尺度GAN（无注意力增强）模型评估结果：")
    print(f"PSNR: {psnr:.4f} dB")
    print(f"SSIM: {ssim_val:.4f}")
    print("="*50)

    return model, history

if __name__ == "__main__":
    # 校验数据集路径
    if not os.path.exists(DATA_DIR):
        print(f"错误：数据集路径 {DATA_DIR} 不存在！")
    else:
        train_multiscale_gan_no_att()