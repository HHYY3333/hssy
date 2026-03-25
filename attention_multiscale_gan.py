# -*- coding: utf-8 -*-
"""
Created on Thu Jan 29 11:38:21 2026

@author: 黄艳
"""

# -*- coding: utf-8 -*-
"""
改进版注意力增强多尺度GAN：适配花山岩画修复
彻底修复TensorFlow Dimension类型除法错误
"""
import tensorflow as tf
from tensorflow.keras import layers, Model, losses
import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim
import os
import platform

# 导入外部数据加载模块（破损逻辑由外部实现）
from data import load_rock_art_data

# 全局配置
OS_TYPE = platform.system()
PATH_SEP = "\\" if OS_TYPE == "Windows" else "/"
IMG_SIZE = 256

# ===================== 工具函数：安全获取维度整数 =====================
def get_dimension_value(dim):
    """
    安全获取TensorFlow Dimension对象的整数值
    兼容Eager/非Eager模式
    """
    if isinstance(dim, tf.TensorShape):
        return dim.value if dim.value is not None else 0
    elif isinstance(dim, tf.compat.v1.Dimension):
        return dim.value
    elif isinstance(dim, int):
        return dim
    else:
        # 从Tensor中获取值
        try:
            return int(dim)
        except:
            return 0

# ===================== 增强型注意力模块（彻底修复版） =====================
def enhanced_cbam_block(cbam_feature, ratio=16):
    """
    完全避免Dimension类型运算错误
    """
    residual = cbam_feature
    channel_axis = -1
    
    # 安全获取通道数（核心修复）
    channel_shape = cbam_feature.shape[channel_axis]
    channel = get_dimension_value(channel_shape)
    
    # 确保通道数有效
    if channel == 0:
        # 降级处理：从输入张量动态获取
        channel = tf.shape(cbam_feature)[channel_axis]
        # 转为Python整数（在Eager模式下）
        if tf.executing_eagerly():
            channel = channel.numpy()
        else:
            channel = 64  # 默认值
    
    # 使用整数除法，且确保是Python整数
    dense_units = channel // ratio if channel >= ratio else channel // 2
    
    # 通道注意力（轻量化设计）
    shared_layer_one = layers.Dense(
        dense_units, 
        activation='gelu',
        kernel_initializer='he_normal', 
        use_bias=False
    )
    shared_layer_two = layers.Dense(
        channel, 
        kernel_initializer='he_normal', 
        use_bias=False
    )
    
    avg_pool = layers.GlobalAveragePooling2D()(cbam_feature)
    avg_pool = layers.Reshape((1, 1, channel))(avg_pool)
    avg_pool = shared_layer_one(avg_pool)
    avg_pool = shared_layer_two(avg_pool)
    
    max_pool = layers.GlobalMaxPooling2D()(cbam_feature)
    max_pool = layers.Reshape((1, 1, channel))(max_pool)
    max_pool = shared_layer_one(max_pool)
    max_pool = shared_layer_two(max_pool)
    
    channel_att = layers.Add()([avg_pool, max_pool])
    channel_att = layers.BatchNormalization()(channel_att)
    channel_att = layers.Activation('sigmoid')(channel_att)
    cbam_feature = layers.Multiply()([cbam_feature, channel_att])
    
    # 空间注意力（聚焦岩画线条）
    avg_pool = layers.Lambda(lambda x: tf.reduce_mean(x, axis=-1, keepdims=True))(cbam_feature)
    max_pool = layers.Lambda(lambda x: tf.reduce_max(x, axis=-1, keepdims=True))(cbam_feature)
    concat = layers.Concatenate(axis=-1)([avg_pool, max_pool])
    
    spatial_att = layers.Conv2D(filters=1, kernel_size=1, strides=1, padding='same', use_bias=False)(concat)
    spatial_att = layers.BatchNormalization()(spatial_att)
    spatial_att = layers.Conv2D(filters=1, kernel_size=3, strides=1, padding='same', use_bias=False)(spatial_att)
    spatial_att = layers.Activation('sigmoid')(spatial_att)
    cbam_feature = layers.Multiply()([cbam_feature, spatial_att])
    
    # 残差连接
    return layers.Add()([cbam_feature, residual])

# ===================== 多尺度特征融合模块 =====================
def multiscale_fusion_block(inputs):
    branch1 = layers.Conv2D(32, 3, padding='same', dilation_rate=1, activation='gelu')(inputs)
    branch2 = layers.Conv2D(32, 5, padding='same', dilation_rate=2, activation='gelu')(inputs)
    
    branch1_att = layers.Conv2D(1, 1, padding='same', activation='sigmoid')(branch1)
    branch2_att = layers.Conv2D(1, 1, padding='same', activation='sigmoid')(branch2)
    
    branch1_weighted = layers.Multiply()([branch1, branch1_att])
    branch2_weighted = layers.Multiply()([branch2, branch2_att])
    
    fused = layers.Add()([branch1_weighted, branch2_weighted])
    fused = layers.Conv2D(64, 1, padding='same', activation='gelu')(fused)
    fused = layers.BatchNormalization()(fused)
    return fused

# ===================== GAN生成器（修复版） =====================
def build_improved_attention_multiscale_gan(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    inputs = layers.Input(input_shape)
    
    # 多尺度输入融合
    fused_inputs = multiscale_fusion_block(inputs)
    
    # 编码器
    c1 = layers.Conv2D(64, 3, padding='same')(fused_inputs)
    c1 = layers.BatchNormalization()(c1)
    c1 = layers.Activation('gelu')(c1)
    c1 = enhanced_cbam_block(c1)
    p1 = layers.MaxPooling2D()(c1)
    
    c2 = layers.Conv2D(128, 3, padding='same')(p1)
    c2 = layers.BatchNormalization()(c2)
    c2 = layers.Activation('gelu')(c2)
    c2 = enhanced_cbam_block(c2)
    p2 = layers.MaxPooling2D()(c2)
    
    c3 = layers.Conv2D(256, 3, padding='same')(p2)
    c3 = layers.BatchNormalization()(c3)
    c3 = layers.Activation('gelu')(c3)
    c3 = enhanced_cbam_block(c3)
    p3 = layers.MaxPooling2D()(c3)
    
    c4 = layers.Conv2D(512, 3, padding='same')(p3)
    c4 = layers.BatchNormalization()(c4)
    c4 = layers.Activation('gelu')(c4)
    c4 = enhanced_cbam_block(c4)
    p4 = layers.MaxPooling2D()(c4)
    
    # 瓶颈
    c5 = layers.Conv2D(1024, 3, padding='same')(p4)
    c5 = layers.BatchNormalization()(c5)
    c5 = layers.Activation('gelu')(c5)
    c5 = enhanced_cbam_block(c5)
    
    # 解码器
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

# ===================== 改进版损失函数 =====================
def perceptual_texture_loss(y_true, y_pred):
    # MSE损失
    mse_loss = losses.MeanSquaredError()(y_true, y_pred)
    
    # SSIM损失
    @tf.function
    def ssim_loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true * 255, tf.uint8)
        y_pred = tf.cast(y_pred * 255, tf.uint8)
        y_true_gray = tf.image.rgb_to_grayscale(y_true)
        y_pred_gray = tf.image.rgb_to_grayscale(y_pred)
        ssim_val = tf.image.ssim(y_true_gray, y_pred_gray, max_val=255)
        return 1 - tf.reduce_mean(ssim_val)
    
    ssim_loss = ssim_loss_fn(y_true, y_pred)
    
    # 权重平衡
    return 0.3 * mse_loss + 0.7 * ssim_loss

# ===================== 评估函数 =====================
def calculate_psnr(original, predicted):
    original = np.clip(original * 255, 0, 255).astype(np.uint8)
    predicted = np.clip(predicted * 255, 0, 255).astype(np.uint8)
    psnr_values = []
    for o, p in zip(original, predicted):
        o_gray = cv2.cvtColor(o, cv2.COLOR_RGB2GRAY)
        p_gray = cv2.cvtColor(p, cv2.COLOR_RGB2GRAY)
        psnr = cv2.PSNR(o_gray, p_gray)
        if not np.isinf(psnr):
            psnr_values.append(psnr)
    return np.mean(psnr_values) if psnr_values else 0.0

def calculate_ssim(original, predicted):
    original = np.clip(original * 255, 0, 255).astype(np.uint8)
    predicted = np.clip(predicted * 255, 0, 255).astype(np.uint8)
    ssim_values = []
    for o, p in zip(original, predicted):
        o_gray = cv2.cvtColor(o, cv2.COLOR_RGB2GRAY)
        p_gray = cv2.cvtColor(p, cv2.COLOR_RGB2GRAY)
        s = ssim(o_gray, p_gray, data_range=255)
        ssim_values.append(s)
    return np.mean(ssim_values) if ssim_values else 0.0

# ===================== 训练函数 =====================
def train_improved_attention_gan(data_dir, epochs=50, batch_size=4):
    LEARNING_RATE = 5e-5
    
    # 创建保存目录
    os.makedirs("./models", exist_ok=True)
    model_save_path = f".{PATH_SEP}models{PATH_SEP}improved_attention_gan_best.weights.h5"
    
    # 加载数据（使用外部data.py的加载函数，破损逻辑由外部实现）
    print(f"加载数据集：{data_dir}")
    train_degraded, train_original, val_degraded, val_original = load_rock_art_data(
        data_dir=data_dir,
        img_size=IMG_SIZE,
        batch_size=batch_size,
        test_size=0.2
    )
    print(f"训练集：{len(train_degraded)}张，验证集：{len(val_degraded)}张")
    
    # 构建模型（核心：先构建再编译，避免summary错误）
    print("构建模型...")
    model = build_improved_attention_multiscale_gan()
    
    # 编译模型
    decay_steps = epochs * (len(train_degraded) // batch_size)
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
    
    # 打印模型摘要（延迟到编译后）
    print("模型结构：")
    model.summary()
    
    # 回调函数
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            model_save_path,
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.TensorBoard(log_dir='./logs', update_freq='epoch')
    ]
    
    # 训练模型
    print("\n开始训练...")
    history = model.fit(
        x=train_degraded,
        y=train_original,
        validation_data=(val_degraded, val_original),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        shuffle=True,
        verbose=1
    )
    
    # 评估模型
    print("\n评估模型...")
    val_pred = model.predict(val_degraded, batch_size=batch_size, verbose=0)
    psnr = calculate_psnr(val_original, val_pred)
    ssim_val = calculate_ssim(val_original, val_pred)
    print(f"改进版注意力增强多尺度GAN - PSNR: {psnr:.4f} dB, SSIM: {ssim_val:.4f}")
    
    # 保存最终模型
    model.save_weights(f".{PATH_SEP}models{PATH_SEP}improved_attention_gan_final.weights.h5")
    print(f"模型保存完成：{model_save_path}")
    return model, history

# ===================== 主函数 =====================
if __name__ == "__main__":
    # 配置数据集路径
    DATA_DIR = r"D:\biye\tx"
    
    # 校验路径
    if not os.path.exists(DATA_DIR):
        print(f"错误：数据集路径不存在！{DATA_DIR}")
    else:
        try:
            # 启动训练
            train_improved_attention_gan(DATA_DIR, epochs=50, batch_size=4)
        except Exception as e:
            print(f"训练过程中出错：{str(e)}")
            # 打印详细错误信息
            import traceback
            traceback.print_exc()