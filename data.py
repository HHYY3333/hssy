# -*- coding: utf-8 -*-
"""
Created on Sat Jun 28 22:08:00 2025

@author: 黄艳
"""

# -*- coding: utf-8 -*-
"""
数据加载：适配花山岩画，模拟真实破损，提升模型泛化能力
"""
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import load_img, img_to_array

def load_rock_art_data(data_dir, img_size=256, batch_size=8, test_size=0.2):
    """
    加载岩画数据集，生成破损/原始图像对
    :param data_dir: 数据集目录（存放原始岩画图像）
    :param img_size: 图像尺寸
    :param batch_size: 批次大小
    :param test_size: 验证集比例
    :return: train_degraded, train_original, val_degraded, val_original
    """
    img_paths = [os.path.join(data_dir, f) for f in os.listdir(data_dir) 
                 if f.endswith(('.jpg', '.png', '.jpeg'))]
    
    original_imgs = []
    degraded_imgs = []
    
    for img_path in img_paths:
        # 加载原始图像
        img = load_img(img_path, target_size=(img_size, img_size))
        img = img_to_array(img) / 255.0  # 归一化到0-1
        original_imgs.append(img)
        
        # 模拟岩画破损（线条擦除+噪点+模糊）
        degraded_img = simulate_rock_art_damage(img, img_size)
        degraded_imgs.append(degraded_img)
    
    # 转换为数组
    original_imgs = np.array(original_imgs)
    degraded_imgs = np.array(degraded_imgs)
    
    # 划分训练/验证集
    train_degraded, val_degraded, train_original, val_original = train_test_split(
        degraded_imgs, original_imgs, test_size=test_size, random_state=42
    )
    
    return train_degraded, train_original, val_degraded, val_original

def simulate_rock_art_damage(img, img_size=256):
    """
    模拟花山岩画真实破损：
    1. 随机线条擦除（模拟风化破损）
    2. 岩石背景噪点
    3. 局部模糊（模拟年代久远的模糊）
    """
    # 转换为cv2格式（0-255）
    img_cv2 = (img * 255).astype(np.uint8)
    img_cv2 = cv2.cvtColor(img_cv2, cv2.COLOR_RGB2BGR)
    
    # 1. 随机擦除岩画线条（模拟破损）
    erase_num = np.random.randint(3, 8)
    for _ in range(erase_num):
        x1 = np.random.randint(0, img_size - 10)
        y1 = np.random.randint(0, img_size - 10)
        x2 = x1 + np.random.randint(5, 20)
        y2 = y1 + np.random.randint(5, 20)
        # 填充为岩石底色（暗褐色）
        img_cv2[y1:y2, x1:x2, :] = [30, 40, 50]
    
    # 2. 添加岩石纹理噪点
    noise = np.random.normal(0, 8, img_cv2.shape).astype(np.uint8)
    img_cv2 = cv2.add(img_cv2, noise)
    
    # 3. 局部模糊（模拟风化模糊）
    blur_x = np.random.randint(0, img_size // 2)
    blur_y = np.random.randint(0, img_size // 2)
    blur_w = np.random.randint(img_size // 4, img_size // 2)
    blur_h = np.random.randint(img_size // 4, img_size // 2)
    img_cv2[blur_y:blur_y+blur_h, blur_x:blur_x+blur_w, :] = cv2.GaussianBlur(
        img_cv2[blur_y:blur_y+blur_h, blur_x:blur_x+blur_w, :], (3,3), 0
    )
    
    # 转换回RGB+归一化
    img_cv2 = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
    degraded_img = img_cv2 / 255.0
    return degraded_img