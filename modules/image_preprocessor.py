"""
图像预处理模块
处理低质量扫描件：去噪、增强、二值化、几何校正
"""

import cv2
import numpy as np
from typing import Tuple, Dict, Optional


class ImagePreprocessor:
    """文档图像预处理器"""
    
    def __init__(self, target_dpi: int = 300):
        self.target_dpi = target_dpi
        
    def preprocess_pipeline(self, image: np.ndarray, quality: str = 'auto') -> Tuple[np.ndarray, Dict]:
        """
        完整的预处理流程
        
        Args:
            image: 输入图像 (BGR格式)
            quality: 'low', 'medium', 'high', 'auto'
            
        Returns:
            processed_image: 处理后的图像
            metrics: 处理指标
        """
        metrics = {}
        
        # 1. 基础预处理
        img = self._basic_preprocess(image)
        metrics['original_shape'] = image.shape
        metrics['grayscale_shape'] = img.shape
        
        # 2. 自动评估质量
        if quality == 'auto':
            quality_metrics = self.assess_quality(img)
            quality = quality_metrics['assessed_quality']
            metrics['quality_assessment'] = quality_metrics
        
        metrics['processing_quality'] = quality
        
        # 3. 几何校正
        img, angle = self.deskew(img)
        if angle != 0:
            metrics['deskew_angle'] = angle
        
        # 4. 根据质量等级处理
        if quality == 'low':
            img = self._process_low_quality(img)
        elif quality == 'medium':
            img = self._process_medium_quality(img)
        else:
            img = self._process_high_quality(img)
        
        metrics['final_shape'] = img.shape
        return img, metrics
    
    def _basic_preprocess(self, image: np.ndarray) -> np.ndarray:
        """基础预处理：灰度化"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        return gray
    
    def assess_quality(self, image: np.ndarray) -> Dict:
        """
        评估图像质量
        """
        metrics = {}
        
        # 1. 清晰度评估（拉普拉斯方差）
        laplacian_var = cv2.Laplacian(image, cv2.CV_64F).var()
        metrics['sharpness'] = float(laplacian_var)
        
        # 2. 对比度评估
        contrast = float(image.std())
        metrics['contrast'] = contrast
        
        # 3. 噪声评估
        blur = cv2.GaussianBlur(image, (5, 5), 0)
        noise = float(cv2.absdiff(image, blur).mean())
        metrics['noise'] = noise
        
        # 4. 确定质量等级
        if laplacian_var < 100 or contrast < 30 or noise > 10:
            quality = 'low'
        elif laplacian_var < 300 or contrast < 50:
            quality = 'medium'
        else:
            quality = 'high'
        
        metrics['assessed_quality'] = quality
        return metrics
    
    def deskew(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        倾斜校正
        """
        # 二值化用于检测
        _, binary = cv2.threshold(image, 0, 255, 
                                  cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # 检测直线
        lines = cv2.HoughLinesP(binary, 1, np.pi/180, 100, 
                                minLineLength=image.shape[1]//3, 
                                maxLineGap=20)
        
        if lines is None or len(lines) == 0:
            return image, 0
        
        # 计算角度
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if abs(angle) < 15:
                angles.append(angle)
        
        if not angles:
            return image, 0
        
        median_angle = np.median(angles)
        
        # 旋转校正
        if abs(median_angle) > 0.5:
            center = (image.shape[1] // 2, image.shape[0] // 2)
            rotation_matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
            rotated = cv2.warpAffine(image, rotation_matrix, 
                                    (image.shape[1], image.shape[0]),
                                    flags=cv2.INTER_CUBIC,
                                    borderMode=cv2.BORDER_CONSTANT,
                                    borderValue=255)
            return rotated, float(median_angle)
        
        return image, 0.0
    
    def _process_low_quality(self, image: np.ndarray) -> np.ndarray:
        """低质量图像处理：强力增强"""
        # 1. 非局部均值去噪
        img = cv2.fastNlMeansDenoising(image, None, 10, 7, 21)
        
        # 2. CLAHE对比度增强
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(img)
        
        # 3. USM锐化
        gaussian = cv2.GaussianBlur(img, (0, 0), 3)
        img = cv2.addWeighted(img, 1.5, gaussian, -0.5, 0)
        
        return img
    
    def _process_medium_quality(self, image: np.ndarray) -> np.ndarray:
        """中等质量图像处理：标准处理"""
        # 双边滤波去噪
        img = cv2.bilateralFilter(image, 9, 75, 75)
        
        # CLAHE对比度增强
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(img)
        
        # 轻度锐化
        gaussian = cv2.GaussianBlur(img, (0, 0), 3)
        img = cv2.addWeighted(img, 1.3, gaussian, -0.3, 0)
        
        return img
    
    def _process_high_quality(self, image: np.ndarray) -> np.ndarray:
        """高质量图像处理：轻度处理"""
        # 轻度双边滤波
        img = cv2.bilateralFilter(image, 9, 75, 75)
        return img
    
    def binarize(self, image: np.ndarray, method: str = 'adaptive') -> np.ndarray:
        """
        二值化处理
        """
        if method == 'otsu':
            _, binary = cv2.threshold(image, 0, 255, 
                                      cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return binary
        
        elif method == 'adaptive':
            return cv2.adaptiveThreshold(image, 255, 
                                        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                        cv2.THRESH_BINARY, 11, 2)
        
        elif method == 'sauvola':
            return self._sauvola_binarize(image)
        
        return image
    
    def _sauvola_binarize(self, image: np.ndarray, window_size: int = 15, 
                          k: float = 0.2, R: float = 128) -> np.ndarray:
        """
        Sauvola局部二值化算法
        """
        # 计算局部均值和标准差
        mean = cv2.boxFilter(image.astype(np.float32), -1, 
                            (window_size, window_size))
        mean_sq = cv2.boxFilter(image.astype(np.float32) ** 2, -1, 
                               (window_size, window_size))
        std = np.sqrt(mean_sq - mean ** 2)
        
        # Sauvola阈值
        threshold = mean * (1 + k * (std / R - 1))
        
        # 二值化
        binary = np.zeros_like(image)
        binary[image > threshold] = 255
        
        return binary.astype(np.uint8)
    
    def resize_for_ocr(self, image: np.ndarray, min_height: int = 32, 
                       max_height: int = 1024) -> np.ndarray:
        """
        调整图像大小以适应OCR
        """
        height, width = image.shape[:2]
        
        # 如果图像太小，放大
        if height < min_height:
            scale = min_height / height
            new_width = int(width * scale)
            image = cv2.resize(image, (new_width, min_height), 
                             interpolation=cv2.INTER_CUBIC)
        
        # 如果图像太大，缩小
        if height > max_height:
            scale = max_height / height
            new_width = int(width * scale)
            image = cv2.resize(image, (new_width, max_height), 
                             interpolation=cv2.INTER_AREA)
        
        return image
