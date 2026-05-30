"""
文字覆盖渲染模块
在原图上覆盖翻译后的文字，保持排版
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import List, Dict, Tuple


class TextOverlayRenderer:
    """文字覆盖渲染器"""
    
    def __init__(self):
        # 默认字体（需要确保系统中有这些字体）
        self.font_paths = {
            'ch': [
                'C:/Windows/Fonts/simhei.ttf',  # 黑体
                'C:/Windows/Fonts/simsun.ttc',  # 宋体
                'C:/Windows/Fonts/msyh.ttc',    # 微软雅黑
            ],
            'en': [
                'C:/Windows/Fonts/arial.ttf',
                'C:/Windows/Fonts/times.ttf',
            ]
        }
    
    def render_translations(self, image: np.ndarray, 
                           ocr_results: List[Dict]) -> np.ndarray:
        """
        在原图上渲染翻译后的文字
        
        Args:
            image: 原始图像
            ocr_results: 包含翻译的OCR结果
            
        Returns:
            渲染后的图像
        """
        # 转换为PIL图像以便绘制文字
        if len(image.shape) == 3:
            pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            pil_img = Image.fromarray(image)
        
        draw = ImageDraw.Draw(pil_img)
        
        for item in ocr_results:
            if 'translated' not in item:
                continue
            
            box = item['box']
            original_text = item['text']
            translated_text = item['translated']
            
            # 计算文本框区域
            x_coords = [p[0] for p in box]
            y_coords = [p[1] for p in box]
            x1, y1 = min(x_coords), min(y_coords)
            x2, y2 = max(x_coords), max(y_coords)
            
            # 1. 修复原文字区域
            pil_img = self._inpaint_region(pil_img, box)
            
            # 2. 计算字体大小
            font_size = self._calculate_font_size(
                original_text, translated_text, 
                x2 - x1, y2 - y1
            )
            
            # 3. 加载字体
            font = self._load_font(font_size)
            
            # 4. 渲染翻译文本
            text_color = self._estimate_text_color(image, box)
            
            # 计算文本位置（居中）
            bbox = draw.textbbox((0, 0), translated_text, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            
            text_x = center_x - text_width / 2
            text_y = center_y - text_height / 2
            
            # 绘制文本
            draw.text((text_x, text_y), translated_text, 
                     font=font, fill=text_color)
        
        # 转换回OpenCV格式
        result = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return result
    
    def _inpaint_region(self, pil_img: Image.Image, 
                       box: List[List[float]]) -> Image.Image:
        """
        使用Inpainting修复文本区域
        """
        # 转换为OpenCV格式处理
        cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        
        # 创建掩码
        mask = np.zeros(cv_img.shape[:2], dtype=np.uint8)
        pts = np.array(box, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
        
        # 扩展掩码边缘
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)
        
        # Inpainting修复
        repaired = cv2.inpaint(cv_img, mask, 3, cv2.INPAINT_TELEA)
        
        # 转换回PIL
        return Image.fromarray(cv2.cvtColor(repaired, cv2.COLOR_BGR2RGB))
    
    def _calculate_font_size(self, original_text: str, translated_text: str,
                            box_width: float, box_height: float) -> int:
        """
        根据文本长度和框大小计算合适的字体大小
        """
        # 基础字体大小
        base_size = int(box_height * 0.7)
        
        # 根据文本长度调整
        length_ratio = len(translated_text) / max(len(original_text), 1)
        
        if length_ratio > 1.5:
            # 译文长很多，减小字体
            font_size = int(base_size / (length_ratio ** 0.5))
        elif length_ratio < 0.7:
            # 译文短很多，可以增大字体（但不超过框高）
            font_size = min(int(base_size * 1.1), int(box_height * 0.9))
        else:
            font_size = base_size
        
        # 确保最小可读大小
        return max(font_size, 8)
    
    def _load_font(self, size: int) -> ImageFont.FreeTypeFont:
        """
        加载字体
        """
        # 尝试加载中文字体
        for font_path in self.font_paths['ch']:
            try:
                return ImageFont.truetype(font_path, size)
            except:
                continue
        
        # 回退到默认字体
        return ImageFont.load_default()
    
    def _estimate_text_color(self, image: np.ndarray, 
                            box: List[List[float]]) -> Tuple[int, int, int]:
        """
        估算文字颜色
        """
        # 提取文本框区域
        x_coords = [int(p[0]) for p in box]
        y_coords = [int(p[1]) for p in box]
        x1, x2 = max(0, min(x_coords)), min(image.shape[1], max(x_coords))
        y1, y2 = max(0, min(y_coords)), min(image.shape[0], max(y_coords))
        
        if x2 <= x1 or y2 <= y1:
            return (0, 0, 0)  # 默认黑色
        
        region = image[y1:y2, x1:x2]
        
        if len(region.shape) == 3:
            # 彩色图像，计算平均颜色
            mean_color = np.mean(region, axis=(0, 1))
            # 文字通常是深色，取反色或保持深色
            if np.mean(mean_color) > 128:
                return (0, 0, 0)  # 背景亮，文字用黑色
            else:
                return (50, 50, 50)  # 背景暗，文字用深灰
        else:
            # 灰度图像
            mean_val = np.mean(region)
            if mean_val > 128:
                return (0, 0, 0)
            else:
                return (50, 50, 50)
    
    def create_bilingual_overlay(self, image: np.ndarray,
                                 ocr_results: List[Dict]) -> np.ndarray:
        """
        创建双语对照图像（原文在上，译文在下）
        """
        if len(image.shape) == 3:
            pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            pil_img = Image.fromarray(image)
        
        draw = ImageDraw.Draw(pil_img)
        
        for item in ocr_results:
            if 'translated' not in item:
                continue
            
            box = item['box']
            original_text = item['text']
            translated_text = item['translated']
            
            # 计算区域
            x_coords = [p[0] for p in box]
            y_coords = [p[1] for p in box]
            x1, y1 = min(x_coords), min(y_coords)
            x2, y2 = max(x_coords), max(y_coords)
            
            # 修复区域
            pil_img = self._inpaint_region(pil_img, box)
            
            # 字体大小
            font_size = int((y2 - y1) * 0.35)  # 更小以容纳两行
            font = self._load_font(font_size)
            
            text_color = self._estimate_text_color(image, box)
            
            # 绘制原文（上半部分）
            bbox = draw.textbbox((0, 0), original_text, font=font)
            text_width = bbox[2] - bbox[0]
            text_x = (x1 + x2) / 2 - text_width / 2
            text_y = y1 + (y2 - y1) * 0.05
            
            draw.text((text_x, text_y), original_text, 
                     font=font, fill=text_color)
            
            # 绘制译文（下半部分）
            bbox = draw.textbbox((0, 0), translated_text, font=font)
            text_width = bbox[2] - bbox[0]
            text_x = (x1 + x2) / 2 - text_width / 2
            text_y = y1 + (y2 - y1) * 0.55
            
            draw.text((text_x, text_y), translated_text, 
                     font=font, fill=(0, 100, 200))  # 译文用蓝色
        
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
