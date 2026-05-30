"""
印章去除模块
支持红色、蓝色印章的检测和去除
"""

import cv2
import numpy as np
from typing import Tuple, List


class StampRemover:
    """文档印章去除器"""
    
    def __init__(self):
        # HSV颜色空间中红色的范围（红色跨越0度和180度）
        self.red_ranges = [
            (np.array([0, 50, 50]), np.array([10, 255, 255])),
            (np.array([160, 50, 50]), np.array([180, 255, 255]))
        ]
        
        # 蓝色印章范围
        self.blue_range = (
            np.array([100, 50, 50]),
            np.array([130, 255, 255])
        )
        
        # 形态学操作核
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    
    def remove_stamp(self, image: np.ndarray, stamp_color: str = 'red',
                     preserve_text: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        去除印章
        
        Args:
            image: 输入图像 (BGR格式)
            stamp_color: 'red', 'blue', 'auto'
            preserve_text: 是否保留被印章覆盖的文字
            
        Returns:
            result: 去印章后的图像
            mask: 印章掩码
        """
        # 自动检测印章颜色
        if stamp_color == 'auto':
            stamp_color = self._detect_stamp_color(image)
        
        # 创建印章掩码
        if stamp_color == 'red':
            mask = self._create_red_mask(image)
        elif stamp_color == 'blue':
            mask = self._create_blue_mask(image)
        else:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
        
        # 优化掩码
        mask = self._refine_mask(mask)
        
        # 如果需要保留文字，从掩码中移除文字区域
        if preserve_text:
            mask = self._preserve_text_under_stamp(image, mask)
        
        # 图像修复
        result = self._inpaint(image, mask)
        
        return result, mask
    
    def _detect_stamp_color(self, image: np.ndarray) -> str:
        """自动检测印章颜色"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # 检测红色
        red_mask1 = cv2.inRange(hsv, self.red_ranges[0][0], self.red_ranges[0][1])
        red_mask2 = cv2.inRange(hsv, self.red_ranges[1][0], self.red_ranges[1][1])
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)
        red_area = cv2.countNonZero(red_mask)
        
        # 检测蓝色
        blue_mask = cv2.inRange(hsv, self.blue_range[0], self.blue_range[1])
        blue_area = cv2.countNonZero(blue_mask)
        
        # 返回面积更大的颜色
        if red_area > blue_area and red_area > 1000:  # 最小面积阈值
            return 'red'
        elif blue_area > 1000:
            return 'blue'
        
        return 'red'  # 默认红色
    
    def _create_red_mask(self, image: np.ndarray) -> np.ndarray:
        """创建红色印章掩码"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # 合并两个红色范围
        mask1 = cv2.inRange(hsv, self.red_ranges[0][0], self.red_ranges[0][1])
        mask2 = cv2.inRange(hsv, self.red_ranges[1][0], self.red_ranges[1][1])
        mask = cv2.bitwise_or(mask1, mask2)
        
        return mask
    
    def _create_blue_mask(self, image: np.ndarray) -> np.ndarray:
        """创建蓝色印章掩码"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.blue_range[0], self.blue_range[1])
        return mask
    
    def _refine_mask(self, mask: np.ndarray) -> np.ndarray:
        """优化印章掩码"""
        # 闭运算：填充小孔
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        
        # 开运算：去除小噪点
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        
        # 扩展边缘，确保完整覆盖印章
        mask = cv2.dilate(mask, self.kernel, iterations=1)
        
        return mask
    
    def _preserve_text_under_stamp(self, image: np.ndarray, 
                                   stamp_mask: np.ndarray) -> np.ndarray:
        """
        保留被印章覆盖的文字
        原理：印章下的文字通常是深色的，与印章颜色不同
        """
        # 转换为灰度
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # 检测文字（深色区域）
        _, text_mask = cv2.threshold(gray, 0, 255, 
                                     cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # 在印章区域内检测文字
        text_under_stamp = cv2.bitwise_and(text_mask, stamp_mask)
        
        # 从印章掩码中移除文字区域
        stamp_only = cv2.bitwise_and(stamp_mask, cv2.bitwise_not(text_under_stamp))
        
        return stamp_only
    
    def _inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        图像修复
        """
        if cv2.countNonZero(mask) == 0:
            return image.copy()
        
        # 使用Telea算法进行修复
        result = cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)
        
        return result
    
    def remove_multiple_stamps(self, image: np.ndarray) -> Tuple[np.ndarray, List[dict]]:
        """
        去除多个印章（不同颜色）
        """
        results = []
        current_image = image.copy()
        
        # 尝试去除红色印章
        red_result, red_mask = self.remove_stamp(current_image, 'red')
        red_area = cv2.countNonZero(red_mask)
        
        if red_area > 1000:
            results.append({
                'color': 'red',
                'area': red_area,
                'mask': red_mask
            })
            current_image = red_result
        
        # 尝试去除蓝色印章
        blue_result, blue_mask = self.remove_stamp(current_image, 'blue')
        blue_area = cv2.countNonZero(blue_mask)
        
        if blue_area > 1000:
            results.append({
                'color': 'blue',
                'area': blue_area,
                'mask': blue_mask
            })
            current_image = blue_result
        
        return current_image, results
    
    def get_stamp_regions(self, image: np.ndarray, 
                          stamp_color: str = 'red') -> List[Tuple[int, int, int, int]]:
        """
        获取印章区域坐标
        
        Returns:
            List of (x, y, w, h) rectangles
        """
        # 创建掩码
        if stamp_color == 'red':
            mask = self._create_red_mask(image)
        else:
            mask = self._create_blue_mask(image)
        
        # 优化掩码
        mask = self._refine_mask(mask)
        
        # 查找轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, 
                                       cv2.CHAIN_APPROX_SIMPLE)
        
        regions = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 500:  # 过滤小噪点
                x, y, w, h = cv2.boundingRect(contour)
                regions.append((x, y, w, h))
        
        return regions
    
    def visualize_stamps(self, image: np.ndarray, 
                         stamp_color: str = 'red') -> np.ndarray:
        """
        可视化印章检测结果
        """
        result = image.copy()
        regions = self.get_stamp_regions(image, stamp_color)
        
        # 绘制检测框
        color = (0, 0, 255) if stamp_color == 'red' else (255, 0, 0)
        for i, (x, y, w, h) in enumerate(regions):
            cv2.rectangle(result, (x, y), (x+w, y+h), color, 2)
            cv2.putText(result, f'{stamp_color}_stamp_{i}', (x, y-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return result
