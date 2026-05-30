"""
OCR识别模块
基于PaddleOCR实现文字识别
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from paddleocr import PaddleOCR


class OCREngine:
    """OCR识别引擎"""
    
    def __init__(self, lang: str = 'ch', use_gpu: bool = False):
        """
        初始化OCR引擎
        
        Args:
            lang: 语言代码 ('ch', 'en', 'japan', 'korean'等)
            use_gpu: 是否使用GPU
        """
        self.lang = lang
        self.use_gpu = use_gpu
        
        # 初始化PaddleOCR
        self.ocr = PaddleOCR(
            use_angle_cls=True,  # 使用方向分类器
            lang=lang,
            use_gpu=use_gpu,
            show_log=False  # 减少日志输出
        )
    
    def recognize(self, image: np.ndarray, 
                  regions: Optional[List[Tuple]] = None) -> List[Dict]:
        """
        识别图像中的文字
        
        Args:
            image: 输入图像
            regions: 指定识别区域列表 [(x1,y1,x2,y2), ...]
            
        Returns:
            识别结果列表
        """
        results = []
        
        if regions is None:
            # 全图识别
            result = self.ocr.ocr(image, cls=True)
            if result[0]:
                for line in result[0]:
                    box = line[0]  # 四边形坐标
                    text = line[1][0]  # 文字内容
                    confidence = line[1][1]  # 置信度
                    
                    results.append({
                        'text': text,
                        'confidence': confidence,
                        'box': box,
                        'bbox': self._box_to_bbox(box)
                    })
        else:
            # 按区域识别
            for region in regions:
                x1, y1, x2, y2 = region
                roi = image[y1:y2, x1:x2]
                
                if roi.size == 0:
                    continue
                
                result = self.ocr.ocr(roi, cls=True)
                
                if result[0]:
                    for line in result[0]:
                        box = line[0]
                        # 调整坐标到原图
                        adjusted_box = [[p[0] + x1, p[1] + y1] for p in box]
                        
                        results.append({
                            'text': line[1][0],
                            'confidence': line[1][1],
                            'box': adjusted_box,
                            'bbox': self._box_to_bbox(adjusted_box)
                        })
        
        return results
    
    def _box_to_bbox(self, box: List[List[float]]) -> Tuple[int, int, int, int]:
        """
        将四边形转换为矩形框 (x1, y1, x2, y2)
        """
        x_coords = [p[0] for p in box]
        y_coords = [p[1] for p in box]
        
        return (
            int(min(x_coords)),
            int(min(y_coords)),
            int(max(x_coords)),
            int(max(y_coords))
        )
    
    def filter_results(self, results: List[Dict], 
                       min_confidence: float = 0.7,
                       filter_patterns: Optional[List[str]] = None) -> List[Dict]:
        """
        过滤识别结果
        
        Args:
            results: 识别结果
            min_confidence: 最小置信度
            filter_patterns: 需要过滤的文本模式
        """
        filtered = []
        
        for item in results:
            # 过滤低置信度
            if item['confidence'] < min_confidence:
                continue
            
            # 过滤特定模式
            if filter_patterns:
                should_filter = any(pattern in item['text'] 
                                  for pattern in filter_patterns)
                if should_filter:
                    continue
            
            filtered.append(item)
        
        return filtered
    
    def visualize_results(self, image: np.ndarray, 
                         results: List[Dict]) -> np.ndarray:
        """
        可视化识别结果
        """
        vis_img = image.copy()
        
        for i, item in enumerate(results):
            box = item['box']
            text = item['text']
            conf = item['confidence']
            
            # 绘制检测框
            box_array = np.array(box, dtype=np.int32).reshape(-1, 2)
            cv2.polylines(vis_img, [box_array], True, (0, 255, 0), 2)
            
            # 显示文字和置信度
            label = f"{text[:10]}... ({conf:.2f})" if len(text) > 10 else f"{text} ({conf:.2f})"
            x, y = int(box[0][0]), int(box[0][1])
            cv2.putText(vis_img, label, (x, y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        return vis_img
