"""
扫描件翻译主程序
整合所有模块，提供完整的翻译流程
"""

import os
import cv2
import json
import argparse
from datetime import datetime
from pathlib import Path

# 导入自定义模块
from modules.image_preprocessor import ImagePreprocessor
from modules.stamp_remover import StampRemover
from modules.ocr_engine import OCREngine
from modules.translator import TranslatorFactory, TranslationManager
from modules.text_overlay import TextOverlayRenderer


class ScanTranslator:
    """扫描件翻译器"""
    
    def __init__(self, config: dict = None):
        """
        初始化翻译器
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        
        # 初始化各模块
        print("正在初始化模块...")
        
        self.preprocessor = ImagePreprocessor(
            target_dpi=self.config.get('target_dpi', 300)
        )
        
        self.stamp_remover = StampRemover()
        
        self.ocr_engine = OCREngine(
            lang=self.config.get('lang', 'ch'),
            use_gpu=self.config.get('use_gpu', False)
        )
        
        # 初始化翻译器
        translator_type = self.config.get('translator_type', 'mock')
        translator = TranslatorFactory.create_translator(
            translator_type,
            **self.config.get('translator_config', {})
        )
        self.translation_manager = TranslationManager(translator)
        
        self.text_renderer = TextOverlayRenderer()
        
        print("初始化完成！")
    
    def process(self, image_path: str, output_dir: str = 'output',
                target_lang: str = 'en', remove_stamp: bool = True,
                bilingual: bool = False) -> dict:
        """
        处理单张图像
        
        Args:
            image_path: 输入图像路径
            output_dir: 输出目录
            target_lang: 目标语言
            remove_stamp: 是否去除印章
            bilingual: 是否生成双语对照
            
        Returns:
            处理结果信息
        """
        print(f"\n{'='*60}")
        print(f"开始处理: {image_path}")
        print(f"{'='*60}")
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 生成输出文件名
        base_name = Path(image_path).stem
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        result_info = {
            'input_file': image_path,
            'timestamp': timestamp,
            'steps': []
        }
        
        # Step 1: 读取图像
        print("\n[1/7] 读取图像...")
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图像: {image_path}")
        print(f"  图像尺寸: {image.shape}")
        result_info['original_shape'] = image.shape
        
        # Step 2: 预处理
        print("\n[2/7] 图像预处理...")
        processed_img, preprocess_metrics = self.preprocessor.preprocess_pipeline(
            image, quality='auto'
        )
        print(f"  质量评估: {preprocess_metrics.get('quality_assessment', {})}")
        result_info['steps'].append({
            'name': 'preprocessing',
            'metrics': preprocess_metrics
        })
        
        # 保存预处理结果
        preprocess_path = os.path.join(output_dir, f"{base_name}_preprocessed.png")
        cv2.imwrite(preprocess_path, processed_img)
        
        # Step 3: 去除印章（可选）
        current_img = processed_img
        if remove_stamp:
            print("\n[3/7] 去除印章...")
            if len(processed_img.shape) == 2:
                # 转回彩色进行印章去除
                current_img = cv2.cvtColor(processed_img, cv2.COLOR_GRAY2BGR)
            
            stamp_removed, stamp_info = self.stamp_remover.remove_multiple_stamps(
                current_img
            )
            print(f"  检测到 {len(stamp_info)} 个印章")
            for info in stamp_info:
                print(f"    - {info['color']}印章, 面积: {info['area']}")
            
            current_img = stamp_removed
            result_info['steps'].append({
                'name': 'stamp_removal',
                'stamp_count': len(stamp_info)
            })
            
            # 保存去印章结果
            stamp_removed_path = os.path.join(output_dir, f"{base_name}_no_stamp.png")
            cv2.imwrite(stamp_removed_path, stamp_removed)
        
        # Step 4: OCR识别
        print("\n[4/7] OCR文字识别...")
        # 确保图像是3通道（PaddleOCR需要）
        if len(current_img.shape) == 2:
            ocr_input = cv2.cvtColor(current_img, cv2.COLOR_GRAY2BGR)
        else:
            ocr_input = current_img
        
        ocr_results = self.ocr_engine.recognize(ocr_input)
        print(f"  识别到 {len(ocr_results)} 个文本区域")
        
        # 过滤低置信度结果
        ocr_results = self.ocr_engine.filter_results(
            ocr_results, 
            min_confidence=self.config.get('min_confidence', 0.7)
        )
        print(f"  过滤后: {len(ocr_results)} 个文本区域")
        
        result_info['steps'].append({
            'name': 'ocr',
            'text_count': len(ocr_results)
        })
        
        # 保存OCR可视化结果
        ocr_vis = self.ocr_engine.visualize_results(ocr_input, ocr_results)
        ocr_vis_path = os.path.join(output_dir, f"{base_name}_ocr_vis.png")
        cv2.imwrite(ocr_vis_path, ocr_vis)
        
        # Step 5: 翻译
        print("\n[5/7] 翻译文字...")
        ocr_results = self.translation_manager.translate_ocr_results(
            ocr_results, target_lang
        )
        print(f"  翻译完成")
        
        # 保存翻译结果
        translations = []
        for item in ocr_results:
            translations.append({
                'original': item['text'],
                'translated': item.get('translated', ''),
                'confidence': item['confidence']
            })
        result_info['translations'] = translations
        
        # Step 6: 渲染翻译
        print("\n[6/7] 渲染翻译结果...")
        if bilingual:
            print("  生成双语对照图像...")
            translated_img = self.text_renderer.create_bilingual_overlay(
                image, ocr_results
            )
        else:
            print("  生成翻译覆盖图像...")
            translated_img = self.text_renderer.render_translations(
                image, ocr_results
            )
        
        result_info['steps'].append({
            'name': 'rendering',
            'mode': 'bilingual' if bilingual else 'overlay'
        })
        
        # Step 7: 保存结果
        print("\n[7/7] 保存结果...")
        output_path = os.path.join(output_dir, f"{base_name}_translated.png")
        cv2.imwrite(output_path, translated_img)
        print(f"  输出文件: {output_path}")
        
        # 保存结果信息
        result_info['output_file'] = output_path
        result_json = os.path.join(output_dir, f"{base_name}_result.json")
        with open(result_json, 'w', encoding='utf-8') as f:
            json.dump(result_info, f, ensure_ascii=False, indent=2)
        
        print(f"\n{'='*60}")
        print("处理完成！")
        print(f"{'='*60}")
        
        return result_info


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(description='扫描件翻译工具')
    parser.add_argument('input', help='输入图像路径')
    parser.add_argument('-o', '--output', default='output', help='输出目录')
    parser.add_argument('-l', '--lang', default='en', help='目标语言')
    parser.add_argument('--no-stamp-removal', action='store_true', 
                       help='不去除印章')
    parser.add_argument('--bilingual', action='store_true',
                       help='生成双语对照')
    parser.add_argument('--gpu', action='store_true', help='使用GPU')
    
    args = parser.parse_args()
    
    # 配置
    config = {
        'lang': 'ch',
        'use_gpu': args.gpu,
        'translator_type': 'mock',  # 默认使用模拟翻译器
        'min_confidence': 0.7
    }
    
    # 创建翻译器并处理
    translator = ScanTranslator(config)
    
    try:
        result = translator.process(
            args.input,
            output_dir=args.output,
            target_lang=args.lang,
            remove_stamp=not args.no_stamp_removal,
            bilingual=args.bilingual
        )
        
        print("\n处理摘要:")
        print(f"  输入: {result['input_file']}")
        print(f"  输出: {result['output_file']}")
        print(f"  识别文本数: {result['steps'][2]['text_count']}")
        
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
