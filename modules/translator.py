"""
翻译模块
支持多种翻译服务
"""

import requests
import json
import time
from typing import List, Dict, Optional
from abc import ABC, abstractmethod


class BaseTranslator(ABC):
    """翻译器基类"""
    
    @abstractmethod
    def translate(self, text: str, target_lang: str = 'en') -> str:
        """翻译文本"""
        pass
    
    def translate_batch(self, texts: List[str], target_lang: str = 'en',
                       delay: float = 0.1) -> List[str]:
        """
        批量翻译
        """
        results = []
        for text in texts:
            if text.strip():
                try:
                    translated = self.translate(text, target_lang)
                    results.append(translated)
                except Exception as e:
                    print(f"翻译失败: {text}, 错误: {e}")
                    results.append(text)  # 失败时返回原文
            else:
                results.append(text)
            time.sleep(delay)  # 避免请求过快
        return results


class BaiduTranslator(BaseTranslator):
    """百度翻译API"""
    
    def __init__(self, app_id: str, app_key: str):
        self.app_id = app_id
        self.app_key = app_key
        self.api_url = 'https://fanyi-api.baidu.com/api/trans/vip/translate'
    
    def translate(self, text: str, target_lang: str = 'en') -> str:
        import hashlib
        import random
        
        salt = random.randint(32768, 65536)
        sign_str = self.app_id + text + str(salt) + self.app_key
        sign = hashlib.md5(sign_str.encode()).hexdigest()
        
        params = {
            'q': text,
            'from': 'auto',
            'to': target_lang,
            'appid': self.app_id,
            'salt': salt,
            'sign': sign
        }
        
        response = requests.get(self.api_url, params=params)
        result = response.json()
        
        if 'trans_result' in result:
            return result['trans_result'][0]['dst']
        else:
            raise Exception(f"翻译失败: {result}")


class MockTranslator(BaseTranslator):
    """
    模拟翻译器（用于测试，不调用真实API）
    实际使用时替换为真实的翻译服务
    """
    
    def __init__(self):
        self.translations = {
            'ch': {
                'en': {
                    '合同': 'Contract',
                    '甲方': 'Party A',
                    '乙方': 'Party B',
                    '日期': 'Date',
                    '签字': 'Signature',
                    '盖章': 'Seal',
                    '生效': 'Effective',
                    '条款': 'Clause',
                }
            }
        }
    
    def translate(self, text: str, target_lang: str = 'en') -> str:
        """
        模拟翻译：在实际使用时替换为真实API调用
        """
        # 这里只是一个示例，实际应该调用翻译API
        # 比如百度翻译、DeepL、Google Translate等
        
        # 简单的词替换（仅用于演示）
        translated = text
        dictionary = self.translations.get('ch', {}).get(target_lang, {})
        
        for cn, en in dictionary.items():
            translated = translated.replace(cn, en)
        
        # 如果没有匹配，添加[译]标记表示这是翻译后的文本
        if translated == text:
            translated = f"[Translated] {text}"
        
        return translated


class TranslatorFactory:
    """翻译器工厂"""
    
    @staticmethod
    def create_translator(translator_type: str = 'mock', **kwargs) -> BaseTranslator:
        """
        创建翻译器
        
        Args:
            translator_type: 'mock', 'baidu'
            **kwargs: 翻译器特定参数
        """
        if translator_type == 'mock':
            return MockTranslator()
        elif translator_type == 'baidu':
            return BaiduTranslator(
                app_id=kwargs.get('app_id'),
                app_key=kwargs.get('app_key')
            )
        else:
            raise ValueError(f"不支持的翻译器类型: {translator_type}")


class TranslationManager:
    """翻译管理器"""
    
    def __init__(self, translator: BaseTranslator):
        self.translator = translator
    
    def translate_ocr_results(self, ocr_results: List[Dict], 
                             target_lang: str = 'en') -> List[Dict]:
        """
        翻译OCR识别结果
        
        Args:
            ocr_results: OCR识别结果列表
            target_lang: 目标语言
            
        Returns:
            添加翻译后的结果列表
        """
        # 提取需要翻译的文本
        texts = [item['text'] for item in ocr_results]
        
        # 批量翻译
        translations = self.translator.translate_batch(texts, target_lang)
        
        # 合并结果
        for i, item in enumerate(ocr_results):
            item['translated'] = translations[i]
        
        return ocr_results
    
    def estimate_text_length_change(self, text: str, translated: str) -> float:
        """
        估算翻译后文本长度变化比例
        用于调整字体大小
        """
        if len(text) == 0:
            return 1.0
        return len(translated) / len(text)
