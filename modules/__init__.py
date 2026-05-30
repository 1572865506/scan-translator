"""
扫描件翻译模块包
"""

from .image_preprocessor import ImagePreprocessor
from .stamp_remover import StampRemover
from .ocr_engine import OCREngine
from .translator import TranslatorFactory, TranslationManager, MockTranslator, BaiduTranslator
from .text_overlay import TextOverlayRenderer

__all__ = [
    'ImagePreprocessor',
    'StampRemover',
    'OCREngine',
    'TranslatorFactory',
    'TranslationManager',
    'MockTranslator',
    'BaiduTranslator',
    'TextOverlayRenderer',
]
