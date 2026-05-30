# 扫描件翻译工具 (Scan Translator)

一个基于深度学习的扫描件（PDF/图片）翻译工具，支持OCR识别、印章去除、自动翻译和排版还原。

## 功能特性

- **图像预处理**：自动去噪、增强、倾斜校正
- **印章去除**：支持红色、蓝色印章的自动检测和去除
- **OCR识别**：基于PaddleOCR，支持中英文等多语言
- **自动翻译**：支持百度翻译API（也可接入其他翻译服务）
- **排版还原**：翻译后覆盖原文，保持原有排版
- **双语对照**：可选生成双语对照图像
- **Web界面**：提供友好的可视化操作界面

## 项目结构

```
scan-translator-demo/
├── app.py                      # 命令行主程序
├── web_app.py                  # Web应用入口
├── requirements.txt            # 依赖包
├── README.md                   # 使用说明
├── modules/                    # 核心模块
│   ├── __init__.py
│   ├── image_preprocessor.py   # 图像预处理
│   ├── stamp_remover.py        # 印章去除
│   ├── ocr_engine.py           # OCR引擎
│   ├── translator.py           # 翻译模块
│   └── text_overlay.py         # 文字覆盖渲染
├── templates/                  # Web模板
│   └── index.html              # 主页面
├── uploads/                    # 上传文件目录
└── output/                     # 输出结果目录
```

## 安装依赖

```bash
# 创建虚拟环境（推荐）
python -m venv venv

# 激活虚拟环境
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

## 使用方法

### 方式一：Web界面（推荐）

```bash
# 启动Web应用
python web_app.py

# 然后在浏览器中访问
# http://localhost:5000
```

**Web界面功能：**
- 📤 拖拽上传图片
- ⚙️ 可视化配置选项（目标语言、去除印章、双语对照）
- 📊 实时进度显示
- 🖼️ 处理结果预览
- 📥 一键下载所有结果
- 📝 翻译详情列表

### 方式二：命令行使用

```bash
# 基本使用
python app.py input.png

# 指定输出目录
python app.py input.png -o ./my_output

# 指定目标语言
python app.py input.png -l en

# 生成双语对照
python app.py input.png --bilingual

# 不去除印章
python app.py input.png --no-stamp-removal

# 使用GPU加速
python app.py input.png --gpu
```

### 方式三：Python API使用

```python
from app import ScanTranslator

# 创建翻译器
config = {
    'lang': 'ch',
    'use_gpu': False,
    'translator_type': 'mock',  # 或 'baidu'
    'min_confidence': 0.7
}

translator = ScanTranslator(config)

# 处理图像
result = translator.process(
    image_path='input.png',
    output_dir='output',
    target_lang='en',
    remove_stamp=True,
    bilingual=False
)

print(f"输出文件: {result['output_file']}")
print(f"识别文本数: {result['steps'][2]['text_count']}")
```

### 单独使用模块

```python
from modules import ImagePreprocessor, StampRemover, OCREngine

# 图像预处理
preprocessor = ImagePreprocessor()
processed_img, metrics = preprocessor.preprocess_pipeline(image, quality='auto')

# 印章去除
stamp_remover = StampRemover()
no_stamp_img, stamp_info = stamp_remover.remove_multiple_stamps(image)

# OCR识别
ocr = OCREngine(lang='ch')
results = ocr.recognize(image)
```

## 处理流程

1. **图像预处理**：灰度化、去噪、对比度增强、倾斜校正
2. **印章去除**（可选）：检测并去除红色/蓝色印章
3. **OCR识别**：识别图像中的文字和位置
4. **文字翻译**：调用翻译API翻译识别结果
5. **排版还原**：在原位置覆盖翻译后的文字
6. **结果输出**：保存翻译后的图像和JSON结果

## 输出文件说明

处理完成后，输出目录会生成以下文件：

- `{name}_preprocessed.png` - 预处理后的图像
- `{name}_no_stamp.png` - 去印章后的图像（如果启用了印章去除）
- `{name}_ocr_vis.png` - OCR识别可视化结果
- `{name}_translated.png` - 最终翻译结果
- `{name}_result.json` - 详细的识别和翻译结果

## 配置真实翻译API

默认使用模拟翻译器，如需使用真实翻译服务：

### 百度翻译API

1. 注册百度翻译开放平台账号
2. 创建应用获取APP ID和密钥
3. 修改配置：

```python
config = {
    'translator_type': 'baidu',
    'translator_config': {
        'app_id': 'your_app_id',
        'app_key': 'your_app_key'
    }
}
```

## Web界面截图

Web界面包含以下功能区域：
- **上传区域**：支持点击上传或拖拽上传
- **预览区域**：显示原始图像
- **选项面板**：配置处理选项
- **进度显示**：实时显示处理进度
- **统计信息**：显示识别文本数、处理时间、平均置信度
- **结果展示**：以卡片形式展示各种处理结果
- **翻译详情**：列出所有识别和翻译的文本

## 注意事项

1. **字体问题**：确保系统中有中文字体（如simhei.ttf、simsun.ttc）
2. **内存占用**：处理大图像时可能需要较多内存
3. **GPU加速**：需要安装CUDA和cuDNN
4. **第一次运行**：PaddleOCR会自动下载模型文件
5. **浏览器兼容**：建议使用Chrome、Firefox、Edge等现代浏览器

## 系统要求

- Python 3.8+
- Windows/Linux/Mac
- 至少4GB内存
- 推荐有独立显卡（可选）

## 常见问题

### Q: 如何启动Web界面？
A: 运行 `python web_app.py`，然后在浏览器访问 http://localhost:5000

### Q: Web界面支持手机访问吗？
A: 支持，界面已做响应式设计，适配各种屏幕尺寸

### Q: OCR识别准确率低？
A: 尝试提高图像分辨率，或使用 `--quality low` 启用强力增强

### Q: 印章去除不干净？
A: 调整印章颜色范围，或手动指定印章颜色（红/蓝）

### Q: 翻译后的文字超出原文区域？
A: 系统会自动调整字体大小，如仍有问题可手动调整 `_calculate_font_size` 方法

## 许可证

MIT License
