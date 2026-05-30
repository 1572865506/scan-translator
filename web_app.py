"""
扫描件翻译Web应用
提供友好的Web界面
"""

import os
import uuid
import json
import base64
from datetime import datetime
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_file, url_for
from werkzeug.utils import secure_filename
import cv2
import numpy as np
from PIL import Image
import io

from app import ScanTranslator

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB最大文件大小
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'output'

# 确保目录存在
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# 全局翻译器实例
translator = None


def get_translator():
    """获取或创建翻译器实例"""
    global translator
    if translator is None:
        config = {
            'lang': 'ch',
            'use_gpu': False,
            'translator_type': 'mock',
            'min_confidence': 0.7
        }
        translator = ScanTranslator(config)
    return translator


@app.route('/')
def index():
    """主页"""
    return render_template('index.html')


@app.route('/api/upload', methods=['POST'])
def upload_file():
    """处理文件上传"""
    if 'file' not in request.files:
        return jsonify({'error': '没有文件'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': '没有选择文件'}), 400
    
    # 检查文件类型
    allowed_extensions = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}
    if not file.filename.lower().endswith(tuple(allowed_extensions)):
        return jsonify({'error': '不支持的文件格式'}), 400
    
    # 生成唯一文件名
    file_id = str(uuid.uuid4())[:8]
    filename = f"{file_id}_{secure_filename(file.filename)}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    
    # 保存文件
    file.save(filepath)
    
    # 读取图像信息
    try:
        img = cv2.imread(filepath)
        if img is None:
            return jsonify({'error': '无法读取图像'}), 400
        
        height, width = img.shape[:2]
        
        return jsonify({
            'success': True,
            'file_id': file_id,
            'filename': filename,
            'original_name': file.filename,
            'width': width,
            'height': height,
            'preview_url': f'/api/preview/{filename}'
        })
    except Exception as e:
        return jsonify({'error': f'处理图像失败: {str(e)}'}), 500


@app.route('/api/preview/<filename>')
def preview_image(filename):
    """预览图像"""
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if os.path.exists(filepath):
        return send_file(filepath)
    return jsonify({'error': '文件不存在'}), 404


@app.route('/api/process', methods=['POST'])
def process_image():
    """处理图像"""
    data = request.json
    
    filename = data.get('filename')
    if not filename:
        return jsonify({'error': '缺少文件名'}), 400
    
    input_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(input_path):
        return jsonify({'error': '文件不存在'}), 404
    
    # 获取处理选项
    target_lang = data.get('target_lang', 'en')
    remove_stamp = data.get('remove_stamp', True)
    bilingual = data.get('bilingual', False)
    
    try:
        # 获取翻译器并处理
        trans = get_translator()
        result = trans.process(
            image_path=input_path,
            output_dir=app.config['OUTPUT_FOLDER'],
            target_lang=target_lang,
            remove_stamp=remove_stamp,
            bilingual=bilingual
        )
        
        # 生成结果URL
        base_name = Path(filename).stem
        output_files = {
            'translated': f'/api/output/{base_name}_translated.png',
            'preprocessed': f'/api/output/{base_name}_preprocessed.png',
            'ocr_vis': f'/api/output/{base_name}_ocr_vis.png',
        }
        
        if remove_stamp:
            output_files['no_stamp'] = f'/api/output/{base_name}_no_stamp.png'
        
        return jsonify({
            'success': True,
            'result': {
                'translations': result.get('translations', []),
                'text_count': result['steps'][2]['text_count'] if len(result['steps']) > 2 else 0,
                'output_files': output_files
            }
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'处理失败: {str(e)}'}), 500


@app.route('/api/output/<filename>')
def get_output(filename):
    """获取输出文件"""
    filepath = os.path.join(app.config['OUTPUT_FOLDER'], filename)
    if os.path.exists(filepath):
        return send_file(filepath)
    return jsonify({'error': '文件不存在'}), 404


@app.route('/api/download/<filename>')
def download_file(filename):
    """下载文件"""
    filepath = os.path.join(app.config['OUTPUT_FOLDER'], filename)
    if os.path.exists(filepath):
        return send_file(filepath, as_attachment=True)
    return jsonify({'error': '文件不存在'}), 404


@app.route('/api/history')
def get_history():
    """获取处理历史"""
    history = []
    output_dir = app.config['OUTPUT_FOLDER']
    
    # 查找所有结果JSON文件
    for json_file in Path(output_dir).glob('*_result.json'):
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                history.append({
                    'timestamp': data.get('timestamp', ''),
                    'input_file': data.get('input_file', ''),
                    'text_count': data['steps'][2]['text_count'] if len(data.get('steps', [])) > 2 else 0
                })
        except:
            pass
    
    # 按时间排序
    history.sort(key=lambda x: x['timestamp'], reverse=True)
    
    return jsonify({'history': history[:10]})  # 只返回最近10条


if __name__ == '__main__':
    print("启动扫描件翻译Web应用...")
    print("请在浏览器中访问: http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)
