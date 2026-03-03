import os
import io
import base64
import librosa
import numpy as np
import matplotlib.pyplot as plt
from flask import Flask, request, render_template, jsonify
import soundfile as sf

app = Flask(__name__)

def generate_lsystem(n_iter):
    axiom = "X"
    rules = {"X": "F[+X]F[-X]+X", "F": "FF"}
    result = axiom
    for _ in range(n_iter):
        result = "".join([rules.get(c, c) for c in result])
    return result

def process_audio_and_draw(audio_path):
    # 1. Librosa 提取特征：限制最大 5 秒，降低采样率到 22050Hz，极大减少内存压力
    y, sr = librosa.load(audio_path, sr=22050, duration=5.0)
    
    # 提取 RMS (音量), Spectral Centroid (频谱质心), Pitch (音高)
    rms = librosa.feature.rms(y=y)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    pitches, magnitudes = librosa.core.piptrack(y=y, sr=sr)
    
    # 获取每一帧的主导音高
    pitch = []
    for t in range(magnitudes.shape[1]):
        index = magnitudes[:, t].argmax()
        pitch.append(pitches[index, t])
    pitch = np.array(pitch)

    # 归一化特征到 0-1 之间，用于控制 L-system 参数
    def normalize(arr):
        return (arr - np.min(arr)) / (np.max(arr) - np.min(arr) + 1e-8)
    
    rms_norm = normalize(rms)
    pitch_norm = normalize(pitch)
    cen_norm = normalize(centroid)

    # 2. 生成 L-system 字符串
    l_string = generate_lsystem(n_iter=6)
    
    # 3. 解析 L-system 并进行几何计算 (替代 Turtle)
    # 进行一次预演计算以获取最大距离 (max_d)，用于后续的 d_norm
    def dry_run(l_str):
        x, y, angle = 0.0, 0.0, 90.0
        stack = []
        max_dist = 0.0
        for char in l_str:
            if char == 'F':
                x += np.cos(np.radians(angle)) * 1.0 # 假设基础步长为1
                y += np.sin(np.radians(angle)) * 1.0
                dist = np.sqrt(x**2 + y**2)
                if dist > max_dist: max_dist = dist
            elif char == '[':
                stack.append((x, y, angle))
            elif char == ']':
                x, y, angle = stack.pop()
            elif char == '+':
                angle += 25.0
            elif char == '-':
                angle -= 25.0
        return max_dist

    max_d = dry_run(l_string)
    if max_d == 0: max_d = 1.0

    # 实际绘图数据收集
    x, y, current_angle = 0.0, 0.0, 90.0
    stack = []
    lines = [] # 存储线段 (x1, y1, x2, y2, linewidth, color)
    
    audio_idx = 0
    thick_scale = 1.0

    for char in l_string:
        if audio_idx >= len(rms_norm):
            audio_idx = 0 # 循环使用音频特征
            
        # 提取当前步的音频特征映射
        rv = rms_norm[audio_idx]
        step = 1.0 + rv * 2.0  # 步长受音量影响
        turn_angle = 20.0 + pitch_norm[audio_idx] * 15.0 # 角度受音高影响
        jitter = (cen_norm[audio_idx] - 0.5) * 5.0 # 抖动受频谱质心影响

        if char == 'F':
            x_new = x + np.cos(np.radians(current_angle + jitter)) * step
            y_new = y + np.sin(np.radians(current_angle + jitter)) * step
            
            # 计算中点到原点的距离 d，并归一化
            mid_x, mid_y = (x + x_new)/2, (y + y_new)/2
            d = np.sqrt(mid_x**2 + mid_y**2)
            d_norm = min(d / max_d, 1.0)
            
            # 核心公式计算
            wallness = 1 - d_norm**1.6
            
            if wallness < 0.18:
                # 判定为植物段
                is_wall = 0
                lw_wall = 0.3 # 极细植物线
                color = '#4caf50' # 绿色系植物
            else:
                # 判定为墙段
                is_wall = 1
                lw_wall = (0.8 + 5.0 * rv) * thick_scale * wallness
                color = '#2c3e50' # 蓝灰色墙体
            
            lines.append((x, y, x_new, y_new, lw_wall, color))
            x, y = x_new, y_new
            audio_idx += 1
            
        elif char == '[':
            stack.append((x, y, current_angle))
        elif char == ']':
            x, y, current_angle = stack.pop()
        elif char == '+':
            current_angle += turn_angle
        elif char == '-':
            current_angle -= turn_angle

    # 4. 使用 Matplotlib 绘制图像
    fig, ax = plt.subplots(figsize=(10, 10), facecolor='#f4f7f6')
    ax.set_facecolor('#f4f7f6')
    
    for (x1, y1, x2, y2, lw, color) in lines:
        ax.plot([x1, x2], [y1, y2], color=color, linewidth=lw, solid_capstyle='round')

    ax.axis('equal')
    ax.axis('off')
    plt.tight_layout()

    # 5. 将图像转为 Base64 传给前端
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight', transparent=True)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    
    return img_base64

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process_audio():
    if 'audio' not in request.files:
        return jsonify({'error': '未收到音频文件'}), 400
    
    file = request.files['audio']
    if file.filename == '':
        return jsonify({'error': '文件为空'}), 400

    # 保存临时文件
    filepath = "temp_audio.wav"
    file.save(filepath)

    try:
        # 处理并生成图像
        img_base64 = process_audio_and_draw(filepath)
        return jsonify({'image': img_base64})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)

if __name__ == '__main__':

    app.run(host='0.0.0.0', port=5000, debug=True)
