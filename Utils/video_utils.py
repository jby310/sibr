import os
import yt_dlp
import cv2

def download_youtube_video(url, output_name="re10k_video"):
    # 配置参数：核心是outtmpl
    ydl_opts = {
        # outtmpl指定保存路径和文件名，%(ext)s会自动替换为视频格式（mp4/webm等）
        'outtmpl': f're10k/videos/train/{output_name}.%(ext)s',
        # 可选：指定下载格式（优先mp4），避免格式混乱
        'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
    }
    
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        # 下载并返回视频信息（可选）
        video_info = ydl.extract_info(url, download=True)
        print(f"下载完成！文件名为：{output_name}.{video_info['ext']}")



def extract_frames(txt_path, video_dir, output_dir):
    # 1. 获取对应的视频文件路径
    # 假设 txt 文件名与视频文件名一致（例如 0a0a998c176713fd.mp4）
    video_id = os.path.splitext(os.path.basename(txt_path))[0]
    video_path = os.path.join(video_dir, f"{video_id}.mp4")
    
    if not os.path.exists(video_path):
        print(f"跳过：未找到视频文件 {video_path}")
        return

    # 2. 创建该视频对应的图片保存目录
    video_output_dir = os.path.join(output_dir, video_id)
    os.makedirs(video_output_dir, exist_ok=True)

    # 3. 读取视频
    cap = cv2.VideoCapture(video_path)
    
    # 4. 解析 txt 文件并抽帧
    with open(txt_path, 'r') as f:
        lines = f.readlines()
        
    print(f"正在处理视频: {video_id}, 计划提取 {len(lines)} 帧")

    for line in lines[1:]: # 跳过第一行url
        parts = line.split()
        if not parts: continue
        
        # 第一列是时间戳（通常为微秒）
        timestamp_us = int(parts[0])
        # 转换为毫秒 (ms)，因为 OpenCV 设置位置使用毫秒
        timestamp_ms = timestamp_us / 1000.0
        
        # 定位到指定时间戳
        cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_ms)
        ret, frame = cap.read()
        
        if ret:
            # 按时间戳命名保存图片
            img_name = f"{timestamp_us}.jpg"
            save_path = os.path.join(video_output_dir, img_name)
            cv2.imwrite(save_path, frame)
        else:
            print(f"无法读取时间戳 {timestamp_us} 处的帧")

    cap.release()