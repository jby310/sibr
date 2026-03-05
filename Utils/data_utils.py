import torch
from torch.utils.data import Dataset
import os
from PIL import Image
from torchvision import transforms

class RE10KDataset(Dataset):
    def __init__(self, image_root, text_root, transform=None):
        """
        Args:
            image_root (str): 抽帧后图片存放的根目录 (例如 './image')
            text_root (str): 原始 txt 文件存放目录 (例如 './data/re10k/train')
            transform: 对单张图片的 torchvision transforms 处理
        """
        self.image_root = image_root
        self.text_root = text_root
        
        # 如果没有传入 transform，默认转换为 Tensor
        if transform is None:
            self.transform = transforms.Compose([
                transforms.ToTensor(), # 自动将 [0, 255] 转为 [0.0, 1.0] 且维度变为 [C, H, W]
            ])
        else:
            self.transform = transform
        
        # 获取所有场景 ID
        self.scene_ids = sorted([os.path.splitext(f)[0] for f in os.listdir(text_root) if f.endswith('.txt')])

    def __len__(self):
        return len(self.scene_ids)

    def __getitem__(self, scene_id):
        txt_path = os.path.join(self.text_root, f"{scene_id}.txt")
        scene_img_dir = os.path.join(self.image_root, scene_id)

        images = []
        intrinsics = []
        distortions = []
        poses = []
        timestamps = []

        if not os.path.exists(txt_path):
            return None

        with open(txt_path, 'r') as f:
            lines = f.readlines()[1:] # 跳过第一行url
            for line in lines:
                data = list(map(float, line.split()))
                if not data: continue
                
                ts_raw = data[0]
                timestamp_int = int(ts_raw)
                img_path = os.path.join(scene_img_dir, f"{timestamp_int}.jpg")
                
                # 检查图片是否存在
                if not os.path.exists(img_path):
                    continue

                # 1. 处理图像：打开 -> 转换 -> Tensor
                img = Image.open(img_path).convert('RGB')
                img_tensor = self.transform(img) # 这里执行了 ToTensor()
                
                # 2. 内参矩阵 K (3x3)
                # data[1:5] 分别是 fx, fy, cx, cy
                K = torch.tensor([
                    [data[1], 0,       data[3]],
                    [0,       data[2], data[4]],
                    [0,       0,       1]
                ], dtype=torch.float32)

                # 3. 畸变参数 (k1, k2)
                dist = torch.tensor([data[5], data[6]], dtype=torch.float32)

                # 4. 外参矩阵 (Camera-to-World, 3x4)
                # data[7:16] 是旋转矩阵 R, data[16:19] 是平移 T
                R = torch.tensor(data[7:16]).view(3, 3)
                T = torch.tensor(data[16:19]).view(3, 1)
                c2w = torch.cat([R, T], dim=1) 

                images.append(img_tensor)
                intrinsics.append(K)
                distortions.append(dist)
                poses.append(c2w)
                timestamps.append(ts_raw)

        # 将列表转换为堆叠的 Tensor
        return {
            "scene_id": scene_id,
            "images": torch.stack(images),         # [N, 3, H, W]
            "viewpoint_cameras": {
                "intrinsics": torch.stack(intrinsics),   # [N, 3, 3]
                "distortions": torch.stack(distortions), # [N, 2]
                "poses": torch.stack(poses),             # [N, 3, 4]
            },
            "timestamps": torch.tensor(timestamps)   # [N]
        }
