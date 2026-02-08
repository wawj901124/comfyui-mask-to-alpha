import torch
import numpy as np
from PIL import Image

class MaskToAlphaNode:
    CATEGORY = "图像处理/抠图"
    # 1. 新增一个输出类型，对应新增的输出端口
    RETURN_TYPES = ("IMAGE", "IMAGE")
    # 2. 给新输出端口命名，便于识别
    RETURN_NAMES = ("带透明通道的原图", "仅遮罩区域透明图")
    FUNCTION = "mask_to_alpha"

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "图像": ("IMAGE",),
                "遮罩": ("MASK",),
            },
            "optional": {
                "遮罩模糊强度": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.1}),
            }
        }

    def mask_to_alpha(self, 图像, 遮罩, 遮罩模糊强度=0.0):
        # 处理图像张量
        image = 图像
        batch_size, h, w, c = image.shape
        assert c == 3, "输入图像必须是RGB格式（3通道）"

        # 处理遮罩张量
        mask = 遮罩.unsqueeze(-1)  # [batch, H, W, 1]

        # 修复模糊逻辑：确保kernel_size是正奇数
        if 遮罩模糊强度 > 0:
            from torchvision import transforms
            # 计算kernel_size，确保是≥1的奇数
            kernel_size = int(遮罩模糊强度 * 2 + 1)
            kernel_size = max(1, kernel_size if kernel_size % 2 == 1 else kernel_size + 1)
            blur = transforms.GaussianBlur(kernel_size=kernel_size, sigma=遮罩模糊强度)
            mask_blur = mask.permute(0, 3, 1, 2)  # 调整维度适配高斯模糊
            mask_blur = blur(mask_blur)
            mask = mask_blur.permute(0, 2, 3, 1)

        # 原逻辑：RGB通道保留完整原图，仅追加Alpha通道
        rgba_image_original = torch.cat([image, mask], dim=-1)
        
        # 3. 新增逻辑：RGB通道仅保留遮罩区域的原图，其余区域置0；Alpha通道为遮罩
        # 先让RGB通道和遮罩相乘（非遮罩区域RGB直接置0）
        masked_rgb = image * mask
        # 再拼接Alpha通道，得到“仅遮罩区域可见、其余完全透明”的图像
        rgba_image_mask_only = torch.cat([masked_rgb, mask], dim=-1)

        # 4. 返回两个输出，对应两个输出端口
        return (rgba_image_original, rgba_image_mask_only)

NODE_CLASS_MAPPINGS = {
    "MaskToAlpha (生成透明图像)": MaskToAlphaNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MaskToAlpha (生成透明图像)": "MaskToAlpha 🎨 (生成透明图像)"
}

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']