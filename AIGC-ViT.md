## Patchify and Positional embedding
数学上是image embedding + pos_embed
```
import torch
import torch.nn as nn

class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.patch_size = patch_size
        self.grid = img_size // patch_size
        self.num_patches = self.grid ** 2
        # 用 Conv2d 等价实现：每个 patch 独立线性投影
        self.proj = nn.Conv2d(in_chans, embed_dim,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x):                 # x: [B, C, H, W]
        x = self.proj(x)                  # [B, D, H/P, W/P]
        x = x.flatten(2).transpose(1, 2)   # [B, N, D], N = (H/P)*(W/P)
        return x

class ViTEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3,
                 embed_dim=768, dropout=0.0):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        # 可学习位置编码：长度为 N+1（CLS + N 个 patch）
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)                 # [B, N, D]
        cls = self.cls_token.expand(B, -1, -1)  # [B, 1, D]
        x = torch.cat([cls, x], dim=1)          # [B, N+1, D]
        x = x + self.pos_embed                  # 广播相加：[1, N+1, D] -> [B, N+1, D]
        return self.dropout(x)
```









