import torch
from torch import nn


class ResidualConvFuser(nn.Module):
    """잔차 BEV 융합(2026-11-03): out = lidar_bev + g(concat(img_bev, lidar_bev)).

    g의 마지막 1×1 conv를 0으로 초기화해 학습 시작 시점에는 out = lidar_bev(항등).
    사전학습된 LiDAR 모델(BEV 백본·헤드)을 그대로 이어받아, 카메라 정보가 필요한 만큼만 더해지도록 미세조정한다.
    OUT_CHANNEL은 LiDAR BEV 채널 수와 같아야 한다.
    """

    def __init__(self, model_cfg):
        super().__init__()
        self.model_cfg = model_cfg
        in_channel = model_cfg.IN_CHANNEL
        out_channel = model_cfg.OUT_CHANNEL
        self.conv = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(True),
            nn.Conv2d(out_channel, out_channel, 1),
        )
        nn.init.zeros_(self.conv[-1].weight)
        nn.init.zeros_(self.conv[-1].bias)

    def forward(self, batch_dict):
        img_bev = batch_dict['spatial_features_img']
        lidar_bev = batch_dict['spatial_features']
        batch_dict['spatial_features'] = lidar_bev + self.conv(torch.cat([img_bev, lidar_bev], dim=1))
        return batch_dict
