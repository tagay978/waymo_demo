import torch.nn as nn
import torchvision


class TorchvisionResNet(nn.Module):
    """torchvision ResNet 영상 백본(BEVFusion 카메라 분기용, 2026-11-03).

    ImageNet 가중치는 torchvision 표준 API로 불러온다(로컬 캐시 ~/.cache/torch/hub/checkpoints).
    출력: OUT_INDICES 단계(C2=1, C3=2, C4=3, C5=4)의 특징맵 목록 → batch_dict['image_features'].
    ResNet-50 채널: C3 512, C4 1024, C5 2048.
    """

    def __init__(self, model_cfg):
        super().__init__()
        self.model_cfg = model_cfg
        depth = model_cfg.get('DEPTH', 50)
        weights = model_cfg.get('WEIGHTS', 'IMAGENET1K_V2')
        net = getattr(torchvision.models, 'resnet%d' % depth)(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layers = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])
        self.out_indices = model_cfg.get('OUT_INDICES', [2, 3, 4])
        # 앞쪽(stem + layer1)은 고정 — BEVFusion/mmdet 관례(frozen_stages=1), BN 통계는 학습
        if model_cfg.get('FREEZE_STEM', True):
            for p in list(self.stem.parameters()) + list(self.layers[0].parameters()):
                p.requires_grad = False

    def init_weights(self):
        pass  # 가중치는 생성자에서 torchvision으로 이미 로드

    def forward(self, batch_dict):
        x = batch_dict['camera_imgs']
        B, N, C, H, W = x.size()
        x = self.stem(x.view(B * N, C, H, W))
        outs = []
        for i, layer in enumerate(self.layers, start=1):
            x = layer(x)
            if i in self.out_indices:
                outs.append(x)
        batch_dict['image_features'] = outs
        return batch_dict
