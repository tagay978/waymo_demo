import torch
import torch.nn as nn
import torch.nn.functional as F
from .voxelrcnn_head import VoxelRCNNHead


class VoxelRCNNImgHead(VoxelRCNNHead):
    """RoI 단계 카메라 융합(2026-11-08): Voxel R-CNN 2단계 정제에 이미지 특징을 더한다.

    BEV 융합(ResidualConvFuser)은 1단계 제안에만 카메라가 들어가지만, 여기서는 RoI 격자점(6×6×6)마다
    5개 카메라 FPN 특징(image_fpn[0], stride 8)을 투영해 쌍선형 표본추출하고, 보이는 카메라끼리 평균한 뒤
    작은 MLP로 줄여 LiDAR 격자 특징에 잔차로 더한다: f = f_lidar + vis · g(f_img).
    g의 마지막 층을 0으로 초기화해 학습 시작 시점에는 LiDAR 모델과 같다(사전학습 가중치 그대로 이어받음).
    상자 크기·방향 정제와 차종 점수(2단계)에 카메라가 직접 기여하도록 하는 것이 목적이다.
    """

    def __init__(self, backbone_channels, model_cfg, point_cloud_range, voxel_size, num_class=1, **kwargs):
        super().__init__(backbone_channels=backbone_channels, model_cfg=model_cfg, point_cloud_range=point_cloud_range,
                         voxel_size=voxel_size, num_class=num_class, **kwargs)
        icfg = model_cfg.IMG_FUSION
        self.num_cams = icfg.NUM_CAMERAS
        self.image_size = icfg.IMAGE_SIZE  # [H, W] 네트워크 입력(증강 후) 크기
        self.fpn_level = icfg.get('FPN_LEVEL', 0)
        c_lidar = sum(sum(x[-1] for x in self.pool_cfg.POOL_LAYERS[s].MLPS) for s in self.pool_cfg.FEATURES_SOURCE)
        self.img_mlp = nn.Sequential(
            nn.Linear(icfg.IN_CHANNEL, icfg.MID_CHANNEL, bias=False),
            nn.BatchNorm1d(icfg.MID_CHANNEL),
            nn.ReLU(True),
            nn.Linear(icfg.MID_CHANNEL, c_lidar),
        )
        nn.init.zeros_(self.img_mlp[-1].weight)
        nn.init.zeros_(self.img_mlp[-1].bias)

    def sample_image_features(self, batch_dict, grid_xyz):
        """grid_xyz: (B, M, 3) 증강된 LiDAR 좌표 → (B, M, C_img) 카메라 평균 특징, (B, M, 1) 보임 여부"""
        feat = batch_dict['image_fpn'][self.fpn_level]
        BN, C, Hf, Wf = feat.shape
        B, M, _ = grid_xyz.shape
        NC = self.num_cams
        feat = feat.view(B, NC, C, Hf, Wf)
        H, W = self.image_size
        lidar_aug = batch_dict['lidar_aug_matrix']
        l2i = batch_dict['lidar2image']
        img_aug = batch_dict['img_aug_matrix']
        out = grid_xyz.new_zeros(B, M, C)
        vis_all = grid_xyz.new_zeros(B, M, 1)
        for b in range(B):
            # 증강 역변환 → 원래 LiDAR 좌표
            p = grid_xyz[b] - lidar_aug[b, :3, 3]
            p = torch.inverse(lidar_aug[b, :3, :3]).matmul(p.t())  # (3, M)
            p = l2i[b, :, :3, :3].matmul(p) + l2i[b, :, :3, 3].reshape(-1, 3, 1)  # (NC, 3, M)
            z = p[:, 2, :]
            p = torch.cat([p[:, :2, :] / z.clamp(min=1e-5).unsqueeze(1), torch.ones_like(z).unsqueeze(1)], dim=1)
            p = img_aug[b, :, :3, :3].matmul(p) + img_aug[b, :, :3, 3].reshape(-1, 3, 1)
            u, v = p[:, 0, :], p[:, 1, :]  # (NC, M) 픽셀 좌표(가로, 세로)
            vis = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            g = torch.stack([u / W * 2 - 1, v / H * 2 - 1], dim=-1).unsqueeze(1)  # (NC, 1, M, 2)
            s = F.grid_sample(feat[b], g, mode='bilinear', padding_mode='zeros', align_corners=False)  # (NC, C, 1, M)
            s = s.squeeze(2).permute(0, 2, 1) * vis.unsqueeze(-1).float()  # (NC, M, C)
            n = vis.float().sum(0)  # (M,)
            out[b] = s.sum(0) / n.clamp(min=1).unsqueeze(-1)
            vis_all[b, :, 0] = (n > 0).float()
        return out, vis_all

    def forward(self, batch_dict):
        targets_dict = self.proposal_layer(
            batch_dict, nms_config=self.model_cfg.NMS_CONFIG['TRAIN' if self.training else 'TEST']
        )
        if self.training:
            targets_dict = self.assign_targets(batch_dict)
            batch_dict['rois'] = targets_dict['rois']
            batch_dict['roi_labels'] = targets_dict['roi_labels']

        pooled_features = self.roi_grid_pool(batch_dict)  # (BxN, 6x6x6, C)

        # 카메라 특징: 같은 격자점을 이미지로 투영
        G = self.pool_cfg.GRID_SIZE ** 3
        grid_xyz, _ = self.get_global_grid_points_of_roi(batch_dict['rois'], grid_size=self.pool_cfg.GRID_SIZE)
        grid_xyz = grid_xyz.view(batch_dict['batch_size'], -1, 3)
        img_feat, vis = self.sample_image_features(batch_dict, grid_xyz)
        img_feat = self.img_mlp(img_feat.view(-1, img_feat.shape[-1])) * vis.view(-1, 1)
        pooled_features = pooled_features + img_feat.view(-1, G, pooled_features.shape[-1])

        pooled_features = pooled_features.view(pooled_features.size(0), -1)
        shared_features = self.shared_fc_layer(pooled_features)
        rcnn_cls = self.cls_pred_layer(self.cls_fc_layers(shared_features))
        rcnn_reg = self.reg_pred_layer(self.reg_fc_layers(shared_features))

        if not self.training:
            batch_cls_preds, batch_box_preds = self.generate_predicted_boxes(
                batch_size=batch_dict['batch_size'], rois=batch_dict['rois'], cls_preds=rcnn_cls, box_preds=rcnn_reg
            )
            batch_dict['batch_cls_preds'] = batch_cls_preds
            batch_dict['batch_box_preds'] = batch_box_preds
            batch_dict['cls_preds_normalized'] = False
        else:
            targets_dict['rcnn_cls'] = rcnn_cls
            targets_dict['rcnn_reg'] = rcnn_reg
            self.forward_ret_dict = targets_dict

        return batch_dict
