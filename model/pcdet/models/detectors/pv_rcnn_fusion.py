from .bevfusion import BevFusion
from .detector3d_template import Detector3DTemplate


class PVRCNNFusion(BevFusion):
    """PV-RCNN(원본) + 카메라 BEV 융합(BEVFusion식, 2026-11-16).

    LiDAR 분기(VoxelBackBone8x → HeightCompression)와 카메라 분기(Swin-T → FPN → DepthLSS)를 BEV에서
    ResidualConvFuser로 합친 뒤 PV-RCNN과 같은 BEV 백본 · AnchorHeadSingle · VSA · PointHeadSimple · PVRCNNHead를 쓴다.
    BevFusion 기본 순서는 pfe가 fuser 앞이라 키포인트가 LiDAR BEV만 보게 되므로, pfe를 fuser 뒤로 옮겨
    VSA의 'bev' 특징(spatial_features)이 융합 BEV가 되게 한다 → 카메라가 2단계(RoI 격자 풀링)까지 들어간다.
    """

    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)

    def build_networks(self):
        self.module_topology = [
            'vfe', 'backbone_3d', 'map_to_bev_module',
            'image_backbone', 'neck', 'vtransform', 'fuser',
            'pfe', 'backbone_2d', 'dense_head', 'point_head', 'roi_head'
        ]
        return super().build_networks()

    def forward(self, batch_dict):
        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()
            return {'loss': loss}, tb_dict, disp_dict
        # BevFusion.post_processing은 TransFusion 출력 전용이라 기본(PV-RCNN) 후처리를 쓴다
        pred_dicts, recall_dicts = Detector3DTemplate.post_processing(self, batch_dict)
        return pred_dicts, recall_dicts

    def get_training_loss(self):
        disp_dict = {}
        loss_rpn, tb_dict = self.dense_head.get_loss()
        loss_point, tb_dict = self.point_head.get_loss(tb_dict)
        loss_rcnn, tb_dict = self.roi_head.get_loss(tb_dict)
        return loss_rpn + loss_point + loss_rcnn, tb_dict, disp_dict
