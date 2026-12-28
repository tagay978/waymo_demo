from .bevfusion import BevFusion
from .detector3d_template import Detector3DTemplate


class VoxelRCNNFusion(BevFusion):
    """Voxel R-CNN + 카메라 BEV 융합(BEVFusion식, 2026-11-03).

    LiDAR 분기(VoxelBackBone8x → HeightCompression)와 카메라 분기(Swin-T → FPN → DepthLSS)를
    BEV에서 ConvFuser로 합친 뒤, Voxel R-CNN과 같은 BEV 백본 · CenterHead(1단계 제안) · VoxelRCNNHead(2단계 정제)를 쓴다.
    2단계 정제는 LiDAR 3D 복셀 특징을 그대로 쓰므로, 카메라는 제안 단계(위치 후보와 차종 점수)에 기여한다.
    모듈 구성(topology)은 BevFusion과 같고, 손실과 후처리는 Voxel R-CNN 방식(RPN + RCNN)이다.
    """

    def forward(self, batch_dict):
        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()
            return {'loss': loss}, tb_dict, disp_dict
        # BevFusion.post_processing은 TransFusion 출력 전용이라 기본(Voxel R-CNN) 후처리를 쓴다
        pred_dicts, recall_dicts = Detector3DTemplate.post_processing(self, batch_dict)
        return pred_dicts, recall_dicts

    def get_training_loss(self):
        disp_dict = {}
        loss_rpn, tb_dict = self.dense_head.get_loss()
        loss_rcnn, tb_dict = self.roi_head.get_loss(tb_dict)
        return loss_rpn + loss_rcnn, tb_dict, disp_dict
