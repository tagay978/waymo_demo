# -*- coding: utf-8 -*-
"""Live PV-RCNN++ inference with OpenPCDet (GPU). Same config/checkpoint/score threshold as the report result.

Uses the self-contained bundle in model/ when present (pcdet package with prebuilt CUDA ops for sm_75/86/89,
merged config, best5.pth), so it runs on another PC set up with setup_live_gpu.bat. Falls back to C:/OpenPCDet.
"""
import os, sys, time, importlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.join(HERE, 'model')
if os.path.isfile(os.path.join(BUNDLE, 'best5.pth')) and os.path.isdir(os.path.join(BUNDLE, 'pcdet')):
    PCDET_ROOT, WORK_DIR = BUNDLE, BUNDLE
    CFG = os.path.join(BUNDLE, 'pvpp_demo.yaml')
    CKPT = os.path.join(BUNDLE, 'best5.pth')
else:
    PCDET_ROOT, WORK_DIR = r'C:\OpenPCDet', r'C:\OpenPCDet\tools'
    CFG = 'cfgs/waymonpz_models/pv_rcnn_plusplus_drop3nbef_30ep.yaml'
    CKPT = r'C:\waymo_detection\pcdet_output\pv_rcnn_plusplus_drop3nbef_30ep\best5.pth'
SCORE_THRESH = 0.01          # same as the saved predictions (run_probe_top3.py --score_thresh 0.01)


def _imp_retry(name, tries=600, delay=0.1):
    for _ in range(tries):
        try:
            return importlib.import_module(name)
        except OSError:          # antivirus scanning freshly copied .pyd files
            for k in [m for m in sys.modules if m.startswith('pcdet')]:
                del sys.modules[k]
            time.sleep(delay)
    raise RuntimeError(name)


class LiveDetector:
    def __init__(self):
        if not os.path.isfile(CKPT) or not os.path.isdir(os.path.join(PCDET_ROOT, 'pcdet')):
            raise RuntimeError('실시간 추론용 모델 폴더(model\\)가 없습니다. 저장된 결과로 시연하세요.')
        try:
            import torch
            import spconv  # noqa: F401
        except ImportError as e:
            raise RuntimeError('실시간 추론 환경이 설치되지 않았습니다 (%s).\n'
                               'GPU 노트북이면 setup_live_gpu.bat를 먼저 실행하세요. 아니면 저장된 결과로 시연하세요.' % e.name)
        self.torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA GPU를 찾을 수 없습니다 (NVIDIA 드라이버 확인). 저장된 결과로 시연하세요.')
        cwd = os.getcwd(); os.chdir(WORK_DIR)
        if PCDET_ROOT in sys.path: sys.path.remove(PCDET_ROOT)
        sys.path.insert(0, PCDET_ROOT)
        try:
            cfg_mod = _imp_retry('pcdet.config')
            _imp_retry('pcdet.models'); _imp_retry('pcdet.datasets')
            from pcdet.datasets import build_dataloader
            from pcdet.models import build_network, load_data_to_gpu
            cfg = cfg_mod.cfg; cfg_mod.cfg_from_yaml_file(CFG, cfg)
            if WORK_DIR == BUNDLE:
                cfg.DATA_CONFIG.DATA_PATH = cfg.DATA_CONFIG.DATA_ROOT = BUNDLE
            pp = cfg.MODEL.POST_PROCESSING; pp['SCORE_THRESH'] = SCORE_THRESH
            cfg.MODEL.ROI_HEAD.NMS_CONFIG.TEST['SCORE_THRESH'] = SCORE_THRESH
            cfg.MODEL.DENSE_HEAD.POST_PROCESSING['SCORE_THRESH'] = SCORE_THRESH
            self.classes = list(cfg.CLASS_NAMES)
            self.ds, _, _ = build_dataloader(dataset_cfg=cfg.DATA_CONFIG, class_names=self.classes, batch_size=1,
                                             dist=False, workers=0, training=False)
            self.model = build_network(model_cfg=cfg.MODEL, num_class=len(self.classes), dataset=self.ds).cuda()
            ck = torch.load(CKPT, map_location='cuda', weights_only=False)
            self.model.load_state_dict(ck['model'] if 'model' in ck else ck)
            self.model.eval()
            self._load_to_gpu = load_data_to_gpu
        finally:
            os.chdir(cwd)

    def infer(self, npz_path, gt_boxes=None, gt_classes=None):
        """Returns (boxes_lidar (N,7), scores (N,), names (N,), elapsed_ms)."""
        torch = self.torch
        info = {'file': os.path.abspath(npz_path), 'split': 'validation'}
        if gt_boxes is not None:
            info['gt_override'] = {'boxes': np.asarray(gt_boxes).tolist(), 'classes': np.asarray(gt_classes).tolist()}
        self.ds.infos = [info]
        batch = self.ds.collate_batch([self.ds[0]])
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            self._load_to_gpu(batch)
            pred, _ = self.model(batch)
            ann = self.ds.generate_prediction_dicts(batch, pred, self.classes)[0]
        torch.cuda.synchronize(); ms = (time.perf_counter() - t0) * 1000
        return np.asarray(ann['boxes_lidar']), np.asarray(ann['score']), np.asarray(ann['name']), ms
