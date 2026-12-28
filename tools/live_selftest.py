# -*- coding: utf-8 -*-
"""Self test for live GPU inference: run the bundled model on a few demo frames and compare with the saved
predictions (pred_pvpp_best5.pkl). Run by setup_live_gpu.bat; exit code 0 = OK."""
import os, sys, json, pickle
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from live_infer import LiveDetector  # noqa: E402

import torch  # noqa: E402
print('torch %s / CUDA %s / GPU %s' % (torch.__version__, torch.version.cuda,
                                     torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'))
det = LiveDetector()
seg = os.path.join(HERE, 'data', '20m', sorted(os.listdir(os.path.join(HERE, 'data', '20m')))[0])
labels = json.load(open(os.path.join(seg, 'labels.json'), encoding='utf-8'))
saved = {q['frame_id']: q for q in pickle.load(open(os.path.join(seg, 'pred_pvpp_best5.pkl'), 'rb'))}
ok = True
for fid in sorted(labels)[:3]:
    L = labels[fid]
    b, s, n, ms = det.infer(os.path.join(seg, 'frames', fid + '.npz'), L['boxes'], L['classes'])
    q = saved[fid]; m_live = s >= 0.3; m_saved = np.asarray(q['score']) >= 0.3
    print('%s  %.0f ms  boxes(score>=0.3) live %d / saved %d  top score live %.3f / saved %.3f'
          % (fid, ms, m_live.sum(), m_saved.sum(), s.max() if len(s) else 0, np.max(q['score']) if len(q['score']) else 0))
    if abs(int(m_live.sum()) - int(m_saved.sum())) > max(3, 0.1 * m_saved.sum()):
        ok = False
print('SELFTEST %s' % ('OK' if ok else 'MISMATCH'))
sys.exit(0 if ok else 1)
