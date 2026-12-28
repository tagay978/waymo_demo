# -*- coding: utf-8 -*-
"""3D LiDAR vehicle-type detection demo (PV-RCNN++).

data/<10m|20m|30m>/<segment>/  frames/*.npz, cam/*_<1..5>.jpg, calib.json, labels.json, pred_pvpp_best5.pkl
"""
import os, sys, json, pickle, time, subprocess
# torch must be imported BEFORE cv2/PyQt5 on Windows, otherwise loading torch later (live inference)
# fails with "OSError: [WinError 1114] ... c10.dll". Optional: saved-results mode works without torch.
try:
    import torch  # noqa: F401
except Exception:
    pass
import numpy as np
import cv2
from PyQt5 import QtCore, QtGui, QtWidgets
# Qt5 garbles non-ASCII (e.g. Korean) folder names in its built-in plugin path -> "Could not find the Qt
# platform plugin 'windows'". Point Qt at PyQt5's plugin folder explicitly (unicode-safe) before QApplication.
_QT_PLUGINS = os.path.join(os.path.dirname(QtCore.__file__), 'Qt5', 'plugins')
if os.path.isdir(_QT_PLUGINS):
    QtCore.QCoreApplication.setLibraryPaths([_QT_PLUGINS])
    os.environ.setdefault('QT_QPA_PLATFORM_PLUGIN_PATH', os.path.join(_QT_PLUGINS, 'platforms'))
import pyqtgraph as pg

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scoring import CLASSES, match_frame, segment_ap, corners_batch

DATA = os.path.join(HERE, 'data')
KOR = {'Vehicle': '소형', 'Large_Vehicle': '대형', 'Cyclist': '이륜'}
# Light theme: gray UI + white LiDAR view -> dark, saturated colors. Camera photos keep the bright ones (*_CAM).
CCOL = {'Vehicle': (0, 98, 204), 'Large_Vehicle': (214, 100, 0), 'Cyclist': (142, 36, 196)}
SCOL = {'TP': (0, 138, 62), 'FP': (214, 32, 32), 'FN': (176, 120, 0), 'IGN': (120, 120, 120)}
CCOL_CAM = {'Vehicle': (79, 195, 247), 'Large_Vehicle': (255, 167, 38), 'Cyclist': (174, 120, 255)}
SCOL_CAM = {'TP': (76, 217, 100), 'FP': (255, 69, 58), 'FN': (255, 214, 10), 'IGN': (140, 140, 140)}
UI = dict(window='#d5d9de', panel='#eef0f3', alt='#e2e6ea', button='#c4cad1', text='#16191d', sub='#4a5562',
          accent='#0b57b0', border='#a3acb6', hl='#1f6feb', cam_bg='#c9ced5')
CAMS = {'1': '전방', '2': '전방 좌측', '3': '전방 우측', '4': '측면 좌측', '5': '측면 우측'}
# Report result (test split 1,298 frames, Waymo LEVEL_1, IoU 0.7, PV-RCNN++ best5) - drop3nbef_models_result.txt
OFFICIAL = {10: ((97.1, 88.3, 68.7, 84.7), (97.5, 88.3, 74.7, 86.8)),
            20: ((96.7, 86.1, 74.5, 85.8), (97.6, 95.1, 86.9, 93.2)),
            30: ((93.9, 83.0, 75.4, 84.1), (96.5, 89.6, 88.7, 91.6))}
FONT = 'Malgun Gothic'


def height_lut():
    import matplotlib
    g = np.linspace(185, 25, 256)                 # white LiDAR view: low points light gray -> high points near black
    return np.repeat(g[:, None], 3, 1).astype(np.uint8)


LUT = height_lut()


def box_corners3d(b):
    cx, cy, cz, dx, dy, dz, h = b[:7]
    x = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * dx / 2
    y = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * dy / 2
    z = np.array([-1, -1, -1, -1, 1, 1, 1, 1]) * dz / 2
    c, s = np.cos(h), np.sin(h)
    return np.stack([cx + x * c - y * s, cy + x * s + y * c, cz + z], 1)


EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


class Segment:
    def __init__(self, path, rng):
        self.path, self.rng, self.name = path, rng, os.path.basename(path)
        self.labels = json.load(open(os.path.join(path, 'labels.json'), encoding='utf-8'))
        self.calib = json.load(open(os.path.join(path, 'calib.json'), encoding='utf-8'))
        self.frames = sorted(self.labels, key=lambda f: int(f.split('_')[-1]))
        self.saved = {q['frame_id']: q for q in pickle.load(open(os.path.join(path, 'pred_pvpp_best5.pkl'), 'rb'))}
        self.live = {}
        self._match = {}

    def pred(self, fid, live):
        src = self.live if live else self.saved
        q = src.get(fid)
        if q is None: return None
        return np.asarray(q['boxes_lidar'], np.float64).reshape(-1, 7), np.asarray(q['name']), np.asarray(q['score'], float)

    def gt(self, fid):
        L = self.labels[fid]
        return np.asarray(L['boxes'], np.float64).reshape(-1, 7), np.asarray(L['classes']), np.asarray(L['l1'])

    def ap(self, live, frames=None):
        """AP over `frames` (default: whole segment). Frames without a prediction yet (live mode) are skipped.
        Returns (result, n_frames_used) or (None, 0)."""
        fr, ms = [], []
        for f in (self.frames if frames is None else frames):
            p = self.pred(f, live)
            if p is None: continue
            G, gc, gl = self.gt(f); fr.append((G, gc, gl, p[0], p[1], p[2]))
            key = (f, live)                       # predictions never change once made, so matches can be cached
            if key not in self._match:
                self._match[key] = match_frame(G, gc, gl, p[0], p[1], p[2], self.rng)
            ms.append(self._match[key])
        return (segment_ap(fr, self.rng, matches=ms), len(fr)) if fr else (None, 0)


class InferWorker(QtCore.QThread):
    status = QtCore.pyqtSignal(str)
    done_frame = QtCore.pyqtSignal(str, float)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, seg, fids, parent=None):
        super().__init__(parent); self.seg, self.fids = seg, fids
        self.stop = False

    det = None

    def run(self):
        try:
            if InferWorker.det is None:
                self.status.emit('모델 불러오는 중 (PV-RCNN++ best5)...')
                from live_infer import LiveDetector
                InferWorker.det = LiveDetector()
            for fid in self.fids:
                if self.stop: break
                G, gc, _ = self.seg.gt(fid)
                b, s, n, ms = InferWorker.det.infer(os.path.join(self.seg.path, 'frames', fid + '.npz'), G, gc)
                self.seg.live[fid] = {'frame_id': fid, 'boxes_lidar': b, 'score': s, 'name': n, 'ms': ms}
                self.done_frame.emit(fid, ms)
        except Exception as e:
            import traceback
            self.failed.emit('%s\n\n%s' % (e, traceback.format_exc()[-1500:]))


class CamView(QtWidgets.QWidget):
    """One camera tile: caption on top, image scaled to fit (keeps aspect), rescales on resize."""
    def __init__(self, title):
        super().__init__()
        self.title, self.img, self.msg = title, None, ''
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.setMinimumSize(120, 90)

    def set_image(self, qimg):
        self.img, self.msg = qimg, ''; self.update()

    def set_message(self, msg):
        self.img, self.msg = None, msg; self.update()

    def paintEvent(self, e):
        p = QtGui.QPainter(self); p.fillRect(self.rect(), QtGui.QColor(UI['cam_bg']))
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        cap_h = self.fontMetrics().height() + 4
        area = self.rect().adjusted(0, cap_h, 0, 0)
        p.setPen(QtGui.QColor(UI['text']))
        p.drawText(self.rect().adjusted(0, 0, 0, -area.height()), QtCore.Qt.AlignCenter, self.title)
        if self.img is not None and area.width() > 0 and area.height() > 0:
            s = self.img.size().scaled(area.size(), QtCore.Qt.KeepAspectRatio)
            tgt = QtCore.QRect(QtCore.QPoint(0, 0), s); tgt.moveCenter(area.center())
            p.drawImage(tgt, self.img)
        elif self.msg:
            p.drawText(area, QtCore.Qt.AlignCenter, self.msg)
        p.end()


class BevView(pg.PlotWidget):
    def __init__(self):
        super().__init__(background='w')
        self.setAspectLocked(True)
        self.showGrid(x=False, y=False)
        for ax in ('left', 'bottom'):
            self.getAxis(ax).setPen(pg.mkPen('#6b7480')); self.getAxis(ax).setTextPen(pg.mkPen(UI['text']))
        self.setLabel('bottom', '좌우 (m, 오른쪽 +)'); self.setLabel('left', '전후 (m, 전방 +)')
        self.img = pg.ImageItem(); self.addItem(self.img)
        self.items = []

    def clear_items(self):
        for it in self.items: self.removeItem(it)
        self.items = []

    def add(self, it):
        self.addItem(it); self.items.append(it); return it

    def draw_points(self, pts, rng):
        ext = rng + 8.0; res = max(ext * 2 / 1000.0, 0.03)
        n = int(np.ceil(ext * 2 / res))
        m = (np.abs(pts[:, 0]) < ext) & (np.abs(pts[:, 1]) < ext) & (pts[:, 2] > -2.5) & (pts[:, 2] < 4.5)
        p = pts[m]
        ix = ((-p[:, 1] + ext) / res).astype(int); iy = ((p[:, 0] + ext) / res).astype(int)
        ix = np.clip(ix, 0, n - 1); iy = np.clip(iy, 0, n - 1)
        zc = np.clip(((p[:, 2] + 2.0) / 5.0 * 255), 0, 255).astype(int)
        o = np.argsort(p[:, 2])                      # higher points drawn last
        img = np.full((n, n, 3), 255, np.uint8)
        col = LUT[zc[o]].astype(np.float32)
        far = np.hypot(p[o, 0], p[o, 1]) > rng
        col[far] = 255 - (255 - col[far]) * 0.35     # outside the radius: faded toward white
        img[ix[o], iy[o]] = col.astype(np.uint8)
        img = np.minimum(img, cv2.erode(img, np.ones((2, 2), np.uint8)))   # thicken points (dark wins on white)
        self.img.setImage(img, levels=(0, 255))
        self.img.setRect(QtCore.QRectF(-ext, -ext, n * res, n * res))
        self.setRange(xRange=(-ext, ext), yRange=(-ext, ext), padding=0.0)

    def draw_ring(self, rng):
        t = np.linspace(0, 2 * np.pi, 361)
        self.add(pg.PlotCurveItem(rng * np.cos(t), rng * np.sin(t), pen=pg.mkPen((60, 60, 60, 170), width=1.5, style=QtCore.Qt.DashLine)))
        lab = pg.TextItem('반경 %d m' % rng, color=(40, 40, 40), anchor=(0, 1)); lab.setPos(rng * 0.72, rng * 0.72)
        lab.setFont(QtGui.QFont(FONT, 9)); self.add(lab)
        ego = np.array([[0, 2.4], [1.0, -2.4], [-1.0, -2.4], [0, 2.4]])
        self.add(pg.PlotCurveItem(ego[:, 0], ego[:, 1], pen=pg.mkPen((20, 20, 20), width=2), fillLevel=None))

    def draw_box(self, b, color, width=2.0, dash=False, text=None):
        c = corners_batch(np.array([[b[0], b[1], b[3], b[4], b[6]]]))[0]
        c = np.vstack([c, c[:1]]); c = np.stack([-c[:, 1], c[:, 0]], 1)
        pen = pg.mkPen(color, width=width, style=QtCore.Qt.DashLine if dash else QtCore.Qt.SolidLine)
        self.add(pg.PlotCurveItem(c[:, 0], c[:, 1], pen=pen))
        f = (c[0] + c[3]) / 2                         # heading tick (front edge)
        self.add(pg.PlotCurveItem([-b[1], f[0]], [b[0], f[1]], pen=pg.mkPen(color, width=width * 0.7)))
        if text:
            t = pg.TextItem(text, color=color, anchor=(0, 1)); t.setFont(QtGui.QFont(FONT, 8, QtGui.QFont.Bold))
            t.setPos(c[:, 0].max(), c[:, 1].max()); self.add(t)


class Main(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('3차원 LiDAR 차종 인식 시연 — PV-RCNN++ (소형 · 대형 · 이륜)')
        avail = QtWidgets.QApplication.primaryScreen().availableGeometry()
        self.resize(min(1680, avail.width()), min(980, avail.height() - 40))
        self.segs = {}; self.seg = None; self.idx = 0; self.worker = None
        self.timer = QtCore.QTimer(self); self.timer.timeout.connect(self.next_frame)
        self.build_ui(); self.load_ranges()

    # ---------- UI ----------
    def build_ui(self):
        w = QtWidgets.QWidget(); self.setCentralWidget(w)
        v = QtWidgets.QVBoxLayout(w); v.setContentsMargins(8, 8, 8, 4)
        bar = QtWidgets.QHBoxLayout(); v.addLayout(bar)
        self.cb_range = QtWidgets.QComboBox(); self.cb_seg = QtWidgets.QComboBox(); self.cb_seg.setMinimumWidth(330)
        self.btn_prev = QtWidgets.QPushButton('◀'); self.btn_play = QtWidgets.QPushButton('▶ 재생'); self.btn_next = QtWidgets.QPushButton('▶')
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.lbl_frame = QtWidgets.QLabel('')
        self.sp_score = QtWidgets.QDoubleSpinBox(); self.sp_score.setRange(0.0, 0.99); self.sp_score.setSingleStep(0.05); self.sp_score.setValue(0.3)
        self.cb_mode = QtWidgets.QComboBox(); self.cb_mode.addItems(['저장된 추론 결과', '실시간 추론 (GPU)'])
        self.cb_color = QtWidgets.QComboBox(); self.cb_color.addItems(['클래스별 색', '판정별 색 (TP/FP/FN)'])
        self.chk_gt = QtWidgets.QCheckBox('정답(GT) 표시'); self.chk_gt.setChecked(True)
        for wd in (QtWidgets.QLabel('거리 폴더'), self.cb_range, QtWidgets.QLabel('세그먼트'), self.cb_seg,
                   self.btn_prev, self.btn_play, self.btn_next, self.slider, self.lbl_frame,
                   QtWidgets.QLabel('표시 점수 ≥'), self.sp_score, self.cb_mode, self.cb_color, self.chk_gt):
            bar.addWidget(wd)
        bar.setStretchFactor(self.slider, 1)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal); v.addWidget(split, 1)
        left = QtWidgets.QWidget(); lv = QtWidgets.QVBoxLayout(left); lv.setContentsMargins(0, 0, 0, 0)
        self.bev = BevView(); lv.addWidget(self.bev, 1)
        leg = QtWidgets.QLabel(); leg.setTextFormat(QtCore.Qt.RichText); leg.setWordWrap(True)
        leg.setText('<span style="color:#0062cc">■ 소형</span> &nbsp; <span style="color:#d66400">■ 대형</span> &nbsp; '
                    '<span style="color:#8e24c4">■ 이륜</span> &nbsp;│&nbsp; 실선 = 검출 결과 &nbsp; 점선 = 정답(GT) &nbsp;│&nbsp; '
                    '판정 색: <span style="color:#008a3e">맞음</span> · <span style="color:#d62020">오검출</span> · '
                    '<span style="color:#b07800">놓침</span> &nbsp;│&nbsp; 점 진하기 = 높이 &nbsp;│&nbsp; 회색 점선 = 점 부족(채점 제외)')
        lv.addWidget(leg); split.addWidget(left)
        right = QtWidgets.QWidget(); rv = QtWidgets.QVBoxLayout(right); rv.setContentsMargins(4, 0, 0, 0); split.addWidget(right)
        split.setStretchFactor(0, 11); split.setStretchFactor(1, 9)

        rv.addWidget(QtWidgets.QLabel('카메라 5대 (참고용, 검출은 LiDAR만 사용)'))
        camw = QtWidgets.QWidget(); camw.setMinimumHeight(300); camw.setStyleSheet('background:%s' % UI['cam_bg'])
        grid = QtWidgets.QGridLayout(camw); grid.setContentsMargins(0, 0, 0, 0); grid.setSpacing(2)
        # Layout follows the physical mounting: front row = 전방 좌측 · 전방 · 전방 우측, lower row = 측면 좌측 · 측면 우측
        self.cams = {}
        for cn, (r, c) in {'2': (0, 0), '1': (0, 1), '3': (0, 2), '4': (1, 0), '5': (1, 2)}.items():
            self.cams[cn] = CamView('%s (%s)' % (CAMS[cn], cn)); grid.addWidget(self.cams[cn], r, c)
        for i in range(3): grid.setColumnStretch(i, 1)
        for i in range(2): grid.setRowStretch(i, 1)
        rv.addWidget(camw, 6)

        self.lbl_stat = QtWidgets.QLabel(); self.lbl_stat.setTextFormat(QtCore.Qt.RichText); self.lbl_stat.setWordWrap(True)
        # long frame ids must wrap, otherwise this label forces the window wider than the screen and the cameras get cut off
        self.lbl_stat.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred); rv.addWidget(self.lbl_stat)
        self.tbl = QtWidgets.QTableWidget(0, 7)
        self.tbl.setHorizontalHeaderLabels(['클래스', '점수', '거리(m)', '길이×너비×높이(m)', 'IoU', '판정', ''])
        self.tbl.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.tbl.verticalHeader().setVisible(False); self.tbl.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.tbl.setColumnHidden(6, True); rv.addWidget(self.tbl, 2)

        res = QtWidgets.QHBoxLayout(); rv.addLayout(res)
        self.box_seg = QtWidgets.QLabel(); self.box_off = QtWidgets.QLabel()
        for b in (self.box_seg, self.box_off):
            b.setTextFormat(QtCore.Qt.RichText); b.setAlignment(QtCore.Qt.AlignTop)
            b.setStyleSheet('QLabel{background:%s;border:1px solid %s;border-radius:6px;padding:8px}' % (UI['panel'], UI['border']))
            res.addWidget(b, 1)
        self.btn_seg_live = QtWidgets.QPushButton('이 세그먼트 전체 실시간 추론 → AP 계산')
        rv.addWidget(self.btn_seg_live)
        self.status = self.statusBar()

        self.cb_range.currentIndexChanged.connect(self.on_range)
        self.cb_seg.currentIndexChanged.connect(self.on_seg)
        self.slider.valueChanged.connect(self.on_slider)
        self.btn_prev.clicked.connect(lambda: self.step(-1)); self.btn_next.clicked.connect(lambda: self.step(1))
        self.btn_play.clicked.connect(self.toggle_play)
        for s in (self.sp_score.valueChanged, self.cb_color.currentIndexChanged, self.chk_gt.stateChanged):
            s.connect(self.redraw)
        self.cb_mode.currentIndexChanged.connect(self.on_mode)
        self.btn_seg_live.clicked.connect(self.run_segment_live)
        QtWidgets.QShortcut(QtGui.QKeySequence('Right'), self, lambda: self.step(1))
        QtWidgets.QShortcut(QtGui.QKeySequence('Left'), self, lambda: self.step(-1))
        QtWidgets.QShortcut(QtGui.QKeySequence('Space'), self, self.toggle_play)

    # ---------- data ----------
    def load_ranges(self):
        rs = sorted([d for d in os.listdir(DATA) if d.endswith('m') and os.path.isdir(os.path.join(DATA, d))], key=lambda d: int(d[:-1]))
        self.cb_range.addItems(rs)

    def on_range(self):
        r = self.cb_range.currentText(); rng = int(r[:-1])
        self.cb_seg.blockSignals(True); self.cb_seg.clear()
        for s in sorted(os.listdir(os.path.join(DATA, r))):
            key = (r, s)
            if key not in self.segs: self.segs[key] = Segment(os.path.join(DATA, r, s), rng)
            self.cb_seg.addItem('%s  (%d프레임)' % (s, len(self.segs[key].frames)), key)
        self.cb_seg.blockSignals(False); self.on_seg()

    def on_seg(self):
        key = self.cb_seg.currentData()
        if key is None: return
        self.seg = self.segs[key]; self.idx = 0
        self.slider.blockSignals(True); self.slider.setRange(0, len(self.seg.frames) - 1); self.slider.setValue(0); self.slider.blockSignals(False)
        self.update_official(); self.redraw()

    def live(self):
        return self.cb_mode.currentIndex() == 1

    def on_mode(self):
        if self.live() and not self.gpu_ok():
            self.cb_mode.blockSignals(True); self.cb_mode.setCurrentIndex(0); self.cb_mode.blockSignals(False); return
        self.redraw()

    def gpu_ok(self):
        try:
            used = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                                               encoding='utf-8', creationflags=0x08000000).split('\n')[0])
        except Exception:
            QtWidgets.QMessageBox.warning(self, 'GPU', 'GPU 상태를 확인할 수 없습니다 (nvidia-smi).'); return False
        if used > 2500 and InferWorker.det is None:
            r = QtWidgets.QMessageBox.question(
                self, 'GPU 사용 중', 'GPU 메모리를 이미 %d MB 사용 중입니다(학습 등 다른 작업).\n'
                '실시간 추론을 하면 그 작업이 느려지거나 메모리 부족으로 멈출 수 있습니다.\n계속할까요?' % used)
            return r == QtWidgets.QMessageBox.Yes
        return True

    # ---------- navigation ----------
    def on_slider(self, v):
        self.idx = v; self.redraw()

    def step(self, d):
        if not self.seg: return
        self.slider.setValue((self.idx + d) % len(self.seg.frames))

    def next_frame(self):
        self.step(1)

    def toggle_play(self):
        if self.timer.isActive():
            self.timer.stop(); self.btn_play.setText('▶ 재생')
        else:
            self.timer.start(700); self.btn_play.setText('■ 정지')

    # ---------- live inference ----------
    def start_worker(self, fids):
        if self.worker and self.worker.isRunning(): return
        self.worker = InferWorker(self.seg, fids, self)
        self.worker.status.connect(self.status.showMessage)
        self.worker.done_frame.connect(self.on_live_frame)
        self.worker.failed.connect(lambda m: (QtWidgets.QMessageBox.critical(self, '실시간 추론 실패', m),
                                              self.cb_mode.setCurrentIndex(0)))
        self.worker.start()

    def on_live_frame(self, fid, ms):
        n = sum(f in self.seg.live for f in self.seg.frames)
        self.status.showMessage('실시간 추론 완료: %s  (%.0f ms, GPU 순수 추론)  [%d/%d]' % (fid, ms, n, len(self.seg.frames)))
        if fid == self.seg.frames[self.idx]: self.redraw()
        else: self.update_segment_box()

    def run_segment_live(self):
        if not self.seg: return
        if not self.gpu_ok(): return
        self.cb_mode.blockSignals(True); self.cb_mode.setCurrentIndex(1); self.cb_mode.blockSignals(False)
        self.start_worker([f for f in self.seg.frames if f not in self.seg.live])

    # ---------- drawing ----------
    def redraw(self):
        if not self.seg: return
        seg, fid, rng = self.seg, self.seg.frames[self.idx], self.seg.rng
        self.lbl_frame.setText(' %d / %d ' % (self.idx + 1, len(seg.frames)))
        pts = np.load(os.path.join(seg.path, 'frames', fid + '.npz'))['points']
        G, gc, gl = seg.gt(fid)
        p = seg.pred(fid, self.live())
        if p is None and self.live():
            self.start_worker([fid]); P, pn, ps = np.zeros((0, 7)), np.array([]), np.array([])
        else:
            P, pn, ps = p
        m = match_frame(G, gc, gl, P, pn, ps, rng)
        thr = self.sp_score.value(); by_state = self.cb_color.currentIndex() == 1

        self.bev.clear_items(); self.bev.draw_points(pts, rng); self.bev.draw_ring(rng)
        if self.chk_gt.isChecked():
            for j in range(len(G)):
                st = m['g_stat'][j]
                if st == 'OUT': continue
                col = SCOL['FN'] if (by_state and st == 'FN') else (30, 30, 30, 200)
                if st == 'IGN': col = (150, 150, 150, 180)
                self.bev.draw_box(G[j], col, 2.6 if (by_state and st == 'FN') else 1.4, dash=True,
                                  text='놓침' if (by_state and st == 'FN') else None)
        shown = []
        for i in np.argsort(-ps):
            if ps[i] < thr or m['p_stat'][i] == 'OUT': continue
            st = m['p_stat'][i]
            col = SCOL[st] if by_state else CCOL[pn[i]]
            self.bev.draw_box(P[i], col, 2.2, text=('%s %.2f' % (KOR[pn[i]], ps[i])) if pn[i] != 'Vehicle' else None)
            shown.append(i)
        self.fill_table(P, pn, ps, m, shown)
        self.update_segment_box()
        self.draw_camera(fid, G, gc, m, P, pn, ps, shown, by_state)

        n_gt = {c: int(((gc == ci) & (m['g_stat'] != 'OUT') & (m['g_stat'] != 'IGN')).sum()) for ci, c in enumerate(CLASSES)}
        tp = sum(m['p_stat'][i] == 'TP' for i in shown); fp = sum(m['p_stat'][i] == 'FP' for i in shown)
        fn = int((m['g_stat'] == 'FN').sum()) + sum(1 for i in range(len(P)) if m['p_stat'][i] == 'TP' and ps[i] < thr)
        src = '실시간 추론 %.0f ms' % seg.live[fid]['ms'] if (self.live() and fid in seg.live) else ('실시간 추론 대기' if self.live() else '저장된 추론 결과')
        self.lbl_stat.setText(
            '<span style="font-size:11pt"><b>%s</b> · 반경 %d m 안 정답: 소형 %d · 대형 %d · 이륜 %d &nbsp;|&nbsp; '
            '표시(점수 ≥ %.2f): <span style="color:#008a3e">맞음 %d</span> · <span style="color:#d62020">오검출 %d</span> · '
            '<span style="color:#b07800">놓침 %d</span> &nbsp;|&nbsp; %s</span>'
            % (fid, rng, n_gt['Vehicle'], n_gt['Large_Vehicle'], n_gt['Cyclist'], thr, tp, fp, fn, src))

    def fill_table(self, P, pn, ps, m, shown):
        KS = {'TP': '맞음', 'FP': '오검출', 'IGN': '무시(점 부족)'}
        self.tbl.setRowCount(len(shown))
        for r, i in enumerate(shown):
            b = P[i]; st = m['p_stat'][i]
            vals = [KOR[pn[i]], '%.3f' % ps[i], '%.1f' % np.hypot(b[0], b[1]), '%.2f × %.2f × %.2f' % (b[3], b[4], b[5]),
                    '%.2f' % m['p_iou'][i], KS.get(st, st)]
            for c, t in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(t); it.setTextAlignment(QtCore.Qt.AlignCenter)
                if c == 0: it.setForeground(QtGui.QColor(*CCOL[pn[i]]))
                if c == 5: it.setForeground(QtGui.QColor(*SCOL.get(st, (90, 90, 90))))
                self.tbl.setItem(r, c, it)

    def draw_camera(self, fid, G, gc, m, P, pn, ps, shown, by_state):
        for cn, lb in self.cams.items():
            self.draw_one_camera(cn, lb, fid, G, m, P, pn, shown, by_state)

    def draw_one_camera(self, cn, lb, fid, G, m, P, pn, shown, by_state):
        fp = os.path.join(self.seg.path, 'cam', '%s_%s.jpg' % (fid, cn))
        img = cv2.imread(fp)
        if img is None:
            lb.set_message('이미지 없음'); return
        rows = np.where(img.max(axis=(1, 2)) > 20)[0]          # side cams are stored with black padding on top
        top = int(rows[0]) if len(rows) else 0
        cal = self.seg.calib.get(fid, {}).get(cn)
        if cal:
            K = np.array(cal['K']); l2c = np.linalg.inv(np.array(cal['c2l']))

            def proj(b, col, th):
                c3 = box_corners3d(b); h = np.c_[c3, np.ones(8)] @ l2c.T
                if (h[:, 2] < 0.5).any(): return
                uv = (h[:, :3] @ K.T); uv = uv[:, :2] / uv[:, 2:3]
                if (uv[:, 0] < -200).all() or (uv[:, 0] > img.shape[1] + 200).all(): return
                for a, bb in EDGES:
                    cv2.line(img, tuple(int(v) for v in uv[a]), tuple(int(v) for v in uv[bb]), col[::-1], th, cv2.LINE_AA)
            if self.chk_gt.isChecked():
                for j in range(len(G)):
                    if m['g_stat'][j] == 'FN' and by_state: proj(G[j], SCOL_CAM['FN'], 1)
            for i in shown:
                proj(P[i], SCOL_CAM[m['p_stat'][i]] if by_state else CCOL_CAM[pn[i]], 2)
        img = np.ascontiguousarray(img[top:])
        h, w = img.shape[:2]
        q = QtGui.QImage(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()
        lb.set_image(q)

    def update_segment_box(self):
        if not self.seg: return
        # Recomputed on every frame change: this frame / frames 1..k so far / whole segment
        seg, live, k = self.seg, self.live(), self.idx + 1
        cur, _ = seg.ap(live, seg.frames[self.idx:k])
        cum, n_cum = seg.ap(live, seg.frames[:k])
        full, n_full = seg.ap(live)
        head = ('<b>이 세그먼트 성능</b> (%s) · <b style="color:#0b57b0">%d / %d 프레임</b><br>'
                '<span style="color:#4a5562">반경 %d m · IoU 0.7 · Waymo LEVEL_1 · 박스 보정 없음</span><br>') % (
            '실시간 추론' if live else '저장된 추론 결과', k, len(seg.frames), seg.rng)
        if cum is None:
            self.box_seg.setText(head + '<br>실시간 추론 결과가 나오면 계산됩니다.'); return

        def ap(res, c):
            return '%.1f' % res[c][0] if (res and res[c][0] is not None) else '–'

        def mean(res):
            have = [res[c][0] for c in CLASSES if res[c][0] is not None] if res else []
            return '%.1f' % np.mean(have) if have else '–'

        rows = ''.join('<tr><td>%s</td><td align="right">%s</td><td align="right"><b style="color:#0b57b0">%s</b></td>'
                       '<td align="right">%s</td><td align="right" style="color:#4a5562">%d</td></tr>'
                       % (KOR[c], ap(cur, c), ap(cum, c), ap(full, c), cum[c][1]) for c in CLASSES)
        full_lbl = '전체' if n_full == len(seg.frames) else '전체(%d개 추론됨)' % n_full
        self.box_seg.setText(
            head + '<table width="100%%" cellspacing="3"><tr style="color:#4a5562"><td>클래스</td><td align="right">이 프레임</td>'
            '<td align="right">누적 1–%d</td><td align="right">%s</td><td align="right">정답 수(누적)</td></tr>%s'
            '<tr><td><b>mAP</b></td><td align="right"><b>%s</b></td><td align="right"><b style="color:#0b57b0">%s</b></td>'
            '<td align="right"><b>%s</b></td><td></td></tr></table>'
            '<span style="color:#4a5562;font-size:8pt">AP 값 · 정답이 있는 클래스만 평균 · 프레임을 넘길 때마다 다시 계산</span>'
            % (k, full_lbl, rows, mean(cur), mean(cum), mean(full)))

    def update_official(self):
        rng = self.seg.rng; raw, cum = OFFICIAL.get(rng, OFFICIAL[20])
        rows = ''.join('<tr><td>%s</td><td align="right">%.1f</td><td align="right">%.1f</td></tr>' % (n, a, b)
                       for n, a, b in zip(['소형', '대형', '이륜'], raw[:3], cum[:3]))
        self.box_off.setText(
            '<b>시험셋 전체 결과 (보고서)</b><br><span style="color:#4a5562">1,298프레임 · 반경 %d m · IoU 0.7 · LEVEL_1 · PV-RCNN++ best5</span>'
            '<table width="100%%" cellspacing="4"><tr style="color:#4a5562"><td></td><td align="right">보정 없음</td><td align="right">11방향 최적화</td></tr>'
            '%s<tr><td><b>mAP</b></td><td align="right"><b>%.1f</b></td><td align="right"><b style="color:#0b57b0">%.1f</b></td></tr></table>'
            % (rng, rows, raw[3], cum[3]))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.seg: QtCore.QTimer.singleShot(0, self.redraw)


def apply_theme(app):
    """Gray light theme with dark text (also used by tools/record_demo.py)."""
    app.setStyle('Fusion'); app.setFont(QtGui.QFont(FONT, 10))
    pal = QtGui.QPalette(); P = QtGui.QPalette
    for role, c in [(P.Window, UI['window']), (P.WindowText, UI['text']), (P.Base, UI['panel']), (P.AlternateBase, UI['alt']),
                    (P.Text, UI['text']), (P.Button, UI['button']), (P.ButtonText, UI['text']), (P.ToolTipBase, UI['panel']),
                    (P.ToolTipText, UI['text']), (P.Highlight, UI['hl']), (P.HighlightedText, '#ffffff'),
                    (P.PlaceholderText, UI['sub'])]:
        pal.setColor(role, QtGui.QColor(c))
    for role in (P.WindowText, P.Text, P.ButtonText):
        pal.setColor(P.Disabled, role, QtGui.QColor('#7d858f'))
    app.setPalette(pal)
    app.setStyleSheet('QHeaderView::section{background:%s;color:%s;border:0;border-right:1px solid %s;padding:4px;font-weight:bold}'
                      'QTableWidget{gridline-color:%s}' % (UI['button'], UI['text'], UI['border'], UI['border']))


def data_problem():
    """Message to show when data/ is missing or empty, else None.

    The Waymo Open Dataset samples are not redistributed in this repository, so a fresh clone has
    no data/ folder and os.listdir(DATA) would raise FileNotFoundError before the window appears.
    """
    layout = ('  %s\\<10m|20m|30m>\\<segment>\\\n'
              '      frames\\*.npz   cam\\*_<1..5>.jpg   calib.json   labels.json   pred_pvpp_best5.pkl'
              % DATA)
    tail = '\n\n구조와 준비 방법은 README.md의 "data/ 준비" 항목을 보십시오.'
    if not os.path.isdir(DATA):
        return ('데이터 폴더(data/)가 없습니다.\n\n'
                'Waymo Open Dataset 샘플은 라이선스상 이 저장소에 함께 배포하지 않습니다.\n'
                '아래 구조로 직접 넣어 주십시오.\n\n' + layout + tail)
    if not [d for d in os.listdir(DATA) if d.endswith('m') and os.path.isdir(os.path.join(DATA, d))]:
        return ('data/ 폴더에 거리별 하위 폴더가 없습니다.\n\n'
                '10m, 20m, 30m 중 하나 이상이 있어야 합니다.\n\n' + layout + tail)
    return None


def main():
    app = QtWidgets.QApplication(sys.argv)
    apply_theme(app)
    problem = data_problem()
    if problem:
        QtWidgets.QMessageBox.critical(None, '데이터를 찾을 수 없습니다', problem)
        return
    w = Main(); w.show()
    if len(sys.argv) > 1 and sys.argv[1] == '--shot':     # automated screenshot: --shot <range> <seg_idx> <frame> <out.png> [state]
        rng, si, fr, out = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
        def go():
            w.cb_range.setCurrentText(rng); w.cb_seg.setCurrentIndex(si); w.slider.setValue(fr)
            if len(sys.argv) > 6: w.cb_color.setCurrentIndex(1)
            QtCore.QTimer.singleShot(800, lambda: (w.grab().save(out), app.quit()))
        QtCore.QTimer.singleShot(500, go)
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
