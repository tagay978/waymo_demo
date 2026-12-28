# -*- coding: utf-8 -*-
"""Record a demo video of the app in LIVE (GPU) inference mode over every segment of one range folder.

    gpu_env\\Scripts\\python.exe tools\\record_demo.py [range=20m] [out=video\\demo_live_20m.mp4] [sec_per_frame=0.8] [max_frames]

Drives the real demo_app window (rendered off-screen at 1920x1080): for each segment, each frame is inferred live on
the GPU, shown in the app, and the window is grabbed into an H.264 MP4 via ffmpeg. Title card per segment, and the
segment's final AP box is held for a few seconds at the end of each segment.
"""
import os, sys, time, shutil, subprocess

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE); sys.path.insert(0, HERE)
import demo_app as A                                   # imports torch first + fixes Qt plugin path
from PyQt5 import QtCore, QtGui, QtWidgets
import numpy as np

RANGE = sys.argv[1] if len(sys.argv) > 1 else '20m'
OUT = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else os.path.join('video', 'demo_live_%s.mp4' % RANGE))
SEC = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8
MAXF = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
FPS, W, H = 30, 1920, 1080


def find_ffmpeg():
    for p in (shutil.which('ffmpeg'), r'C:\ffmpeg\bin\ffmpeg.exe'):
        if p and os.path.isfile(p): return p
    raise SystemExit('ffmpeg not found (PATH or C:\\ffmpeg\\bin)')


def setup_app():
    app = QtWidgets.QApplication(sys.argv)
    A.apply_theme(app)
    return app


def to_frame(img):
    """QImage/QPixmap -> exact WxH RGB bytes (letterboxed)."""
    if isinstance(img, QtGui.QPixmap): img = img.toImage()
    img = img.scaled(W, H, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
    canvas = QtGui.QImage(W, H, QtGui.QImage.Format_RGB888); canvas.fill(QtGui.QColor(A.UI['window']))
    p = QtGui.QPainter(canvas); p.drawImage((W - img.width()) // 2, (H - img.height()) // 2, img); p.end()
    ptr = canvas.constBits(); ptr.setsize(canvas.byteCount())
    a = np.frombuffer(ptr, np.uint8).reshape(H, canvas.bytesPerLine())[:, :W * 3]
    return np.ascontiguousarray(a).tobytes()


def card(lines):
    """Dark title card; lines = [(text, pt, color, bold)]."""
    img = QtGui.QImage(W, H, QtGui.QImage.Format_RGB888); img.fill(QtGui.QColor(A.UI['window']))
    p = QtGui.QPainter(img); p.setRenderHint(QtGui.QPainter.TextAntialiasing)
    total = sum(pt * 2.0 for _, pt, _, _ in lines); y = (H - total) / 2
    for text, pt, color, bold in lines:
        f = QtGui.QFont(A.FONT); f.setPixelSize(int(pt * 1.4)); f.setBold(bold); p.setFont(f); p.setPen(QtGui.QColor(color))
        p.drawText(QtCore.QRectF(0, y, W, pt * 2.0), QtCore.Qt.AlignCenter, text); y += pt * 2.0
    p.end(); return img


def main():
    app = setup_app()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    ff =subprocess.Popen([find_ffmpeg(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H),
                           '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p',
                           '-movflags', '+faststart', OUT], stdin=subprocess.PIPE)

    def emit(img, sec):
        b = to_frame(img)
        for _ in range(max(1, round(sec * FPS))): ff.stdin.write(b)

    w = A.Main()
    w.start_worker = lambda fids: None                     # the recorder runs inference itself (no racing background worker)
    w.setAttribute(QtCore.Qt.WA_DontShowOnScreen); w.resize(W, H); w.show()
    w.cb_range.setCurrentText(RANGE)
    w.cb_mode.blockSignals(True); w.cb_mode.setCurrentIndex(1); w.cb_mode.blockSignals(False)   # live mode, skip GPU dialog
    pump = lambda: [app.processEvents() for _ in range(3)]
    pump()

    print('loading model ...', flush=True)
    from live_infer import LiveDetector
    det = A.InferWorker.det = LiveDetector()
    seg0 = w.segs[w.cb_seg.itemData(0)]
    G, gc, _ = seg0.gt(seg0.frames[0]); det.infer(os.path.join(seg0.path, 'frames', seg0.frames[0] + '.npz'), G, gc)  # CUDA warm-up
    gpu = det.torch.cuda.get_device_name(0)

    nseg = w.cb_seg.count()
    total = sum(min(len(w.segs[w.cb_seg.itemData(i)].frames), MAXF) for i in range(nseg))
    emit(card([('3차원 LiDAR 차종 인식 — 실시간 추론 시연', 34, A.UI['text'], True),
               ('PV-RCNN++ (best5) · 소형 · 대형 · 이륜', 20, A.UI['accent'], False),
               ('반경 %s · 세그먼트 %d개 · %d프레임 · GPU %s' % (RANGE, nseg, total, gpu), 16, A.UI['sub'], False)]), 3.0)

    t_all = []
    for si in range(nseg):
        w.cb_seg.setCurrentIndex(si); pump()
        seg = w.seg; frames = seg.frames[:MAXF]
        emit(card([('세그먼트 %d / %d' % (si + 1, nseg), 30, A.UI['accent'], True),
                   (seg.name, 18, A.UI['text'], False),
                   ('%d프레임 · 반경 %d m · 프레임마다 GPU에서 실시간 추론' % (len(frames), seg.rng), 15, A.UI['sub'], False)]), 1.8)
        for i, fid in enumerate(frames):
            G, gc, _ = seg.gt(fid)
            b, s, n, ms = det.infer(os.path.join(seg.path, 'frames', fid + '.npz'), G, gc)
            seg.live[fid] = {'frame_id': fid, 'boxes_lidar': b, 'score': s, 'name': n, 'ms': ms}; t_all.append(ms)
            w.slider.setValue(i)
            if i == 0: w.redraw()                           # slider already at 0 -> no valueChanged
            w.status.showMessage('실시간 추론 완료: %s  (%.0f ms, GPU 순수 추론)  [%d/%d]' % (fid, ms, i + 1, len(frames)))
            pump()
            emit(w.grab(), SEC)
            print('seg %d/%d frame %d/%d  %.0f ms' % (si + 1, nseg, i + 1, len(frames), ms), flush=True)
        emit(w.grab(), 3.5)                                 # hold final cumulative AP for this segment

    emit(card([('시연 완료', 34, A.UI['text'], True),
               ('%d개 세그먼트 · %d프레임 실시간 추론' % (nseg, len(t_all)), 20, A.UI['accent'], False),
               ('평균 추론 시간 %.0f ms / 프레임 (GPU 순수 추론)' % np.mean(t_all), 16, A.UI['sub'], False)]), 3.0)
    ff.stdin.close(); ff.wait()
    print('saved', OUT, 'ffmpeg exit', ff.returncode)


if __name__ == '__main__':
    main()
