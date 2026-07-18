#!/usr/bin/env python3
"""
Realtime face swap с веб-камеры по загруженным фотографиям.

Ядро подмены: InsightFace (детектор buffalo_l + модель inswapper_128.onnx).
Опционально: DeepFace — чтобы для каждого лица в кадре автоматически
подбирать наиболее похожее исходное фото.

Управление в окне:
    q / ESC — выход
    n       — следующее исходное лицо (в режиме single)
    m       — переключить режим подбора: single / match (DeepFace)
    s       — сохранить текущий кадр в снимок
    space   — вкл/выкл подмену
"""

import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np

# Windows: onnxruntime-gpu ищет cuDNN/cuBLAS DLL через PATH — добавляем
# каталоги из pip-пакетов nvidia-* до первого импорта onnxruntime.
if sys.platform == "win32":
    _sp = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       ".venv", "Lib", "site-packages", "nvidia")
    if os.path.isdir(_sp):
        for _d in os.listdir(_sp):
            _bin = os.path.join(_sp, _d, "bin")
            if os.path.isdir(_bin):
                os.add_dll_directory(_bin)
                os.environ["PATH"] = _bin + os.pathsep + os.environ.get("PATH", "")

# insightface шумит в stderr при старте — оставляем как есть, это не ошибки.
import insightface
from insightface.app import FaceAnalysis


_HERE = os.path.dirname(os.path.abspath(__file__))
_LOCAL_SWAPPER = os.path.join(_HERE, "models", "inswapper_128.onnx")
_HOME_SWAPPER = os.path.join(
    os.path.expanduser("~"), ".insightface", "models", "inswapper_128.onnx"
)
# Приоритет: models/ рядом со скриптом, иначе стандартный путь insightface.
DEFAULT_SWAPPER = _LOCAL_SWAPPER if os.path.exists(_LOCAL_SWAPPER) else _HOME_SWAPPER


def _accel_providers(mode="auto"):
    """Бэкенд для тяжёлых моделей (свап, энхансер) — тут CoreML РАБОТАЕТ.

        auto   — CUDA -> CoreML -> CPU (лучшее из доступного).
        cpu    — только CPU.
        cuda   — CUDA (NVIDIA), откат на CPU.
        coreml — CoreML (Apple GPU), откат на CPU.
    """
    import onnxruntime as ort
    a = ort.get_available_providers()

    if mode == "cpu":
        return ["CPUExecutionProvider"]
    if mode == "cuda":
        return [p for p in ["CUDAExecutionProvider", "CPUExecutionProvider"] if p in a] \
            or ["CPUExecutionProvider"]
    if mode == "coreml":
        return [p for p in ["CoreMLExecutionProvider", "CPUExecutionProvider"] if p in a] \
            or ["CPUExecutionProvider"]
    # auto
    for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider"):
        if p in a:
            return [p, "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _detector_providers(mode="auto"):
    """Бэкенд для детектора SCRFD. CoreML тут ПАДАЕТ (ошибка 'different ranks'),
    поэтому используем CUDA если есть, иначе CPU — CoreML исключаем всегда."""
    import onnxruntime as ort
    a = ort.get_available_providers()
    if mode == "cuda" and "CUDAExecutionProvider" in a:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if "CUDAExecutionProvider" in a and mode in ("auto", "cuda"):
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def load_source_faces(app, path):
    """Загружаем лица из файла или папки с фотографиями.

    Возвращает список dict: {"name", "face", "img"}.
    Для каждого фото берём самое крупное (главное) лицо.
    """
    files = []
    if os.path.isdir(path):
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp"):
            files.extend(glob.glob(os.path.join(path, ext)))
            files.extend(glob.glob(os.path.join(path, ext.upper())))
    elif os.path.isfile(path):
        files = [path]
    files = sorted(set(files))

    if not files:
        sys.exit(f"[!] Не найдено фотографий по пути: {path}")

    sources = []
    for f in files:
        img = cv2.imread(f)
        if img is None:
            print(f"[skip] не читается: {f}")
            continue
        faces = app.get(img)
        if not faces:
            print(f"[skip] лицо не найдено: {f}")
            continue
        # самое крупное лицо
        faces.sort(key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]),
                   reverse=True)
        sources.append({
            "name": os.path.basename(f),
            "face": faces[0],
            "img": img,
        })
        print(f"[ok] исходное лицо: {os.path.basename(f)}")

    if not sources:
        sys.exit("[!] Ни на одной фотографии не удалось найти лицо.")
    print(f"[i] Загружено исходных лиц: {len(sources)}")
    return sources


class DeepFaceMatcher:
    """Ленивая обёртка над DeepFace: считает эмбеддинги исходных лиц
    и подбирает ближайшее к целевому вырезанному лицу."""

    def __init__(self, sources, model_name="ArcFace"):
        self.enabled = False
        self.model_name = model_name
        self.sources = sources
        self.embeddings = []
        try:
            from deepface import DeepFace  # noqa
            self._DeepFace = DeepFace
            for s in sources:
                emb = self._embed(s["img"])
                self.embeddings.append(emb)
            self.enabled = all(e is not None for e in self.embeddings)
            if self.enabled:
                print("[i] DeepFace-подбор доступен (режим 'match').")
        except Exception as e:  # noqa
            print(f"[i] DeepFace недоступен, режим 'match' отключён: {e}")

    def _embed(self, bgr_img):
        try:
            rep = self._DeepFace.represent(
                bgr_img[:, :, ::-1],  # DeepFace ждёт RGB
                model_name=self.model_name,
                detector_backend="skip",
                enforce_detection=False,
            )
            vec = np.array(rep[0]["embedding"], dtype=np.float32)
            n = np.linalg.norm(vec)
            return vec / n if n > 0 else vec
        except Exception:
            return None

    def best_source_index(self, target_crop):
        """Возвращает индекс исходного лица, наиболее похожего на target_crop."""
        if not self.enabled:
            return None
        emb = self._embed(target_crop)
        if emb is None:
            return None
        sims = [float(np.dot(emb, se)) if se is not None else -1.0
                for se in self.embeddings]
        return int(np.argmax(sims))


def crop_face(img, face, pad=0.2):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = face.bbox
    bw, bh = x2 - x1, y2 - y1
    x1 = int(max(0, x1 - bw * pad))
    y1 = int(max(0, y1 - bh * pad))
    x2 = int(min(w, x2 + bw * pad))
    y2 = int(min(h, y2 + bh * pad))
    return img[y1:y2, x1:x2]


def draw_hud(frame, text_lines):
    y = 24
    for line in text_lines:
        cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0), 1, cv2.LINE_AA)
        y += 26
    return frame


def main():
    ap = argparse.ArgumentParser(description="Realtime face swap (InsightFace + опц. DeepFace)")
    ap.add_argument("--source", "-s", required=True,
                    help="Файл фото или папка с фотографиями исходных лиц")
    ap.add_argument("--camera", "-c", type=int, default=0, help="Индекс камеры (по умолчанию 0)")
    ap.add_argument("--swapper", default=DEFAULT_SWAPPER,
                    help="Путь к inswapper_128.onnx")
    ap.add_argument("--det-size", type=int, default=640, help="Размер детектора (320/640)")
    ap.add_argument("--width", type=int, default=1280, help="Ширина захвата камеры")
    ap.add_argument("--height", type=int, default=720, help="Высота захвата камеры")
    ap.add_argument("--mode", choices=["single", "match"], default="single",
                    help="single — одно исходное лицо на всех; match — подбор через DeepFace")
    ap.add_argument("--mirror", action="store_true", help="Зеркалить кадр (как в зеркале)")
    ap.add_argument("--enhancer", default=None,
                    help="Путь к ONNX-энхансеру лица (GFPGANv1.4.onnx / gpen / codeformer). "
                         "Сильнее всего поднимает качество, но снижает FPS.")
    ap.add_argument("--enhance-blend", type=float, default=0.8,
                    help="Сила примешивания улучшенного лица 0..1 (по умолчанию 0.8)")
    ap.add_argument("--exec", dest="exec_mode",
                    choices=["auto", "cpu", "cuda", "coreml"], default="auto",
                    help="Бэкенд для свапа/энхансера. auto=CUDA>CoreML>CPU. "
                         "На Mac CoreML ускоряет свап ~в 10 раз (детектор всё равно на CPU).")
    ap.add_argument("--detect-every", type=int, default=2,
                    help="Запускать детектор раз в N кадров (между ними — переиспользуем "
                         "прошлые лица). 1=каждый кадр, 2-3 заметно ускоряет.")
    args = ap.parse_args()

    if not os.path.exists(args.swapper):
        sys.exit(
            f"[!] Не найдена модель подмены: {args.swapper}\n"
            "    Скачайте inswapper_128.onnx и положите по этому пути,\n"
            "    либо укажите --swapper /путь/к/inswapper_128.onnx\n"
            "    (см. README.md, раздел «Модель inswapper»)."
        )

    det_prov = _detector_providers(args.exec_mode)
    acc_prov = _accel_providers(args.exec_mode)
    print(f"[i] Детектор : {det_prov}")
    print(f"[i] Свап/энх.: {acc_prov}  (exec={args.exec_mode})")

    app = FaceAnalysis(name="buffalo_l", providers=det_prov)
    app.prepare(ctx_id=0, det_size=(args.det_size, args.det_size))

    swapper = insightface.model_zoo.get_model(args.swapper, providers=acc_prov)

    enhancer = None
    if args.enhancer:
        if not os.path.exists(args.enhancer):
            sys.exit(f"[!] Не найден энхансер: {args.enhancer}")
        from face_enhancer import FaceEnhancer
        enhancer = FaceEnhancer(args.enhancer, acc_prov, blend=args.enhance_blend)
        print(f"[i] Энхансер подключён: {os.path.basename(args.enhancer)}")

    sources = load_source_faces(app, args.source)
    matcher = DeepFaceMatcher(sources) if args.mode == "match" else DeepFaceMatcher([], )
    mode = args.mode if (args.mode == "single" or matcher.enabled) else "single"

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        sys.exit(f"[!] Не удалось открыть камеру {args.camera}")

    cur_src = 0
    do_swap = True
    do_enhance = enhancer is not None
    win = "Realtime Face Swap  (q=выход, n=след.лицо, m=режим, e=энхансер, space=вкл/выкл, s=снимок)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    fps, t_prev, frames = 0.0, time.time(), 0
    os.makedirs("shots", exist_ok=True)
    detect_every = max(1, args.detect_every)
    last_targets = []
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[!] Кадр не получен, выходим.")
            break
        if args.mirror:
            frame = cv2.flip(frame, 1)

        if do_swap:
            # Детектор тяжёлый — гоняем его раз в N кадров, между ними
            # переиспользуем прошлые лица (положение почти не меняется).
            if frame_idx % detect_every == 0 or not last_targets:
                last_targets = app.get(frame)
            frame_idx += 1
            for tf in last_targets:
                if mode == "match" and matcher.enabled:
                    idx = matcher.best_source_index(crop_face(frame, tf))
                    src_face = sources[idx if idx is not None else cur_src]["face"]
                else:
                    src_face = sources[cur_src]["face"]
                frame = swapper.get(frame, tf, src_face, paste_back=True)
                if do_enhance and enhancer is not None:
                    frame = enhancer.enhance(frame, tf)

        # FPS
        frames += 1
        now = time.time()
        if now - t_prev >= 0.5:
            fps = frames / (now - t_prev)
            frames, t_prev = 0, now

        enh_state = "ON" if do_enhance else ("OFF" if enhancer else "—")
        hud = [
            f"FPS: {fps:4.1f}   swap: {'ON' if do_swap else 'OFF'}   "
            f"mode: {mode}   enhance: {enh_state}",
            f"source[{cur_src + 1}/{len(sources)}]: {sources[cur_src]['name']}",
        ]
        draw_hud(frame, hud)
        cv2.imshow(win, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("n"):
            cur_src = (cur_src + 1) % len(sources)
        elif key == ord(" "):
            do_swap = not do_swap
        elif key == ord("m"):
            if matcher.enabled:
                mode = "match" if mode == "single" else "single"
            else:
                print("[i] Режим 'match' недоступен (DeepFace не загрузился).")
        elif key == ord("e"):
            if enhancer is not None:
                do_enhance = not do_enhance
            else:
                print("[i] Энхансер не подключён (запустите с --enhancer).")
        elif key == ord("s"):
            fn = os.path.join("shots", f"shot_{int(time.time())}.jpg")
            cv2.imwrite(fn, frame)
            print(f"[i] Сохранено: {fn}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
