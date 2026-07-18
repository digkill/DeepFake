"""
Face enhancer — реставрация/апскейл лица после подмены.

Поддерживает ONNX-модели GFPGAN (GFPGANv1.4.onnx), GPEN и CodeFormer:
все они принимают выровненное лицо 512x512 RGB и возвращают улучшенное.
Именно этот шаг даёт наибольший прирост визуального качества face-swap.

Логика:
  1. выравниваем лицо по 5 точкам (arcface-шаблон, масштабированный до 512);
  2. прогоняем через ONNX-энхансер;
  3. вклеиваем обратно в кадр с мягкой маской и обратной аффинной трансформацией.
"""

import cv2
import numpy as np
import onnxruntime as ort
from insightface.utils import face_align


class FaceEnhancer:
    def __init__(self, model_path, providers, blend=0.8):
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        ishape = self.session.get_inputs()[0].shape
        # ожидаем NCHW, side обычно 512
        self.size = int(ishape[-1]) if isinstance(ishape[-1], int) else 512
        self.blend = float(blend)
        self.output_names = [o.name for o in self.session.get_outputs()]

    def _preprocess(self, aligned_bgr):
        img = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5                       # -> [-1, 1]
        img = np.transpose(img, (2, 0, 1))[None]      # NCHW
        return img.astype(np.float32)

    def _postprocess(self, out):
        img = out[0]
        if img.ndim == 4:
            img = img[0]
        img = np.clip((img * 0.5 + 0.5), 0, 1)        # -> [0, 1]
        img = np.transpose(img, (1, 2, 0))            # HWC
        img = (img[:, :, ::-1] * 255.0).astype(np.uint8)  # RGB -> BGR
        return img

    def enhance(self, frame, face):
        """Улучшает лицо `face` в кадре `frame` (BGR). Возвращает новый кадр."""
        # aligned 512x512 + матрица M (2x3), приводящая исходник к aligned
        aligned, M = face_align.norm_crop2(frame, face.kps, self.size)

        inp = self._preprocess(aligned)
        try:
            out = self.session.run(self.output_names, {self.input_name: inp})
        except Exception:
            # некоторые модели (CodeFormer) требуют доп.вход weight — пробуем
            extra = {self.input_name: inp}
            for i in self.session.get_inputs()[1:]:
                extra[i.name] = np.array([0.7], dtype=np.float32)
            out = self.session.run(self.output_names, extra)

        enhanced = self._postprocess(out)

        # обратная трансформация: aligned -> координаты кадра
        IM = cv2.invertAffineTransform(M)
        h, w = frame.shape[:2]
        warped = cv2.warpAffine(enhanced, IM, (w, h), borderValue=0)

        # мягкая маска по границам aligned-квадрата
        mask = np.full((self.size, self.size), 255, dtype=np.uint8)
        mask = cv2.warpAffine(mask, IM, (w, h), borderValue=0)
        mask = cv2.erode(mask, np.ones((7, 7), np.uint8), iterations=2)
        mask = cv2.GaussianBlur(mask, (0, 0), 6)
        alpha = (mask.astype(np.float32) / 255.0)[:, :, None] * self.blend

        out_frame = (warped.astype(np.float32) * alpha
                     + frame.astype(np.float32) * (1 - alpha))
        return out_frame.astype(np.uint8)
