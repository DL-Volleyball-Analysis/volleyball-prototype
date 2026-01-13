import cv2
import numpy as np
import re
from typing import Generator, List, Tuple


def isint(s):
    p = '[-+]?\d+'
    return True if re.fullmatch(p, s) else False


def initialize_tracker(image, bbox):
    params = cv2.TrackerDaSiamRPN_Params()
    params.model = "DaSiamRPN/dasiamrpn_model.onnx"
    params.kernel_r1 = "DaSiamRPN/dasiamrpn_kernel_r1.onnx"
    params.kernel_cls1 = "DaSiamRPN/dasiamrpn_kernel_cls1.onnx"
    tracker = cv2.TrackerDaSiamRPN_create(params)

    while True:
        try:
            tracker.init(image, bbox)
        except Exception as e:
            print(e)
            continue

        return tracker


def generate_frames(video_file: str) -> Generator[np.ndarray, None, None]:
    '''
    frame_iterator = iter(generate_frames(video_file=SOURCE_VIDEO_PATH))
    frame = next(frame_iterator)
    '''
    video = cv2.VideoCapture(video_file)

    while video.isOpened():
        success, frame = video.read()

        if not success:
            break

        yield frame

    video.release()


def x_y_w_h(prediciton, model_name) -> Tuple:
    """
    - RoboFlow model returns the center of the bbox and its width and height
    - Yolov7/Pytorch model the upper left and the bottom right corners
    """
    if model_name == 'roboflow':
        try:
            x = int(prediciton.json()['predictions'][0]['x'])
            y = int(prediciton.json()['predictions'][0]['y'])
            w = int(prediciton.json()['predictions'][0]['width'])
            h = int(prediciton.json()['predictions'][0]['height'])

            x0, y0 = int(x - w / 2), int(y - h / 2)

            return x0, y0, w, h
        except:
            return (0, 0, 0, 0)

    elif model_name == 'yolov7':
        try:
            x_min, y_min, x_max, y_max, confidence, class_id = prediciton.pred[0].cpu().numpy()[
                0]
            x = int(x_min)
            y = int(y_min)
            w = int(x_max - x_min)
            h = int(y_max - y_min)
            return x, y, w, h
        except:
            return (0, 0, 0, 0)

    elif model_name == 'ultralytics':
        try:
            # prediciton is expected to be a list of Results from ultralytics.YOLO
            boxes = prediciton[0].boxes
            if boxes is None or len(boxes) == 0:
                return (0, 0, 0, 0)
            # take the highest-confidence detection (index 0 is already sorted)
            x1, y1, x2, y2 = boxes.xyxy[0].cpu().numpy().tolist()
            x = int(x1)
            y = int(y1)
            w = int(x2 - x1)
            h = int(y2 - y1)
            return x, y, w, h
        except:
            return (0, 0, 0, 0)


def extract_coord(prediciton: dict) -> Tuple:
    x = int(prediciton.json()['predictions'][0]['x'])
    y = int(prediciton.json()['predictions'][0]['y'])
    w = int(prediciton.json()['predictions'][0]['width'])
    h = int(prediciton.json()['predictions'][0]['height'])

    x0, y0 = int(x - w / 2), int(y - h / 2)
    x1, y1 = int(x + w / 2), int(y + h / 2)

    return x0, y0, x1, y1


def draw_box(src_img: np.ndarray, coords: Tuple, color=(255, 0, 0), thickness=2) -> np.ndarray:
    x0, y0, x1, y1 = coords
    cv2.rectangle(src_img, (x0, y0), (x1, y1), color, thickness)
    return src_img


def draw_circle(src_img: np.ndarray, coords: Tuple, color=(255, 0, 0), thickness=2) -> np.ndarray:
    x0, y0, x1, y1 = coords
    center_x = int((x0 + x1) / 2)
    center_y = int((y0 + y1) / 2)
    radius = int(max(x1 - x0, y1 - y0) / 2)
    cv2.circle(src_img, (center_x, center_y), radius, color, thickness)
    return src_img


def draw_trajectory(src_img: np.ndarray, trajectory: List, color=(255, 0, 0), thickness=2) -> np.ndarray:
    if len(trajectory) < 2:
        return src_img
    
    for i in range(len(trajectory) - 1):
        cv2.line(src_img, trajectory[i], trajectory[i + 1], color, thickness)
    
    return src_img


def get_circle(bbox: Tuple[int, int, int, int]) -> Tuple[int, int, int]:
    """
    給定 (x, y, w, h) 的邊界框，回傳圓心與半徑 (cx, cy, r)，
    供排球軌跡與即時標記繪製使用。
    """
    x, y, w, h = bbox
    cx = int(x + w / 2)
    cy = int(y + h / 2)
    r = int((w + h) / 4)
    return cx, cy, r


def calc_distance(bbox1: Tuple[int, int, int, int], bbox2: Tuple[int, int, int, int]) -> float:
    """
    計算兩個 (x, y, w, h) 邊界框中心點之間的歐氏距離。
    """
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2
    c1x = x1 + w1 / 2.0
    c1y = y1 + h1 / 2.0
    c2x = x2 + w2 / 2.0
    c2y = y2 + h2 / 2.0
    return float(np.sqrt((c1x - c2x) ** 2 + (c1y - c2y) ** 2))
