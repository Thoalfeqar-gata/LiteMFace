import numpy as np
import cv2

##################################
#   Landmark detection utilities
##################################

def get_bbox_from_landmarks(image, landmarks, padding=1.25):
    """
    Calculate a square bounding box from the given landmarks with padding.
    """
    min_x, min_y = np.min(landmarks[:, 0]), np.min(landmarks[:, 1])
    max_x, max_y = np.max(landmarks[:, 0]), np.max(landmarks[:, 1])

    face_width = max_x - min_x
    face_height = max_y - min_y

    size = int(round(max(face_width, face_height) * padding))
    center_x, center_y = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0

    x1 = int(round(center_x - size / 2.0))
    y1 = int(round(center_y - size / 2.0))
    return x1, y1, size


def crop_face(image, landmarks, padding=1.25):
    """
    Crops a strictly square face region and shifts landmarks, zero-padding
    whenever the padded box extends outside the image boundaries.
    """
    x1, y1, size = get_bbox_from_landmarks(image, landmarks, padding)
    x2, y2 = x1 + size, y1 + size

    h, w = image.shape[:2]
    pad_left   = max(0, -x1)
    pad_top    = max(0, -y1)
    pad_right  = max(0, x2 - w)
    pad_bottom = max(0, y2 - h)

    if pad_left or pad_top or pad_right or pad_bottom:
        image = cv2.copyMakeBorder(
            image,
            pad_top, pad_bottom, pad_left, pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )
        x1 += pad_left
        y1 += pad_top
        x2 += pad_left
        y2 += pad_top
        landmarks = landmarks + np.array([pad_left, pad_top], dtype=np.float32)

    cropped_image = image[y1:y2, x1:x2]
    landmarks = landmarks - np.array([x1, y1], dtype=np.float32)
    return cropped_image, landmarks


def resize_image_and_landmarks(image, landmarks, target_size=112):
    """
    Resizes image and correctly scales X and Y landmarks independently.
    """
    h, w = image.shape[:2]
    
    # Calculate independent scaling factors to prevent aspect-ratio distortion bugs
    scale_x = target_size / w
    scale_y = target_size / h
    
    image = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_CUBIC)

    # Vectorized scaling
    landmarks = landmarks * np.array([scale_x, scale_y])

    return image, landmarks


def preprocess_face_image_and_landmarks(image: np.ndarray, landmarks: list, target_size=112, padding=1.25):
    """
    Pipeline to crop and resize a face image and its landmarks.
    """
    landmarks = np.array(landmarks, dtype=np.float32)
    
    image, landmarks = crop_face(image, landmarks, padding)
    image, landmarks = resize_image_and_landmarks(image, landmarks, target_size)

    return image, landmarks