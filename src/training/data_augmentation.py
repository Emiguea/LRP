import cv2
import numpy as np
import os
import random
from typing import List, Tuple, Dict, Any, Optional, Union
from dataclasses import dataclass


@dataclass
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    class_name: str = ""
    confidence: float = 1.0
    
    @property
    def width(self) -> float:
        return self.x2 - self.x1
    
    @property
    def height(self) -> float:
        return self.y2 - self.y1
    
    @property
    def area(self) -> float:
        return self.width * self.height
    
    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)
    
    def to_xywh(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.width, self.height)
    
    def to_xyxy(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)
    
    def scale(self, scale_x: float, scale_y: float) -> 'BoundingBox':
        return BoundingBox(
            x1=self.x1 * scale_x,
            y1=self.y1 * scale_y,
            x2=self.x2 * scale_x,
            y2=self.y2 * scale_y,
            class_id=self.class_id,
            class_name=self.class_name,
            confidence=self.confidence
        )
    
    def translate(self, dx: float, dy: float) -> 'BoundingBox':
        return BoundingBox(
            x1=self.x1 + dx,
            y1=self.y1 + dy,
            x2=self.x2 + dx,
            y2=self.y2 + dy,
            class_id=self.class_id,
            class_name=self.class_name,
            confidence=self.confidence
        )
    
    def clip(self, img_width: int, img_height: int) -> 'BoundingBox':
        return BoundingBox(
            x1=max(0, min(self.x1, img_width)),
            y1=max(0, min(self.y1, img_height)),
            x2=max(0, min(self.x2, img_width)),
            y2=max(0, min(self.y2, img_height)),
            class_id=self.class_id,
            class_name=self.class_name,
            confidence=self.confidence
        )
    
    def is_valid(self, min_area: float = 10.0) -> bool:
        return self.area > min_area and self.width > 0 and self.height > 0


@dataclass
class ImageData:
    image: np.ndarray
    bboxes: List[BoundingBox]
    file_path: str = ""
    image_id: int = 0
    
    @property
    def height(self) -> int:
        return self.image.shape[0]
    
    @property
    def width(self) -> int:
        return self.image.shape[1]
    
    @property
    def channels(self) -> int:
        return self.image.shape[2] if len(self.image.shape) > 2 else 1


class DataAugmentor:
    def __init__(
        self,
        target_size: Tuple[int, int] = (640, 640),
        random_seed: Optional[int] = None
    ):
        self.target_size = target_size
        self.random_seed = random_seed
        
        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)
    
    def resize(self, image_data: ImageData) -> ImageData:
        h, w = image_data.height, image_data.width
        target_h, target_w = self.target_size
        
        scale_x = target_w / w
        scale_y = target_h / h
        
        resized_image = cv2.resize(
            image_data.image, 
            (target_w, target_h), 
            interpolation=cv2.INTER_LINEAR
        )
        
        resized_bboxes = [
            bbox.scale(scale_x, scale_y) 
            for bbox in image_data.bboxes
        ]
        
        return ImageData(
            image=resized_image,
            bboxes=resized_bboxes,
            file_path=image_data.file_path,
            image_id=image_data.image_id
        )
    
    def random_horizontal_flip(self, image_data: ImageData, p: float = 0.5) -> ImageData:
        if random.random() < p:
            flipped_image = cv2.flip(image_data.image, 1)
            
            h, w = image_data.height, image_data.width
            flipped_bboxes = [
                BoundingBox(
                    x1=w - bbox.x2,
                    y1=bbox.y1,
                    x2=w - bbox.x1,
                    y2=bbox.y2,
                    class_id=bbox.class_id,
                    class_name=bbox.class_name,
                    confidence=bbox.confidence
                )
                for bbox in image_data.bboxes
            ]
            
            return ImageData(
                image=flipped_image,
                bboxes=flipped_bboxes,
                file_path=image_data.file_path,
                image_id=image_data.image_id
            )
        
        return image_data
    
    def random_vertical_flip(self, image_data: ImageData, p: float = 0.0) -> ImageData:
        if random.random() < p:
            flipped_image = cv2.flip(image_data.image, 0)
            
            h, w = image_data.height, image_data.width
            flipped_bboxes = [
                BoundingBox(
                    x1=bbox.x1,
                    y1=h - bbox.y2,
                    x2=bbox.x2,
                    y2=h - bbox.y1,
                    class_id=bbox.class_id,
                    class_name=bbox.class_name,
                    confidence=bbox.confidence
                )
                for bbox in image_data.bboxes
            ]
            
            return ImageData(
                image=flipped_image,
                bboxes=flipped_bboxes,
                file_path=image_data.file_path,
                image_id=image_data.image_id
            )
        
        return image_data
    
    def random_rotation(
        self, 
        image_data: ImageData, 
        angle_range: Tuple[float, float] = (-10.0, 10.0),
        p: float = 0.5
    ) -> ImageData:
        if random.random() < p:
            angle = random.uniform(*angle_range)
            h, w = image_data.height, image_data.width
            center = (w // 2, h // 2)
            
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            
            cos = np.abs(M[0, 0])
            sin = np.abs(M[0, 1])
            new_w = int((h * sin) + (w * cos))
            new_h = int((h * cos) + (w * sin))
            
            M[0, 2] += (new_w / 2) - center[0]
            M[1, 2] += (new_h / 2) - center[1]
            
            rotated_image = cv2.warpAffine(
                image_data.image, M, (new_w, new_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(114, 114, 114)
            )
            
            rotated_bboxes = []
            for bbox in image_data.bboxes:
                corners = np.array([
                    [bbox.x1, bbox.y1],
                    [bbox.x2, bbox.y1],
                    [bbox.x2, bbox.y2],
                    [bbox.x1, bbox.y2]
                ])
                
                ones = np.ones(shape=(len(corners), 1))
                corners_ones = np.hstack([corners, ones])
                
                transformed_corners = M.dot(corners_ones.T).T
                
                x_coords = transformed_corners[:, 0]
                y_coords = transformed_corners[:, 1]
                
                new_bbox = BoundingBox(
                    x1=min(x_coords),
                    y1=min(y_coords),
                    x2=max(x_coords),
                    y2=max(y_coords),
                    class_id=bbox.class_id,
                    class_name=bbox.class_name,
                    confidence=bbox.confidence
                ).clip(new_w, new_h)
                
                if new_bbox.is_valid():
                    rotated_bboxes.append(new_bbox)
            
            return ImageData(
                image=rotated_image,
                bboxes=rotated_bboxes,
                file_path=image_data.file_path,
                image_id=image_data.image_id
            )
        
        return image_data
    
    def random_brightness(
        self,
        image_data: ImageData,
        brightness_range: Tuple[float, float] = (0.7, 1.3),
        p: float = 0.5
    ) -> ImageData:
        if random.random() < p:
            hsv = cv2.cvtColor(image_data.image, cv2.COLOR_BGR2HSV)
            h, s, v = cv2.split(hsv)
            
            brightness_factor = random.uniform(*brightness_range)
            v = v * brightness_factor
            v = np.clip(v, 0, 255).astype(np.uint8)
            
            hsv = cv2.merge([h, s, v])
            adjusted_image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            
            return ImageData(
                image=adjusted_image,
                bboxes=image_data.bboxes.copy(),
                file_path=image_data.file_path,
                image_id=image_data.image_id
            )
        
        return image_data
    
    def random_contrast(
        self,
        image_data: ImageData,
        contrast_range: Tuple[float, float] = (0.8, 1.2),
        p: float = 0.5
    ) -> ImageData:
        if random.random() < p:
            contrast_factor = random.uniform(*contrast_range)
            mean = np.mean(image_data.image, axis=(0, 1), keepdims=True)
            adjusted_image = (image_data.image - mean) * contrast_factor + mean
            adjusted_image = np.clip(adjusted_image, 0, 255).astype(np.uint8)
            
            return ImageData(
                image=adjusted_image,
                bboxes=image_data.bboxes.copy(),
                file_path=image_data.file_path,
                image_id=image_data.image_id
            )
        
        return image_data
    
    def random_noise(
        self,
        image_data: ImageData,
        noise_std: float = 10.0,
        p: float = 0.3
    ) -> ImageData:
        if random.random() < p:
            noise = np.random.normal(0, noise_std, image_data.image.shape)
            noisy_image = image_data.image + noise
            noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)
            
            return ImageData(
                image=noisy_image,
                bboxes=image_data.bboxes.copy(),
                file_path=image_data.file_path,
                image_id=image_data.image_id
            )
        
        return image_data
    
    def mosaic4(
        self,
        image_datas: List[ImageData],
        center_ratio_range: Tuple[float, float] = (0.25, 0.75)
    ) -> ImageData:
        if len(image_datas) < 4:
            raise ValueError("Mosaic需要至少4张图片")
        
        target_h, target_w = self.target_size
        
        center_x = int(random.uniform(*center_ratio_range) * target_w)
        center_y = int(random.uniform(*center_ratio_range) * target_h)
        
        mosaic_image = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        mosaic_bboxes: List[BoundingBox] = []
        
        indices = list(range(4))
        random.shuffle(indices)
        
        for idx, img_idx in enumerate(indices):
            img_data = image_datas[img_idx]
            
            if idx == 0:
                x1a, y1a, x2a, y2a = 0, 0, center_x, center_y
                x1b, y1b, x2b, y2b = (
                    img_data.width - (center_x - 0),
                    img_data.height - (center_y - 0),
                    img_data.width,
                    img_data.height
                )
            elif idx == 1:
                x1a, y1a, x2a, y2a = center_x, 0, target_w, center_y
                x1b, y1b, x2b, y2b = (
                    0,
                    img_data.height - (center_y - 0),
                    target_w - center_x,
                    img_data.height
                )
            elif idx == 2:
                x1a, y1a, x2a, y2a = 0, center_y, center_x, target_h
                x1b, y1b, x2b, y2b = (
                    img_data.width - (center_x - 0),
                    0,
                    img_data.width,
                    target_h - center_y
                )
            else:
                x1a, y1a, x2a, y2a = center_x, center_y, target_w, target_h
                x1b, y1b, x2b, y2b = (
                    0,
                    0,
                    target_w - center_x,
                    target_h - center_y
                )
            
            x1b = max(0, x1b)
            y1b = max(0, y1b)
            x2b = min(img_data.width, x2b)
            y2b = min(img_data.height, y2b)
            
            if x2b > x1b and y2b > y1b:
                img_patch = img_data.image[y1b:y2b, x1b:x2b]
                patch_h, patch_w = img_patch.shape[:2]
                
                if patch_h > 0 and patch_w > 0:
                    dst_patch = cv2.resize(
                        img_patch, 
                        (x2a - x1a, y2a - y1a),
                        interpolation=cv2.INTER_LINEAR
                    )
                    mosaic_image[y1a:y2a, x1a:x2a] = dst_patch
                    
                    scale_x = (x2a - x1a) / (x2b - x1b)
                    scale_y = (y2a - y1a) / (y2b - y1b)
                    
                    for bbox in img_data.bboxes:
                        bbox_x1 = max(bbox.x1, x1b)
                        bbox_y1 = max(bbox.y1, y1b)
                        bbox_x2 = min(bbox.x2, x2b)
                        bbox_y2 = min(bbox.y2, y2b)
                        
                        if bbox_x2 > bbox_x1 and bbox_y2 > bbox_y1:
                            new_bbox = BoundingBox(
                                x1=x1a + (bbox_x1 - x1b) * scale_x,
                                y1=y1a + (bbox_y1 - y1b) * scale_y,
                                x2=x1a + (bbox_x2 - x1b) * scale_x,
                                y2=y1a + (bbox_y2 - y1b) * scale_y,
                                class_id=bbox.class_id,
                                class_name=bbox.class_name,
                                confidence=bbox.confidence
                            ).clip(target_w, target_h)
                            
                            if new_bbox.is_valid(min_area=50.0):
                                mosaic_bboxes.append(new_bbox)
        
        return ImageData(
            image=mosaic_image,
            bboxes=mosaic_bboxes,
            file_path="mosaic",
            image_id=0
        )
    
    def apply_pipeline(
        self,
        image_data: ImageData,
        augment_config: Optional[Dict[str, Any]] = None
    ) -> ImageData:
        config = augment_config or {}
        
        result = image_data
        
        result = self.random_horizontal_flip(
            result, 
            p=config.get('hflip_p', 0.5)
        )
        
        result = self.random_vertical_flip(
            result,
            p=config.get('vflip_p', 0.0)
        )
        
        result = self.random_rotation(
            result,
            angle_range=config.get('rotation_range', (-10.0, 10.0)),
            p=config.get('rotation_p', 0.5)
        )
        
        result = self.random_brightness(
            result,
            brightness_range=config.get('brightness_range', (0.7, 1.3)),
            p=config.get('brightness_p', 0.5)
        )
        
        result = self.random_contrast(
            result,
            contrast_range=config.get('contrast_range', (0.8, 1.2)),
            p=config.get('contrast_p', 0.5)
        )
        
        result = self.random_noise(
            result,
            noise_std=config.get('noise_std', 10.0),
            p=config.get('noise_p', 0.3)
        )
        
        return result
