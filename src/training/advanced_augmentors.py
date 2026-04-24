import cv2
import numpy as np
import random
from typing import List, Tuple, Dict, Any, Optional
from .data_augmentation import ImageData, BoundingBox, DataAugmentor


class MosaicAugmentor(DataAugmentor):
    def __init__(
        self,
        target_size: Tuple[int, int] = (640, 640),
        center_ratio_range: Tuple[float, float] = (0.25, 0.75),
        small_object_boost: bool = True,
        random_seed: Optional[int] = None
    ):
        super().__init__(target_size, random_seed)
        self.center_ratio_range = center_ratio_range
        self.small_object_boost = small_object_boost
    
    def __call__(self, image_datas: List[ImageData]) -> ImageData:
        if len(image_datas) < 4:
            raise ValueError("Mosaic需要至少4张图片")
        
        if self.small_object_boost:
            has_small_objects = [
                any(bbox.area < 1000 for bbox in img.bboxes)
                for img in image_datas
            ]
            
            if any(has_small_objects):
                small_indices = [i for i, has_small in enumerate(has_small_objects) if has_small]
                if small_indices:
                    first_idx = random.choice(small_indices)
                    remaining = [i for i in range(len(image_datas)) if i != first_idx]
                    selected = [first_idx] + random.sample(remaining, min(3, len(remaining)))
                    image_datas = [image_datas[i] for i in selected]
        
        return self.mosaic4(image_datas, self.center_ratio_range)
    
    def mosaic9(
        self,
        image_datas: List[ImageData]
    ) -> ImageData:
        if len(image_datas) < 9:
            raise ValueError("9宫格Mosaic需要至少9张图片")
        
        target_h, target_w = self.target_size
        grid_size = target_w // 3
        
        mosaic_image = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        mosaic_bboxes: List[BoundingBox] = []
        
        indices = list(range(9))
        random.shuffle(indices)
        
        for idx, img_idx in enumerate(indices):
            row = idx // 3
            col = idx % 3
            
            x1 = col * grid_size
            y1 = row * grid_size
            x2 = x1 + grid_size
            y2 = y1 + grid_size
            
            img_data = image_datas[img_idx]
            
            scale_x = grid_size / img_data.width
            scale_y = grid_size / img_data.height
            
            resized_img = cv2.resize(
                img_data.image,
                (grid_size, grid_size),
                interpolation=cv2.INTER_LINEAR
            )
            
            mosaic_image[y1:y2, x1:x2] = resized_img
            
            for bbox in img_data.bboxes:
                new_bbox = BoundingBox(
                    x1=x1 + bbox.x1 * scale_x,
                    y1=y1 + bbox.y1 * scale_y,
                    x2=x1 + bbox.x2 * scale_x,
                    y2=y1 + bbox.y2 * scale_y,
                    class_id=bbox.class_id,
                    class_name=bbox.class_name,
                    confidence=bbox.confidence
                ).clip(target_w, target_h)
                
                if new_bbox.is_valid(min_area=20.0):
                    mosaic_bboxes.append(new_bbox)
        
        return ImageData(
            image=mosaic_image,
            bboxes=mosaic_bboxes,
            file_path="mosaic9",
            image_id=0
        )


class MixUpAugmentor(DataAugmentor):
    def __init__(
        self,
        target_size: Tuple[int, int] = (640, 640),
        alpha: float = 1.5,
        beta: float = 1.5,
        random_seed: Optional[int] = None
    ):
        super().__init__(target_size, random_seed)
        self.alpha = alpha
        self.beta = beta
    
    def __call__(
        self,
        image_data1: ImageData,
        image_data2: ImageData,
        lam: Optional[float] = None
    ) -> Tuple[ImageData, float]:
        if lam is None:
            lam = np.random.beta(self.alpha, self.beta)
            lam = max(lam, 1 - lam)
        
        img1 = self.resize(image_data1)
        img2 = self.resize(image_data2)
        
        mixed_image = (img1.image * lam + img2.image * (1 - lam)).astype(np.uint8)
        
        mixed_bboxes: List[BoundingBox] = []
        
        for bbox in img1.bboxes:
            new_bbox = BoundingBox(
                x1=bbox.x1,
                y1=bbox.y1,
                x2=bbox.x2,
                y2=bbox.y2,
                class_id=bbox.class_id,
                class_name=bbox.class_name,
                confidence=bbox.confidence * lam
            )
            mixed_bboxes.append(new_bbox)
        
        for bbox in img2.bboxes:
            new_bbox = BoundingBox(
                x1=bbox.x1,
                y1=bbox.y1,
                x2=bbox.x2,
                y2=bbox.y2,
                class_id=bbox.class_id,
                class_name=bbox.class_name,
                confidence=bbox.confidence * (1 - lam)
            )
            mixed_bboxes.append(new_bbox)
        
        mixed_data = ImageData(
            image=mixed_image,
            bboxes=mixed_bboxes,
            file_path=f"mixup_{lam:.2f}",
            image_id=0
        )
        
        return mixed_data, lam
    
    def mixup_with_background(
        self,
        foreground: ImageData,
        background: ImageData,
        lam: Optional[float] = None
    ) -> ImageData:
        if lam is None:
            lam = random.uniform(0.3, 0.7)
        
        fg_resized = self.resize(foreground)
        bg_resized = self.resize(background)
        
        mask = np.zeros(bg_resized.image.shape[:2], dtype=np.float32)
        for bbox in fg_resized.bboxes:
            x1, y1 = int(bbox.x1), int(bbox.y1)
            x2, y2 = int(bbox.x2), int(bbox.y2)
            mask[y1:y2, x1:x2] = 1.0
        
        kernel = np.ones((5, 5), np.float32)
        mask = cv2.dilate(mask, kernel, iterations=2)
        mask = cv2.GaussianBlur(mask, (11, 11), 0)
        
        mask_3ch = np.stack([mask, mask, mask], axis=-1)
        
        mixed_image = (
            fg_resized.image * mask_3ch * lam +
            bg_resized.image * (1 - mask_3ch * lam)
        ).astype(np.uint8)
        
        return ImageData(
            image=mixed_image,
            bboxes=fg_resized.bboxes,
            file_path="mixup_background",
            image_id=0
        )


class CopyPasteAugmentor(DataAugmentor):
    def __init__(
        self,
        target_size: Tuple[int, int] = (640, 640),
        paste_prob: float = 0.5,
        max_pastes: int = 5,
        scale_range: Tuple[float, float] = (0.5, 2.0),
        random_seed: Optional[int] = None
    ):
        super().__init__(target_size, random_seed)
        self.paste_prob = paste_prob
        self.max_pastes = max_pastes
        self.scale_range = scale_range
    
    def __call__(
        self,
        target_image: ImageData,
        source_objects: List[Tuple[np.ndarray, BoundingBox]]
    ) -> ImageData:
        if not source_objects or random.random() > self.paste_prob:
            return target_image
        
        result_image = target_image.image.copy()
        result_bboxes = target_image.bboxes.copy()
        
        num_pastes = min(self.max_pastes, len(source_objects))
        selected_indices = random.sample(range(len(source_objects)), num_pastes)
        
        for idx in selected_indices:
            obj_image, obj_bbox = source_objects[idx]
            
            scale = random.uniform(*self.scale_range)
            
            new_h = int(obj_image.shape[0] * scale)
            new_w = int(obj_image.shape[1] * scale)
            
            if new_h < 10 or new_w < 10:
                continue
            
            resized_obj = cv2.resize(
                obj_image,
                (new_w, new_h),
                interpolation=cv2.INTER_LINEAR
            )
            
            target_h, target_w = result_image.shape[:2]
            max_x = max(0, target_w - new_w)
            max_y = max(0, target_h - new_h)
            
            if max_x == 0 or max_y == 0:
                continue
            
            paste_x = random.randint(0, max_x)
            paste_y = random.randint(0, max_y)
            
            y1, y2 = paste_y, min(paste_y + new_h, target_h)
            x1, x2 = paste_x, min(paste_x + new_w, target_w)
            
            obj_part = resized_obj[:y2-y1, :x2-x1]
            
            if len(obj_part.shape) == 3 and obj_part.shape[2] == 4:
                alpha = obj_part[:, :, 3:4] / 255.0
                rgb_part = obj_part[:, :, :3]
                
                bg_part = result_image[y1:y2, x1:x2]
                blended = (rgb_part * alpha + bg_part * (1 - alpha)).astype(np.uint8)
                result_image[y1:y2, x1:x2] = blended
            else:
                result_image[y1:y2, x1:x2] = obj_part
            
            new_bbox = BoundingBox(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                class_id=obj_bbox.class_id,
                class_name=obj_bbox.class_name,
                confidence=obj_bbox.confidence
            )
            
            has_overlap = False
            for existing_bbox in result_bboxes:
                iou = self._calculate_iou(new_bbox, existing_bbox)
                if iou > 0.3:
                    has_overlap = True
                    break
            
            if not has_overlap:
                result_bboxes.append(new_bbox)
        
        return ImageData(
            image=result_image,
            bboxes=result_bboxes,
            file_path=target_image.file_path + "_copypaste",
            image_id=target_image.image_id
        )
    
    def _calculate_iou(self, bbox1: BoundingBox, bbox2: BoundingBox) -> float:
        x1 = max(bbox1.x1, bbox2.x1)
        y1 = max(bbox1.y1, bbox2.y1)
        x2 = min(bbox1.x2, bbox2.x2)
        y2 = min(bbox1.y2, bbox2.y2)
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        union = bbox1.area + bbox2.area - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def extract_objects(
        self,
        image_data: ImageData,
        min_area: float = 100.0
    ) -> List[Tuple[np.ndarray, BoundingBox]]:
        objects = []
        
        for bbox in image_data.bboxes:
            if bbox.area < min_area:
                continue
            
            x1, y1 = int(max(0, bbox.x1)), int(max(0, bbox.y1))
            x2, y2 = int(min(image_data.width, bbox.x2)), int(min(image_data.height, bbox.y2))
            
            if x2 > x1 and y2 > y1:
                obj_image = image_data.image[y1:y2, x1:x2].copy()
                objects.append((obj_image, bbox))
        
        return objects


class AdvancedAugmentationPipeline:
    def __init__(
        self,
        target_size: Tuple[int, int] = (640, 640),
        mosaic_prob: float = 0.8,
        mixup_prob: float = 0.1,
        copypaste_prob: float = 0.3,
        small_object_boost: bool = True,
        random_seed: Optional[int] = None
    ):
        self.target_size = target_size
        self.mosaic_prob = mosaic_prob
        self.mixup_prob = mixup_prob
        self.copypaste_prob = copypaste_prob
        self.small_object_boost = small_object_boost
        
        self.mosaic = MosaicAugmentor(
            target_size=target_size,
            small_object_boost=small_object_boost,
            random_seed=random_seed
        )
        
        self.mixup = MixUpAugmentor(
            target_size=target_size,
            alpha=1.5,
            beta=1.5,
            random_seed=random_seed
        )
        
        self.copypaste = CopyPasteAugmentor(
            target_size=target_size,
            paste_prob=copypaste_prob,
            random_seed=random_seed
        )
        
        self.basic = DataAugmentor(
            target_size=target_size,
            random_seed=random_seed
        )
        
        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)
    
    def __call__(
        self,
        batch_images: List[ImageData],
        source_objects: Optional[List[Tuple[np.ndarray, BoundingBox]]] = None
    ) -> List[ImageData]:
        if len(batch_images) >= 4 and random.random() < self.mosaic_prob:
            mosaic_indices = random.sample(range(len(batch_images)), 4)
            mosaic_data = self.mosaic([batch_images[i] for i in mosaic_indices])
            
            if random.random() < self.mixup_prob and len(batch_images) > 4:
                other_idx = random.choice([i for i in range(len(batch_images)) if i not in mosaic_indices])
                mosaic_data, _ = self.mixup(mosaic_data, batch_images[other_idx])
            
            result = [mosaic_data]
            remaining = [batch_images[i] for i in range(len(batch_images)) if i not in mosaic_indices[:4]]
        else:
            result = []
            remaining = batch_images
        
        for img_data in remaining:
            augmented = self.basic.apply_pipeline(img_data)
            result.append(augmented)
        
        if source_objects and random.random() < self.copypaste_prob:
            for i in range(len(result)):
                if random.random() < 0.5:
                    result[i] = self.copypaste(result[i], source_objects)
        
        return result
    
    def get_small_object_stats(
        self,
        image_datas: List[ImageData],
        area_threshold: float = 1000.0
    ) -> Dict[str, Any]:
        total_objects = 0
        small_objects = 0
        area_distribution = []
        
        for img_data in image_datas:
            for bbox in img_data.bboxes:
                total_objects += 1
                area_distribution.append(bbox.area)
                if bbox.area < area_threshold:
                    small_objects += 1
        
        if total_objects == 0:
            return {
                'total_objects': 0,
                'small_objects': 0,
                'small_object_ratio': 0.0,
                'mean_area': 0.0,
                'min_area': 0.0,
                'max_area': 0.0
            }
        
        area_array = np.array(area_distribution)
        
        return {
            'total_objects': total_objects,
            'small_objects': small_objects,
            'small_object_ratio': small_objects / total_objects,
            'mean_area': float(np.mean(area_array)),
            'min_area': float(np.min(area_array)),
            'max_area': float(np.max(area_array)),
            'area_threshold': area_threshold
        }
