import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any, Union
import os


class ImageProcessor:
    def __init__(self):
        pass
    
    @staticmethod
    def load_image(image_path: str, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        image = cv2.imread(image_path, flags)
        if image is None:
            raise ValueError(f"Failed to read image from: {image_path}")
        
        return image
    
    @staticmethod
    def save_image(image_path: str, image: np.ndarray) -> bool:
        if image is None or image.size == 0:
            raise ValueError("Invalid image to save")
        
        os.makedirs(os.path.dirname(image_path), exist_ok=True)
        return cv2.imwrite(image_path, image)
    
    @staticmethod
    def resize(
        image: np.ndarray,
        width: Optional[int] = None,
        height: Optional[int] = None,
        interpolation: int = cv2.INTER_AREA
    ) -> np.ndarray:
        if image is None:
            raise ValueError("Invalid input image")
        
        (h, w) = image.shape[:2]
        
        if width is None and height is None:
            return image
        
        if width is None:
            r = height / float(h)
            dim = (int(w * r), height)
        elif height is None:
            r = width / float(w)
            dim = (width, int(h * r))
        else:
            dim = (width, height)
        
        resized = cv2.resize(image, dim, interpolation=interpolation)
        return resized
    
    @staticmethod
    def convert_color(image: np.ndarray, code: str) -> np.ndarray:
        color_codes = {
            'BGR2GRAY': cv2.COLOR_BGR2GRAY,
            'BGR2RGB': cv2.COLOR_BGR2RGB,
            'RGB2GRAY': cv2.COLOR_RGB2GRAY,
            'RGB2BGR': cv2.COLOR_RGB2BGR,
            'BGR2HSV': cv2.COLOR_BGR2HSV,
            'HSV2BGR': cv2.COLOR_HSV2BGR
        }
        
        if code not in color_codes:
            raise ValueError(f"Unsupported color conversion code: {code}")
        
        return cv2.cvtColor(image, color_codes[code])
    
    @staticmethod
    def grayscale(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            return ImageProcessor.convert_color(image, 'BGR2GRAY')
        return image
    
    @staticmethod
    def gaussian_blur(
        image: np.ndarray,
        kernel_size: Tuple[int, int] = (5, 5),
        sigma_x: float = 0
    ) -> np.ndarray:
        return cv2.GaussianBlur(image, kernel_size, sigma_x)
    
    @staticmethod
    def bilateral_filter(
        image: np.ndarray,
        d: int = 9,
        sigma_color: float = 75,
        sigma_space: float = 75
    ) -> np.ndarray:
        return cv2.bilateralFilter(image, d, sigma_color, sigma_space)
    
    @staticmethod
    def histogram_equalization(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            gray = ImageProcessor.grayscale(image)
            return cv2.equalizeHist(gray)
        return cv2.equalizeHist(image)
    
    @staticmethod
    def adaptive_threshold(
        image: np.ndarray,
        max_value: int = 255,
        adaptive_method: str = 'GAUSSIAN',
        threshold_type: str = 'BINARY',
        block_size: int = 11,
        c: float = 2
    ) -> np.ndarray:
        gray = ImageProcessor.grayscale(image)
        
        methods = {
            'GAUSSIAN': cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            'MEAN': cv2.ADAPTIVE_THRESH_MEAN_C
        }
        
        types = {
            'BINARY': cv2.THRESH_BINARY,
            'BINARY_INV': cv2.THRESH_BINARY_INV
        }
        
        method = methods.get(adaptive_method, cv2.ADAPTIVE_THRESH_GAUSSIAN_C)
        thresh_type = types.get(threshold_type, cv2.THRESH_BINARY)
        
        return cv2.adaptiveThreshold(
            gray, max_value, method, thresh_type, block_size, c
        )
    
    @staticmethod
    def sharpen(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
        kernel = np.array([
            [-1, -1, -1],
            [-1, 9, -1],
            [-1, -1, -1]
        ], dtype=np.float32)
        
        sharpened = cv2.filter2D(image, -1, kernel * strength)
        return sharpened
    
    @staticmethod
    def rotate(image: np.ndarray, angle: float, center: Optional[Tuple[int, int]] = None) -> np.ndarray:
        (h, w) = image.shape[:2]
        
        if center is None:
            center = (w // 2, h // 2)
        
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h))
        return rotated
    
    @staticmethod
    def crop(image: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        return image[y1:y2, x1:x2].copy()
    
    @staticmethod
    def draw_bounding_box(
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        label: Optional[str] = None,
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2
    ) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        output = image.copy()
        
        cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)
        
        if label:
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            font_thickness = 2
            
            (text_width, text_height), _ = cv2.getTextSize(
                label, font, font_scale, font_thickness
            )
            
            cv2.rectangle(
                output,
                (x1, y1 - text_height - 10),
                (x1 + text_width, y1),
                color,
                -1
            )
            
            cv2.putText(
                output,
                label,
                (x1, y1 - 5),
                font,
                font_scale,
                (255, 255, 255),
                font_thickness
            )
        
        return output
    
    @staticmethod
    def draw_landmarks(
        image: np.ndarray,
        points: List[Tuple[int, int]],
        color: Tuple[int, int, int] = (0, 0, 255),
        radius: int = 3
    ) -> np.ndarray:
        output = image.copy()
        
        for point in points:
            cv2.circle(output, point, radius, color, -1)
        
        return output
    
    @staticmethod
    def put_text(
        image: np.ndarray,
        text: str,
        position: Tuple[int, int],
        font_scale: float = 0.8,
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2
    ) -> np.ndarray:
        output = image.copy()
        
        cv2.putText(
            output,
            text,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            thickness
        )
        
        return output
    
    @staticmethod
    def to_rgb(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image
    
    @staticmethod
    def to_bgr(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        return image
    
    def preprocess_license_plate(
        self,
        image: np.ndarray,
        enhance: bool = True
    ) -> np.ndarray:
        processed = image.copy()
        
        if enhance:
            processed = self.bilateral_filter(processed)
            processed = self.sharpen(processed, strength=0.8)
        
        return processed
    
    def visualize_detection(
        self,
        image: np.ndarray,
        detections: List[Dict[str, Any]],
        draw_crops: bool = False
    ) -> np.ndarray:
        output = image.copy()
        
        for i, detection in enumerate(detections):
            bbox = detection['bbox']
            confidence = detection['confidence']
            
            label = f'Plate: {confidence:.2f}'
            
            output = self.draw_bounding_box(
                output,
                bbox,
                label=label,
                color=(0, 255, 0),
                thickness=2
            )
        
        return output
    
    def visualize_recognition(
        self,
        image: np.ndarray,
        recognitions: List[Dict[str, Any]]
    ) -> np.ndarray:
        output = image.copy()
        
        for recognition in recognitions:
            bbox = recognition['bbox']
            text = recognition['text']
            confidence = recognition['confidence']
            
            label = f'{text} ({confidence:.2f})'
            
            output = self.draw_bounding_box(
                output,
                bbox,
                label=label,
                color=(255, 0, 0),
                thickness=2
            )
        
        return output
    
    def visualize_full_result(
        self,
        image: np.ndarray,
        detections: List[Dict[str, Any]],
        recognitions: List[Dict[str, Any]]
    ) -> np.ndarray:
        output = image.copy()
        
        output = self.visualize_detection(output, detections)
        output = self.visualize_recognition(output, recognitions)
        
        return output
    
    @staticmethod
    def detect_angle_by_hough(
        image: np.ndarray,
        angle_range: Tuple[float, float] = (-45.0, 45.0)
    ) -> Tuple[float, Dict[str, Any]]:
        if image is None or image.size == 0:
            return 0.0, {'error': 'Invalid image'}
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        edges = cv2.Canny(blurred, 50, 150, apertureSize=3)
        
        lines = cv2.HoughLinesP(
            edges, 
            rho=1, 
            theta=np.pi / 180, 
            threshold=50,
            minLineLength=min(image.shape[:2]) // 4,
            maxLineGap=20
        )
        
        angles = []
        
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                
                if x2 - x1 == 0:
                    angle = 90.0
                else:
                    angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
                
                if angle > 90:
                    angle -= 180
                elif angle < -90:
                    angle += 180
                
                if angle_range[0] <= angle <= angle_range[1]:
                    angles.append(angle)
        
        if len(angles) == 0:
            return 0.0, {'method': 'hough', 'angles': [], 'status': 'no_lines_detected'}
        
        angles = np.array(angles)
        hist, bin_edges = np.histogram(angles, bins=36, range=angle_range)
        dominant_bin = np.argmax(hist)
        dominant_angle = (bin_edges[dominant_bin] + bin_edges[dominant_bin + 1]) / 2
        
        mean_angle = np.mean(angles)
        median_angle = np.median(angles)
        
        final_angle = dominant_angle if abs(dominant_angle) < 20 else median_angle
        
        return final_angle, {
            'method': 'hough',
            'angles': angles.tolist(),
            'mean_angle': float(mean_angle),
            'median_angle': float(median_angle),
            'dominant_angle': float(dominant_angle),
            'num_lines': len(lines) if lines is not None else 0,
            'status': 'success'
        }
    
    @staticmethod
    def detect_angle_by_contour(
        image: np.ndarray
    ) -> Tuple[float, Dict[str, Any]]:
        if image is None or image.size == 0:
            return 0.0, {'error': 'Invalid image'}
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return 0.0, {'method': 'contour', 'status': 'no_contours_found'}
        
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        
        best_angle = 0.0
        best_rect = None
        max_area = 0
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 100:
                continue
            
            rect = cv2.minAreaRect(contour)
            center, size, angle = rect
            
            if size[0] > 0 and size[1] > 0:
                if size[0] < size[1]:
                    angle = angle + 90
                else:
                    angle = angle
                
                if angle > 45:
                    angle = angle - 90
                elif angle < -45:
                    angle = angle + 90
                
                if area > max_area:
                    max_area = area
                    best_angle = angle
                    best_rect = rect
        
        return best_angle, {
            'method': 'contour',
            'angle': float(best_angle),
            'center': best_rect[0] if best_rect else None,
            'size': best_rect[1] if best_rect else None,
            'max_area': float(max_area),
            'status': 'success' if best_rect else 'no_valid_contour'
        }
    
    @staticmethod
    def detect_angle(
        image: np.ndarray,
        method: str = 'auto'
    ) -> Tuple[float, Dict[str, Any]]:
        if method == 'hough':
            return ImageProcessor.detect_angle_by_hough(image)
        elif method == 'contour':
            return ImageProcessor.detect_angle_by_contour(image)
        else:
            angle_hough, info_hough = ImageProcessor.detect_angle_by_hough(image)
            angle_contour, info_contour = ImageProcessor.detect_angle_by_contour(image)
            
            if info_hough.get('status') == 'success' and len(info_hough.get('angles', [])) > 5:
                return angle_hough, {
                    'method': 'auto_hough',
                    'hough_angle': float(angle_hough),
                    'contour_angle': float(angle_contour),
                    'hough_info': info_hough,
                    'contour_info': info_contour
                }
            else:
                return angle_contour, {
                    'method': 'auto_contour',
                    'hough_angle': float(angle_hough),
                    'contour_angle': float(angle_contour),
                    'hough_info': info_hough,
                    'contour_info': info_contour
                }
    
    @staticmethod
    def rotate_image(
        image: np.ndarray,
        angle: float,
        background_color: Tuple[int, int, int] = (255, 255, 255)
    ) -> np.ndarray:
        if image is None or image.size == 0:
            return image
        
        if abs(angle) < 0.1:
            return image.copy()
        
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        cos = np.abs(M[0, 0])
        sin = np.abs(M[0, 1])
        
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        
        M[0, 2] += (new_w / 2) - center[0]
        M[1, 2] += (new_h / 2) - center[1]
        
        if len(image.shape) == 3:
            rotated = cv2.warpAffine(
                image, M, (new_w, new_h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=background_color
            )
        else:
            rotated = cv2.warpAffine(
                image, M, (new_w, new_h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=255
            )
        
        return rotated
    
    @staticmethod
    def order_points(pts: np.ndarray) -> np.ndarray:
        rect = np.zeros((4, 2), dtype=np.float32)
        
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        
        return rect
    
    @staticmethod
    def perspective_transform(
        image: np.ndarray,
        points: np.ndarray,
        output_size: Optional[Tuple[int, int]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if image is None or image.size == 0:
            return image, {'error': 'Invalid image'}
        
        if len(points) != 4:
            return image, {'error': 'Need exactly 4 points for perspective transform'}
        
        pts = np.array(points, dtype=np.float32)
        rect = ImageProcessor.order_points(pts)
        (tl, tr, br, bl) = rect
        
        widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
        widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
        maxWidth = max(int(widthA), int(widthB))
        
        heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
        heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
        maxHeight = max(int(heightA), int(heightB))
        
        if output_size:
            maxWidth, maxHeight = output_size
        
        dst = np.array([
            [0, 0],
            [maxWidth - 1, 0],
            [maxWidth - 1, maxHeight - 1],
            [0, maxHeight - 1]
        ], dtype=np.float32)
        
        M = cv2.getPerspectiveTransform(rect, dst)
        
        warped = cv2.warpPerspective(
            image, M, (maxWidth, maxHeight),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255)
        )
        
        return warped, {
            'transform_matrix': M.tolist(),
            'original_points': pts.tolist(),
            'ordered_points': rect.tolist(),
            'output_size': (maxWidth, maxHeight),
            'status': 'success'
        }
    
    @staticmethod
    def find_corners_by_contour(
        image: np.ndarray,
        epsilon_factor: float = 0.02
    ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        if image is None or image.size == 0:
            return None, {'error': 'Invalid image'}
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return None, {'status': 'no_contours_found'}
        
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 100:
                continue
            
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon_factor * peri, True)
            
            if len(approx) == 4:
                corners = approx.reshape(4, 2).astype(np.float32)
                return corners, {
                    'method': 'contour_approx',
                    'area': float(area),
                    'perimeter': float(peri),
                    'epsilon_factor': epsilon_factor,
                    'status': 'success'
                }
        
        h, w = gray.shape[:2]
        default_corners = np.array([
            [0, 0],
            [w - 1, 0],
            [w - 1, h - 1],
            [0, h - 1]
        ], dtype=np.float32)
        
        return default_corners, {
            'method': 'default',
            'status': 'using_default_corners',
            'note': 'No 4-point contour found, using image corners'
        }
    
    @staticmethod
    def correct_license_plate(
        image: np.ndarray,
        method: str = 'auto',
        output_size: Tuple[int, int] = (200, 60)
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if image is None or image.size == 0:
            return np.array([]), {'error': 'Invalid image'}
        
        correction_info = {}
        
        angle, angle_info = ImageProcessor.detect_angle(image, method=method)
        correction_info['angle_detection'] = angle_info
        correction_info['detected_angle'] = float(angle)
        
        if abs(angle) > 0.5:
            rotated = ImageProcessor.rotate_image(image, angle)
            correction_info['rotation_applied'] = True
        else:
            rotated = image.copy()
            correction_info['rotation_applied'] = False
        
        corners, corner_info = ImageProcessor.find_corners_by_contour(rotated)
        correction_info['corner_detection'] = corner_info
        
        if corners is not None and corner_info.get('status') != 'using_default_corners':
            warped, persp_info = ImageProcessor.perspective_transform(rotated, corners, output_size)
            correction_info['perspective_transform'] = persp_info
            correction_info['perspective_applied'] = True
            result = warped
        else:
            result = cv2.resize(rotated, output_size, interpolation=cv2.INTER_CUBIC)
            correction_info['perspective_applied'] = False
            correction_info['note'] = 'Perspective transform skipped, using simple resize'
        
        correction_info['output_size'] = output_size
        correction_info['status'] = 'success'
        
        return result, correction_info
    
    def deskew_and_correct(
        self,
        image: np.ndarray,
        enhance: bool = True,
        output_size: Tuple[int, int] = (200, 60)
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        corrected, info = ImageProcessor.correct_license_plate(
            image, 
            method='auto',
            output_size=output_size
        )
        
        if enhance and corrected.size > 0:
            corrected = self.bilateral_filter(corrected)
            corrected = self.sharpen(corrected, strength=0.8)
            info['enhancement_applied'] = True
        else:
            info['enhancement_applied'] = False
        
        return corrected, info
    
    @staticmethod
    def draw_rotated_bbox(
        image: np.ndarray,
        rect: Tuple[Tuple[float, float], Tuple[float, float], float],
        label: Optional[str] = None,
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2
    ) -> np.ndarray:
        output = image.copy()
        
        box = cv2.boxPoints(rect)
        box = np.int0(box)
        
        cv2.drawContours(output, [box], 0, color, thickness)
        
        if label:
            center = (int(rect[0][0]), int(rect[0][1]))
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            font_thickness = 1
            
            (text_width, text_height), _ = cv2.getTextSize(
                label, font, font_scale, font_thickness
            )
            
            text_x = center[0] - text_width // 2
            text_y = center[1] - text_height - 5
            
            cv2.putText(
                output,
                label,
                (text_x, text_y),
                font,
                font_scale,
                color,
                font_thickness
            )
        
        return output
