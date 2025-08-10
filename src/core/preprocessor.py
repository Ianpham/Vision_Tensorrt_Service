import cv2
import numpy as np

from typing import Union, List
import albumentations as A
from torchvision.transforms import Compose, Resize, Normalize, ToTensor, ColorJitter, 
from albumentations.pytorch import ToTensorV2

class ImagePreprocessor:
    def __init__(
            self,
            input_size: tuple = (224,224),
            mean: List[float] = [0.485, 0.456, 0.406],
            std: List[float] = [0.229, 0.224, 0.255],
    ):
        self.input_size = input_size
        self.mean = np.array(mean)
        self.std = np.array(std)


        self.transform = Compose([
            Resize(input_size[0],input_size[1]),
            Normalize(mean= mean, std= std),
            ToTensor()
        ])

    def preprocess(self, image: Union[np.ndarray, str]) -> np.ndarray:
        """ Preprocess single image"""

        if isinstance(image, str):
            image = cv2.imread(image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # apply transform
        transformed = self.transform(image)

        return transformed["image"].numpy()
    
    def preprocess_batch(self, images: List[Union[np.ndarray, str]]) -> np.ndarray:

        """Preprocess batch of images"""

        processed = []
        for image in images:
            processed.append(self.preprocess(image))

        return np.stack(processed, axis = 0)
    
    
