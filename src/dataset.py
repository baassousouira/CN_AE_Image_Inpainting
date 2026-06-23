"""
Loading of CIFAR-10 and generating centered mask boxes for inpainting

Self-supervised learning = we do not download any label/annotation of mask
Mask is generated automatically from the image itself
-> we hide an area and the network has to reconstruct it from the rest of the image
"""
### IMPORTS
import ssl
ssl._create_default_https_context = ssl._create_unverified_context  # fix SSL Mac

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.transforms as transforms

MASK_SIZE = 8
IMG_SIZE = 32
BATCH_SIZE = 64
NUM_WORKERS = 0
ROOT = "./data"

"""
    Creates a centered square mask.

    Returns a tensor (1, H, W) with:
      - 0 where the image is hidden (the area to be inpainted)
      - 1 where the image is visible (known)
"""
def centered_mask(img_size=IMG_SIZE, mask_size=MASK_SIZE): #img: 32x32 and mask:8x8
    mask = torch.ones((1, img_size, img_size))
    start = (img_size - mask_size) // 2
    end = start + mask_size
    mask[:, start:end, start:end] = 0
    return mask

def get_mask(centered=True):
    if centered:
        return centered_mask(img_size=IMG_SIZE, mask_size=MASK_SIZE)

class InpaintingCIFAR10(Dataset):
    def __init__(self, root=ROOT, train=True, mask_size=MASK_SIZE, img_size=IMG_SIZE):
        self.mask_size = mask_size
        self.img_size = img_size

        # Normalization in [-1, 1] (common practice for AEs with Tanh output)
        normalization = transforms.Compose([transforms.ToTensor(), #[0,1]
                                            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]) #[-1,1]
        
        self.base_dataset = torchvision.datasets.CIFAR10(
            root=root, train=train, download=True, transform=normalization
        )

        # Fixed and centered mask (the same for all images for the begining)
        self.mask = get_mask(centered=True)
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        img, _ = self.base_dataset[idx] # we ignore the label CIFAR_10 class
        mask = self.mask # (1, H, W), broadcast on 3 canals

        masked_img = img * mask # hide the area with 0

        return {
            "image": img,               # complete original image
            "masked_img": masked_img,   # input of network
            "mask": mask                # 1= visible, 0 = hidden
        }

def get_dataloaders(root=ROOT, batch_size=BATCH_SIZE, mask_size=MASK_SIZE, img_size=IMG_SIZE, num_workers=NUM_WORKERS):
    train_dataset = InpaintingCIFAR10(root=ROOT, train=True, mask_size=MASK_SIZE, img_size=IMG_SIZE)
    test_dataset = InpaintingCIFAR10(root=ROOT, train=False, mask_size=MASK_SIZE, img_size=IMG_SIZE)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers)

    return train_loader, test_loader

if __name__ == "__main__":
    train_loader, test_loader = get_dataloaders(batch_size=8, mask_size=MASK_SIZE)
    batch = next(iter(train_loader))

    print("Image shape                  :", batch['image'].shape)
    print("Masked image shape           :", batch["masked_img"].shape)
    print("Mask shape                   :", batch["mask"].shape)
    print("Unique values of mask        :", torch.unique(batch["mask"]))
    print(f"\nNumber of train images    : {len(train_loader.dataset)}")
    print(f"\nNumber of test images     : {len(test_loader.dataset)}")