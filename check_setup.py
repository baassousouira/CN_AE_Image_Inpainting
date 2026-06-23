"""
Environment check script for the inpainting project
And CIFAR-10 Train & Test Downloads
To be launched once the virtual environment is activated with : python check_setup.py
"""

import sys
import ssl

ssl._create_default_https_context = ssl._create_unverified_context

def check_imports():
    print("=== Checking the libraries ===")
    libs = ["torch", "torchvision", "numpy", "matplotlib", "skimage", "torchmetrics", "tqdm"]
    missing = []
    for lib in libs:
        try:
            __import__(lib)
            print(f"  [OK] {lib}")
        except ImportError:
            print(f"  [MISSING] {lib}")
            missing.append(lib)
    return missing


def check_device():
    import torch
    print("\n=== Cheking the device ===")
    print(f" PyTorch Version : {torch.__version__}")

    if torch.backends.mps.is_available():
        print("  -> GPU Apple (MPS) available")
        device = "mps"
    elif torch.cuda.is_available():
        print("  -> GPU CUDA available.")
        device = "cuda"
    else:
        print("  -> No GPU detected, will use CPU (slower but ok for CIFAR-10).")
        device = "cpu"
    return device


def check_cifar10():
    import torchvision
    try:
        print("\n=== CIFAR-10 Test Download ===")
        dataset = torchvision.datasets.CIFAR10(root="./data", train=True, download=True)
        print(f"  [OK] CIFAR-10 found/dounloaded. Number of images : {len(dataset)}")

        print("\n===  CIFAR-10 Train Download  ===")
        dataset = torchvision.datasets.CIFAR10(root="./data", train=False, download=True)
        print(f"  [OK] CIFAR-10 found/dounloaded. Number of images : {len(dataset)}")
    except Exception as e:
        print(f"  [ERREUR] Unable to download CIFAR-10: {e}")


if __name__ == "__main__":
    print(f"Python : {sys.version}\n")
    missing = check_imports()
    if missing:
        print(f"\n⚠️  Installs the missing libraries with:")
        print(f"    pip install {' '.join(missing)}")
        sys.exit(1)

    device = check_device()
    check_cifar10()

    print("\nEnvironment ready! ", device)