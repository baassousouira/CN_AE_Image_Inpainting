"""
Launches the entire project pipeline, in order, in one call:

  1. Verification of the environment (CIFAR-10 dataset, device)
  2. Naive baseline (filling by average color)
  3. Training + evaluation of the CNN AE with BatchNorm
  4. Training + evaluation of the CNN AE without BatchNorm
  5. Training + evaluation of the CNN AE without BatchNorm + combined loss
  6. Generation of the final comparative figure (all variants)

Usage:
    python main.py   # launches the entire pipeline (~10-20 minutes depending on the device)
    python main.py --skip-training  # reuses the checkpoints already present in .. /results
                                     # and only does the evaluation + the figures again (quick)

All results (checkpoints .pth, historical .json, figures .png) are
saved in .. /results, as do individual scripts.
"""

import os
import argparse
import warnings
import matplotlib
import json
import matplotlib.pyplot as plt
import numpy as np

# Non-interactive backend: essential for script plt.show()
# Individual numbers do not block execution when called from this pipeline.
matplotlib.use("Agg")
warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive.*")


import dataset
import baseline
import train as train_bn
import train_no_bn
import train_combined
import evaluate
import comparison_figure


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def checkpoint_exists(name):
    return os.path.exists(os.path.join("../results", name))


def run_pipeline(skip_training=False):
    # --- 1. Environment check ---
    section("1/6 — Environment check (dataset, device)")
    device = train_bn.get_device()
    print(f"Device used : {device}")
    train_loader, test_loader = dataset.get_dataloaders(batch_size=64, mask_size=8)
    print(f"CIFAR-10 loaded : {len(train_loader.dataset)} train / {len(test_loader.dataset)} test")

    # --- 2. Baseline naïve ---
    section("2/6 — Baseline naïve (filling by medium color)")
    baseline_metrics = baseline.compute_baseline_metrics(test_loader)
    print(f"PSNR full={baseline_metrics['psnr_full']:.2f} dB | "
          f"SSIM full={baseline_metrics['ssim_full']:.4f} | "
          f"PSNR masked={baseline_metrics['psnr_masked']:.2f} dB | "
          f"SSIM masked={baseline_metrics['ssim_masked']:.4f}")
    baseline.visualize_baseline(test_loader)

    # --- 3. CNN AE with BatchNorm ---
    section("3/6 — CNN AE with BatchNorm : training + evaluation")
    if skip_training and checkpoint_exists("ae_inpainting.pth"):
        print("Existing checkpoint found, training skipped (--skip-training).")
    else:
        train_bn.train(num_epochs=30, batch_size=64, mask_size=8, lr=1e-3)
    _evaluate_variant("bn", device, test_loader)

    # --- 4. CNN AE sans BatchNorm ---
    section("4/6 — CNN AE without BatchNorm: training + evaluation")
    if skip_training and checkpoint_exists("ae_inpainting_no_bn.pth"):
        print("Existing checkpoint found, training skipped (--skip-training).")
    else:
        train_no_bn.train_no_bn(num_epochs=30, batch_size=64, mask_size=8, lr=1e-3)
    _evaluate_variant("no_bn", device, test_loader)

    # --- 5. CNN AE sans BatchNorm + loss combinée ---
    section("5/6 — CNN AE sans BatchNorm + loss combined : training + evaluation")
    if skip_training and checkpoint_exists("ae_inpainting_combined.pth"):
        print("Existing checkpoint found, training skipped (--skip-training).")
    else:
        train_combined.train_combined(num_epochs=30, batch_size=64, mask_size=8, lr=1e-3, alpha=0.8)
    _evaluate_variant("combined", device, test_loader)

    # --- 6. Figure comparative finale ---
    section("6/6 — Generation of the final comparative figure")
    comparison_figure.main()

    section("Pipeline completed. All results are in ../results/")


def _evaluate_variant(variant, device, test_loader):
    """Reproduces the logic of the __main__ block in evaluate.py for a given variant,
    without restarting argparse (since we are called from this script, not on the command line)."""
    import torch
    import json
    from model import ConvAutoencoder
    from model_no_bn import ConvAutoencoderNoBN

    if variant == "bn":
        model = ConvAutoencoder(base_channels=32, latent_channels=128).to(device)
        checkpoint_path = "../results/ae_inpainting.pth"
        qualitative_path = "../results/qualitative_results_bn.png"
        best_worst_path = "../results/best_worst_examples_bn.png"
    elif variant == "no_bn":
        model = ConvAutoencoderNoBN(base_channels=32, latent_channels=128).to(device)
        checkpoint_path = "../results/ae_inpainting_no_bn.pth"
        qualitative_path = "../results/qualitative_results_no_bn.png"
        best_worst_path = "../results/best_worst_examples_no_bn.png"
    else:
        model = ConvAutoencoderNoBN(base_channels=32, latent_channels=128).to(device)
        checkpoint_path = "../results/ae_inpainting_combined.pth"
        qualitative_path = "../results/qualitative_results_combined.png"
        best_worst_path = "../results/best_worst_examples_combined.png"

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    metrics = evaluate.compute_metrics(model, test_loader, device)
    print(f"[{variant}] PSNR full={metrics['psnr_full']:.2f} dB | "
          f"SSIM full={metrics['ssim_full']:.4f} | "
          f"PSNR masked={metrics['psnr_masked']:.2f} dB | "
          f"SSIM masked={metrics['ssim_masked']:.4f}")

    with open(f"../results/metrics_{variant}.json", "w") as f:
        json.dump(metrics, f, indent=2)

    evaluate.visualize_results(model, test_loader, device, n_examples=6, save_path=qualitative_path)
    best, worst = evaluate.find_best_worst_examples(model, test_loader, device, n_show=3)
    evaluate.plot_best_worst(best, worst, save_path=best_worst_path)


    # --- Load baseline ---
    with open("../results/metrics_baseline.json", "r") as f:
        baseline = json.load(f)

    # --- Load BN model ---
    with open("../results/metrics_bn.json", "r") as f:
        bn = json.load(f)

    # --- Extract only the hidden area ---
    psnr = [baseline["psnr_masked"], bn["psnr_masked"]]
    ssim = [baseline["ssim_masked"], bn["ssim_masked"]]
    labels = ["Baseline naïve", "CNN AE (BN)"]

    # --- Figure PSNR ---
    plt.figure(figsize=(6,4))
    plt.bar(labels, psnr, color=["#e1f5ee", "#e6f1fb"])
    plt.ylabel("PSNR (dB)")
    plt.title("PSNR Comparison — masked area")
    plt.savefig("../results/psnr_masked_comparison.png", dpi=300)
    plt.close()

    # --- Figure SSIM ---
    plt.figure(figsize=(6,4))
    plt.bar(labels, ssim, color=["#e1f5ee", "#e6f1fb"])
    plt.ylabel("SSIM")
    plt.title("SSIM Comparison — masked area")
    plt.savefig("../results/ssim_masked_comparison.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Launch the entire project pipeline (baseline + 3 training sessions + evaluations + figures)."
    )
    parser.add_argument(
        "--skip-training", action="store_true",
        help="If the. pth checkpoints already exist in .. /results, reuse them instead of re-training."
    )
    args = parser.parse_args()

    run_pipeline(skip_training=args.skip_training)