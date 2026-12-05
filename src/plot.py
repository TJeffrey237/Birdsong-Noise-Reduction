import matplotlib.pyplot as plt
import math

def compare_spectrograms(spectrograms, titles):
    """
    Display multiple spectrograms in a shared figure.

    Args:
        spectrograms: List of 2D spectrogram arrays.
        titles: Corresponding subplot titles.
    """
    if len(spectrograms) != len(titles):
        raise ValueError("Spectrograms and titles must have equal lengths.")

    rows = math.ceil(len(spectrograms) / 2)
    fig, axes = plt.subplots(
        rows, 2,
        figsize=(14, 9),
        constrained_layout=True
    )

    axes = axes.flat if hasattr(axes, "flat") else iter([axes])
    for ax, spec, title in zip(axes, spectrograms, titles):
        img = ax.imshow(
            spec,
            origin='lower',
            aspect='auto',
            cmap='magma'
        )
        ax.set_title(title)
        ax.set_xlabel("Time frames")
        ax.set_ylabel("Frequency bins")
        fig.colorbar(img, ax=ax)

    for ax in axes:
        ax.axis("off")

    plt.show()

def compare_similarity(similarity_maps, similarities, titles):
    """
    Display SSIM maps for multiple denoising techniques.

    Args:
        similarity_maps: List of 2D SSIM maps.
        similarities: Corresponding scalar SSIM scores.
        titles: Corresponding technique names.
    """
    if not (
        len(similarity_maps) == len(similarities) == len(titles)
    ):
        raise ValueError("All input lists must have equal lengths.")

    rows = math.ceil(len(similarity_maps) / 2)
    fig, axes = plt.subplots(
        rows, 2,
        figsize=(14, 9),
        constrained_layout=True
    )

    axes_flat = axes.flat if hasattr(axes, "flat") else iter([axes])
    for ax, sim_map, similarity, title in zip(
        axes_flat, similarity_maps, similarities, titles
    ):
        img = ax.imshow(
            sim_map,
            origin='lower',
            aspect='auto',
            cmap='viridis',
            vmin=-1,
            vmax=1
        )

        ax.set_title(f"{title} (SSIM: {similarity:.4f})")
        ax.set_xlabel("Time frames")
        ax.set_ylabel("Frequency bins")

        fig.colorbar(img, ax=ax)

    for ax in axes_flat:
        ax.axis("off")

    plt.show()