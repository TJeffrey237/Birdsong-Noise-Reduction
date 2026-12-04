import matplotlib.pyplot as plt

def compare_spectrograms(spectrograms, titles):
    """
    Display multiple spectrograms in a shared figure.

    Args:
        spectrograms: List of 2D spectrogram arrays.
        titles: Corresponding subplot titles.
    """
    if len(spectrograms) != len(titles):
        raise ValueError("Spectrograms and titles must have equal lengths.")

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 9),
        constrained_layout=True
    )

    for ax, spec, title in zip(axes.flat, spectrograms, titles):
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

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 9),
        constrained_layout=True
    )

    for ax, sim_map, similarity, title in zip(
        axes.flat, similarity_maps, similarities, titles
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

    plt.show()