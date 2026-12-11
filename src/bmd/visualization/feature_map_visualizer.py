import torch
import matplotlib.pyplot as plt
import numpy as np
from typing import Union, Optional, Tuple, List
import math
import seaborn as sns

def visualize_feature_maps(
    feature_maps: torch.Tensor,
    title: str = "Feature Maps",
    max_channels: int = 16,
    figsize: Optional[Tuple[int, int]] = None,
    cmap: str = 'viridis',
    save_path: Optional[str] = None,
    normalize: bool = True
) -> None:
    """
    Visualize feature maps from convolutional layers.
    
    Args:
        feature_maps (torch.Tensor): Feature maps with shape [1, c, h, w] or [c, h, w]
        title (str): Title for the plot
        max_channels (int): Maximum number of channels to display
        figsize (Tuple[int, int], optional): Figure size. If None, calculated automatically
        cmap (str): Colormap for visualization
        save_path (str, optional): Path to save the visualization
        normalize (bool): Whether to normalize each feature map individually
    """
    
    # Handle different input shapes
    if feature_maps.dim() == 4:
        # Shape: [b, c, h, w] - remove batch dimension
        if feature_maps.shape[0] != 1:
            raise ValueError(f"Expected batch size 1, got {feature_maps.shape[0]}")
        feature_maps = feature_maps.squeeze(0)  # [c, h, w]
    elif feature_maps.dim() == 3:
        # Shape: [c, h, w] - already correct
        pass
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got {feature_maps.dim()}D")
    
    # Convert to numpy and move to CPU if needed
    if isinstance(feature_maps, torch.Tensor):
        feature_maps = feature_maps.detach().cpu().numpy()
    
    num_channels, height, width = feature_maps.shape
    
    # Limit the number of channels to display
    channels_to_show = min(num_channels, max_channels)
    
    # Calculate grid dimensions
    cols = min(4, channels_to_show)
    rows = math.ceil(channels_to_show / cols)
    
    # Calculate figure size if not provided
    if figsize is None:
        figsize = (cols * 3, rows * 3)
    
    # Create subplot
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    fig.suptitle(f"{title} - Showing {channels_to_show}/{num_channels} channels", fontsize=14)
    
    # Handle single subplot case
    if channels_to_show == 1:
        axes = [axes]
    elif rows == 1:
        axes = axes if hasattr(axes, '__iter__') else [axes]
    else:
        axes = axes.flatten()
    
    for i in range(channels_to_show):
        feature_map = feature_maps[i]
        
        # Normalize if requested
        if normalize:
            fmap_min, fmap_max = feature_map.min(), feature_map.max()
            if fmap_max > fmap_min:
                feature_map = (feature_map - fmap_min) / (fmap_max - fmap_min)
        
        # Plot the feature map
        im = axes[i].imshow(feature_map, cmap=cmap, aspect='auto')
        axes[i].set_title(f'Channel {i}', fontsize=10)
        axes[i].axis('off')
        
        # Add colorbar for each subplot
        plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)
    
    # Hide unused subplots
    for i in range(channels_to_show, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    
    # Save if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature map visualization saved to: {save_path}")
    
    plt.show()


def visualize_feature_maps_grid(
    feature_maps: torch.Tensor,
    title: str = "Feature Maps Grid",
    channels_per_row: int = 8,
    figsize: Optional[Tuple[int, int]] = None,
    cmap: str = 'viridis',
    save_path: Optional[str] = None,
    normalize: bool = True,
    show_stats: bool = False
) -> None:
    """
    Visualize feature maps in a compact grid format.
    
    Args:
        feature_maps (torch.Tensor): Feature maps with shape [1, c, h, w] or [c, h, w]
        title (str): Title for the plot
        channels_per_row (int): Number of channels to display per row
        figsize (Tuple[int, int], optional): Figure size
        cmap (str): Colormap for visualization
        save_path (str, optional): Path to save the visualization
        normalize (bool): Whether to normalize each feature map individually
        show_stats (bool): Whether to show statistics for each channel
    """
    
    # Handle different input shapes
    if feature_maps.dim() == 4:
        if feature_maps.shape[0] != 1:
            raise ValueError(f"Expected batch size 1, got {feature_maps.shape[0]}")
        feature_maps = feature_maps.squeeze(0)
    elif feature_maps.dim() != 3:
        raise ValueError(f"Expected 3D or 4D tensor, got {feature_maps.dim()}D")
    
    # Convert to numpy
    if isinstance(feature_maps, torch.Tensor):
        feature_maps = feature_maps.detach().cpu().numpy()
    
    num_channels, height, width = feature_maps.shape
    
    # Calculate grid dimensions
    rows = math.ceil(num_channels / channels_per_row)
    cols = min(num_channels, channels_per_row)
    
    if figsize is None:
        figsize = (cols * 2, rows * 2)
    
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    fig.suptitle(f"{title} - {num_channels} channels ({height}x{width})", fontsize=14)
    
    # Handle single subplot case
    if num_channels == 1:
        axes = [axes]
    elif rows == 1:
        axes = axes if hasattr(axes, '__iter__') else [axes]
    else:
        axes = axes.flatten()
    
    for i in range(num_channels):
        feature_map = feature_maps[i]
        
        # Calculate statistics
        if show_stats:
            mean_val = np.mean(feature_map)
            std_val = np.std(feature_map)
            min_val = np.min(feature_map)
            max_val = np.max(feature_map)
        
        # Normalize if requested
        if normalize:
            fmap_min, fmap_max = feature_map.min(), feature_map.max()
            if fmap_max > fmap_min:
                feature_map = (feature_map - fmap_min) / (fmap_max - fmap_min)
        
        # Plot
        axes[i].imshow(feature_map, cmap=cmap, aspect='auto')
        
        if show_stats:
            axes[i].set_title(f'Ch{i}\nμ={mean_val:.2f}, σ={std_val:.2f}', fontsize=8)
        else:
            axes[i].set_title(f'Ch{i}', fontsize=8)
        
        axes[i].axis('off')
    
    # Hide unused subplots
    for i in range(num_channels, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature map grid saved to: {save_path}")
    
    plt.show()


def visualize_feature_maps_summary(
    feature_maps: torch.Tensor,
    title: str = "Feature Maps Summary",
    figsize: Tuple[int, int] = (15, 5),
    save_path: Optional[str] = None
) -> None:
    """
    Create a summary visualization showing statistics across all feature maps.
    
    Args:
        feature_maps (torch.Tensor): Feature maps with shape [1, c, h, w] or [c, h, w]
        title (str): Title for the plot
        figsize (Tuple[int, int]): Figure size
        save_path (str, optional): Path to save the visualization
    """
    
    # Handle input shapes
    if feature_maps.dim() == 4:
        if feature_maps.shape[0] != 1:
            raise ValueError(f"Expected batch size 1, got {feature_maps.shape[0]}")
        feature_maps = feature_maps.squeeze(0)
    elif feature_maps.dim() != 3:
        raise ValueError(f"Expected 3D or 4D tensor, got {feature_maps.dim()}D")
    
    if isinstance(feature_maps, torch.Tensor):
        feature_maps = feature_maps.detach().cpu().numpy()
    
    num_channels, height, width = feature_maps.shape
    
    # Calculate statistics for each channel
    channel_means = np.mean(feature_maps, axis=(1, 2))
    channel_stds = np.std(feature_maps, axis=(1, 2))
    channel_mins = np.min(feature_maps, axis=(1, 2))
    channel_maxs = np.max(feature_maps, axis=(1, 2))
    
    # Create summary plots
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    fig.suptitle(f"{title} - {num_channels} channels ({height}x{width})", fontsize=14)
    
    # Plot 1: Channel statistics
    x = np.arange(num_channels)
    axes[0].plot(x, channel_means, 'b-', label='Mean', alpha=0.7)
    axes[0].fill_between(x, channel_means - channel_stds, channel_means + channel_stds, 
                        alpha=0.3, label='±1 std')
    axes[0].plot(x, channel_mins, 'r--', alpha=0.5, label='Min')
    axes[0].plot(x, channel_maxs, 'g--', alpha=0.5, label='Max')
    axes[0].set_xlabel('Channel')
    axes[0].set_ylabel('Value')
    axes[0].set_title('Channel Statistics')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Activation histogram
    all_activations = feature_maps.flatten()
    axes[1].hist(all_activations, bins=50, alpha=0.7, density=True)
    axes[1].set_xlabel('Activation Value')
    axes[1].set_ylabel('Density')
    axes[1].set_title('Activation Distribution')
    axes[1].grid(True, alpha=0.3)
    
    # Plot 3: Average feature map
    avg_feature_map = np.mean(feature_maps, axis=0)
    im = axes[2].imshow(avg_feature_map, cmap='viridis', aspect='auto')
    axes[2].set_title('Average Feature Map')
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature map summary saved to: {save_path}")
    
    plt.show()


def visualize_feature_vector(
    feature_vector: torch.Tensor,
    title: str = "Feature Vector",
    figsize: Tuple[int, int] = (12, 6),
    show_top_k: Optional[int] = None,
    cmap: str = 'viridis',
    save_path: Optional[str] = None,
    group_size: Optional[int] = None
) -> None:
    """
    Visualize a feature vector with multiple representation views.
    
    Args:
        feature_vector (torch.Tensor): 1D or 2D tensor [features] or [1, features]
        title (str): Title for the plot
        figsize (Tuple[int, int]): Figure size
        show_top_k (int, optional): Highlight top-k largest absolute values
        cmap (str): Colormap for visualization
        save_path (str, optional): Path to save the visualization
        group_size (int, optional): Group features for better visualization
    """
    
    # Handle input shapes
    if feature_vector.dim() == 2:
        if feature_vector.shape[0] != 1:
            raise ValueError(f"Expected batch size 1, got {feature_vector.shape[0]}")
        feature_vector = feature_vector.squeeze(0)
    elif feature_vector.dim() != 1:
        raise ValueError(f"Expected 1D or 2D tensor, got {feature_vector.dim()}D")
    
    if isinstance(feature_vector, torch.Tensor):
        feature_vector = feature_vector.detach().cpu().numpy()
    
    num_features = len(feature_vector)
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(f"{title} - {num_features} features", fontsize=14)
    
    # Plot 1: Line plot of feature values
    x = np.arange(num_features)
    axes[0, 0].plot(x, feature_vector, 'b-', alpha=0.7, linewidth=1)
    axes[0, 0].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    
    if show_top_k:
        top_k_indices = np.argsort(np.abs(feature_vector))[-show_top_k:]
        axes[0, 0].scatter(top_k_indices, feature_vector[top_k_indices], 
                          c='red', s=20, zorder=5, label=f'Top-{show_top_k}')
        axes[0, 0].legend()
    
    axes[0, 0].set_xlabel('Feature Index')
    axes[0, 0].set_ylabel('Feature Value')
    axes[0, 0].set_title('Feature Values')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Histogram of feature values
    axes[0, 1].hist(feature_vector, bins=50, alpha=0.7, density=True, color='skyblue')
    axes[0, 1].axvline(x=np.mean(feature_vector), color='red', linestyle='--', 
                      label=f'Mean: {np.mean(feature_vector):.3f}')
    axes[0, 1].axvline(x=np.median(feature_vector), color='green', linestyle='--', 
                      label=f'Median: {np.median(feature_vector):.3f}')
    axes[0, 1].set_xlabel('Feature Value')
    axes[0, 1].set_ylabel('Density')
    axes[0, 1].set_title('Value Distribution')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: 2D heatmap (if grouping specified or auto-determined)
    if group_size is None:
        # Try to make a square-ish heatmap
        sqrt_n = int(np.sqrt(num_features))
        if sqrt_n * sqrt_n == num_features:
            rows, cols = sqrt_n, sqrt_n
        else:
            # Find factors close to square root
            factors = []
            for i in range(1, int(np.sqrt(num_features)) + 1):
                if num_features % i == 0:
                    factors.append((i, num_features // i))
            if factors:
                rows, cols = min(factors, key=lambda x: abs(x[0] - x[1]))
            else:
                rows, cols = 1, num_features
    else:
        cols = group_size
        rows = math.ceil(num_features / group_size)
        # Pad if necessary
        padded_size = rows * cols
        if padded_size > num_features:
            feature_vector = np.pad(feature_vector, (0, padded_size - num_features), 'constant')
    
    if rows > 1 and cols > 1:
        heatmap_data = feature_vector[:rows*cols].reshape(rows, cols)
        im = axes[1, 0].imshow(heatmap_data, cmap=cmap, aspect='auto')
        axes[1, 0].set_title('Feature Heatmap')
        plt.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04)
    else:
        # Single row heatmap
        heatmap_data = feature_vector.reshape(1, -1)
        im = axes[1, 0].imshow(heatmap_data, cmap=cmap, aspect='auto')
        axes[1, 0].set_title('Feature Heatmap (1D)')
        plt.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04)
    
    axes[1, 0].set_xlabel('Feature Group')
    axes[1, 0].set_ylabel('Feature Group')
    
    # Plot 4: Statistics summary
    stats_text = f"""Statistics Summary:
    Shape: {feature_vector.shape}
    Mean: {np.mean(feature_vector):.4f}
    Std: {np.std(feature_vector):.4f}
    Min: {np.min(feature_vector):.4f}
    Max: {np.max(feature_vector):.4f}
    L1 Norm: {np.sum(np.abs(feature_vector)):.4f}
    L2 Norm: {np.sqrt(np.sum(feature_vector**2)):.4f}
    Sparsity: {np.sum(np.abs(feature_vector) < 1e-6) / len(feature_vector):.2%}
    """
    
    axes[1, 1].text(0.1, 0.5, stats_text, transform=axes[1, 1].transAxes,
                   fontsize=10, verticalalignment='center', fontfamily='monospace')
    axes[1, 1].axis('off')
    axes[1, 1].set_title('Statistics')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature vector visualization saved to: {save_path}")
    
    plt.show()


def visualize_attention_weights(
    attention_weights: torch.Tensor,
    title: str = "Attention Weights",
    figsize: Tuple[int, int] = (10, 8),
    save_path: Optional[str] = None,
    head_idx: Optional[int] = None
) -> None:
    """
    Visualize attention weights from transformer layers.
    
    Args:
        attention_weights (torch.Tensor): Attention weights [batch, heads, seq_len, seq_len] 
                                        or [heads, seq_len, seq_len] or [seq_len, seq_len]
        title (str): Title for the plot
        figsize (Tuple[int, int]): Figure size
        save_path (str, optional): Path to save the visualization
        head_idx (int, optional): Specific head to visualize (for multi-head attention)
    """
    
    if isinstance(attention_weights, torch.Tensor):
        attention_weights = attention_weights.detach().cpu().numpy()
    
    # Handle different input shapes
    if attention_weights.ndim == 4:
        # [batch, heads, seq_len, seq_len]
        if attention_weights.shape[0] != 1:
            raise ValueError(f"Expected batch size 1, got {attention_weights.shape[0]}")
        attention_weights = attention_weights.squeeze(0)  # [heads, seq_len, seq_len]
    
    if attention_weights.ndim == 3:
        # [heads, seq_len, seq_len]
        num_heads, seq_len, _ = attention_weights.shape
        
        if head_idx is not None:
            if head_idx >= num_heads:
                raise ValueError(f"Head index {head_idx} out of range [0, {num_heads-1}]")
            # Visualize specific head
            plt.figure(figsize=figsize)
            plt.imshow(attention_weights[head_idx], cmap='Blues', aspect='auto')
            plt.colorbar(label='Attention Weight')
            plt.title(f"{title} - Head {head_idx}")
            plt.xlabel('Key Position')
            plt.ylabel('Query Position')
        else:
            # Visualize all heads
            cols = min(4, num_heads)
            rows = math.ceil(num_heads / cols)
            
            fig, axes = plt.subplots(rows, cols, figsize=figsize)
            fig.suptitle(f"{title} - {num_heads} Attention Heads", fontsize=14)
            
            if num_heads == 1:
                axes = [axes]
            elif rows == 1:
                axes = axes if hasattr(axes, '__iter__') else [axes]
            else:
                axes = axes.flatten()
            
            for i in range(num_heads):
                im = axes[i].imshow(attention_weights[i], cmap='Blues', aspect='auto')
                axes[i].set_title(f'Head {i}', fontsize=10)
                axes[i].set_xlabel('Key Position')
                axes[i].set_ylabel('Query Position')
                plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)
            
            # Hide unused subplots
            for i in range(num_heads, len(axes)):
                axes[i].axis('off')
    
    elif attention_weights.ndim == 2:
        # [seq_len, seq_len] - single attention matrix
        plt.figure(figsize=figsize)
        plt.imshow(attention_weights, cmap='Blues', aspect='auto')
        plt.colorbar(label='Attention Weight')
        plt.title(title)
        plt.xlabel('Key Position')
        plt.ylabel('Query Position')
    
    else:
        raise ValueError(f"Expected 2D, 3D, or 4D attention weights, got {attention_weights.ndim}D")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Attention weights visualization saved to: {save_path}")
    
    plt.show()


def reconstruct_patches_from_transformer(
    patches: torch.Tensor,
    patch_size: Tuple[int, int],
    image_size: Tuple[int, int],
    title: str = "Reconstructed Patches",
    figsize: Tuple[int, int] = (15, 10),
    max_patches: Optional[int] = None,
    save_path: Optional[str] = None,
    normalize: bool = True
) -> torch.Tensor:
    """
    Reconstruct and visualize patches from a Vision Transformer.
    
    Args:
        patches (torch.Tensor): Patch embeddings [batch, num_patches, patch_dim] or [num_patches, patch_dim]
        patch_size (Tuple[int, int]): Size of each patch (height, width)
        image_size (Tuple[int, int]): Original image size (height, width)
        title (str): Title for the plot
        figsize (Tuple[int, int]): Figure size
        max_patches (int, optional): Maximum number of patches to visualize
        save_path (str, optional): Path to save the visualization
        normalize (bool): Whether to normalize patch values for display
        
    Returns:
        torch.Tensor: Reconstructed image tensor
    """
    
    # Handle input shapes
    if patches.dim() == 3:
        if patches.shape[0] != 1:
            raise ValueError(f"Expected batch size 1, got {patches.shape[0]}")
        patches = patches.squeeze(0)  # [num_patches, patch_dim]
    elif patches.dim() != 2:
        raise ValueError(f"Expected 2D or 3D tensor, got {patches.dim()}D")
    
    if isinstance(patches, torch.Tensor):
        patches_np = patches.detach().cpu().numpy()
    else:
        patches_np = patches
    
    num_patches, patch_dim = patches_np.shape
    patch_h, patch_w = patch_size
    img_h, img_w = image_size
    
    # Calculate number of patches per dimension
    patches_per_h = img_h // patch_h
    patches_per_w = img_w // patch_w
    
    # Verify patch dimensions
    expected_patches = patches_per_h * patches_per_w
    if num_patches != expected_patches:
        print(f"Warning: Expected {expected_patches} patches, got {num_patches}")
        # Adjust if there's a CLS token
        if num_patches == expected_patches + 1:
            patches_np = patches_np[1:]  # Remove CLS token
            num_patches = expected_patches
            print("Removed CLS token from patches")
    
    # Determine patch channels
    patch_channels = patch_dim // (patch_h * patch_w)
    if patch_dim != patch_h * patch_w * patch_channels:
        raise ValueError(f"Patch dimension {patch_dim} doesn't match patch_size {patch_size} * channels")
    
    # Reshape patches to image patches
    patches_reshaped = patches_np.reshape(num_patches, patch_channels, patch_h, patch_w)
    
    # Reconstruct full image
    reconstructed = np.zeros((patch_channels, img_h, img_w))
    
    for i in range(patches_per_h):
        for j in range(patches_per_w):
            patch_idx = i * patches_per_w + j
            if patch_idx < num_patches:
                start_h = i * patch_h
                end_h = start_h + patch_h
                start_w = j * patch_w
                end_w = start_w + patch_w
                
                reconstructed[:, start_h:end_h, start_w:end_w] = patches_reshaped[patch_idx]
    
    # Create visualization
    if patch_channels == 1:
        # Grayscale
        fig, axes = plt.subplots(2, 2, figsize=figsize)
    else:
        # RGB or multi-channel
        fig, axes = plt.subplots(2, 3, figsize=figsize)
    
    fig.suptitle(f"{title} - {num_patches} patches ({patch_h}x{patch_w})", fontsize=14)
    
    # Plot 1: Reconstructed image
    if patch_channels == 1:
        display_img = reconstructed[0]
        if normalize:
            display_img = (display_img - display_img.min()) / (display_img.max() - display_img.min())
        axes[0, 0].imshow(display_img, cmap='gray', aspect='auto')
        axes[0, 0].set_title('Reconstructed Image')
        axes[0, 0].axis('off')
    elif patch_channels == 3:
        display_img = np.transpose(reconstructed, (1, 2, 0))
        if normalize:
            display_img = (display_img - display_img.min()) / (display_img.max() - display_img.min())
        axes[0, 0].imshow(display_img, aspect='auto')
        axes[0, 0].set_title('Reconstructed Image (RGB)')
        axes[0, 0].axis('off')
    else:
        # Multi-channel - show first channel
        display_img = reconstructed[0]
        if normalize:
            display_img = (display_img - display_img.min()) / (display_img.max() - display_img.min())
        im = axes[0, 0].imshow(display_img, cmap='viridis', aspect='auto')
        axes[0, 0].set_title(f'Reconstructed Image (Ch 0/{patch_channels})')
        axes[0, 0].axis('off')
        plt.colorbar(im, ax=axes[0, 0], fraction=0.046, pad=0.04)
    
    # Plot 2: Individual patches grid
    display_patches = min(max_patches or 16, num_patches)
    patch_cols = min(4, display_patches)
    patch_rows = math.ceil(display_patches / patch_cols)
    
    # Create subplot for patches within the main subplot
    patch_grid = axes[0, 1] if patch_channels == 1 else axes[0, 1]
    patch_grid.set_title(f'Sample Patches ({display_patches}/{num_patches})')
    patch_grid.axis('off')
    
    # Create a grid of patches
    patch_mosaic = np.zeros((patch_rows * patch_h, patch_cols * patch_w, patch_channels))
    for idx in range(display_patches):
        row = idx // patch_cols
        col = idx % patch_cols
        
        start_h = row * patch_h
        end_h = start_h + patch_h
        start_w = col * patch_w
        end_w = start_w + patch_w
        
        patch_data = patches_reshaped[idx].transpose(1, 2, 0)  # CHW -> HWC
        if normalize:
            patch_data = (patch_data - patch_data.min()) / (patch_data.max() - patch_data.min())
        
        if patch_channels == 1:
            patch_mosaic[start_h:end_h, start_w:end_w, 0] = patch_data[:, :, 0]
        else:
            patch_mosaic[start_h:end_w, start_w:end_w] = patch_data
    
    if patch_channels == 1:
        patch_grid.imshow(patch_mosaic[:, :, 0], cmap='gray', aspect='auto')
    else:
        patch_grid.imshow(patch_mosaic, aspect='auto')
    
    # Plot 3: Patch statistics
    patch_means = np.mean(patches_np, axis=1)
    patch_stds = np.std(patches_np, axis=1)
    
    stats_ax = axes[1, 0]
    x = np.arange(len(patch_means))
    stats_ax.plot(x, patch_means, 'b-', label='Mean', alpha=0.7)
    stats_ax.fill_between(x, patch_means - patch_stds, patch_means + patch_stds, 
                         alpha=0.3, label='±1 std')
    stats_ax.set_xlabel('Patch Index')
    stats_ax.set_ylabel('Value')
    stats_ax.set_title('Patch Statistics')
    stats_ax.legend()
    stats_ax.grid(True, alpha=0.3)
    
    # Plot 4: Patch activation distribution
    dist_ax = axes[1, 1]
    all_patch_values = patches_np.flatten()
    dist_ax.hist(all_patch_values, bins=50, alpha=0.7, density=True)
    dist_ax.set_xlabel('Patch Value')
    dist_ax.set_ylabel('Density')
    dist_ax.set_title('Patch Value Distribution')
    dist_ax.grid(True, alpha=0.3)
    
    # Additional plot for multi-channel
    if patch_channels > 1 and len(axes[0]) > 2:
        # Show different channels
        channel_ax = axes[0, 2]
        if patch_channels >= 3:
            # Show RGB channels separately
            fig_ch, axes_ch = plt.subplots(1, 3, figsize=(12, 4))
            for ch in range(min(3, patch_channels)):
                ch_img = reconstructed[ch]
                if normalize:
                    ch_img = (ch_img - ch_img.min()) / (ch_img.max() - ch_img.min())
                axes_ch[ch].imshow(ch_img, cmap='gray', aspect='auto')
                axes_ch[ch].set_title(f'Channel {ch}')
                axes_ch[ch].axis('off')
            plt.tight_layout()
        
        channel_ax.axis('off')
        channel_ax.set_title('See separate channel plot')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Patch reconstruction saved to: {save_path}")
    
    plt.show()
    
    return torch.from_numpy(reconstructed)


def visualize_patch_embeddings_similarity(
    patch_embeddings: torch.Tensor,
    title: str = "Patch Embedding Similarity",
    figsize: Tuple[int, int] = (10, 8),
    save_path: Optional[str] = None,
    similarity_metric: str = 'cosine'
) -> None:
    """
    Visualize similarity between patch embeddings.
    
    Args:
        patch_embeddings (torch.Tensor): Patch embeddings [num_patches, embedding_dim]
        title (str): Title for the plot
        figsize (Tuple[int, int]): Figure size
        save_path (str, optional): Path to save the visualization
        similarity_metric (str): 'cosine' or 'euclidean'
    """
    
    if patch_embeddings.dim() == 3:
        patch_embeddings = patch_embeddings.squeeze(0)
    
    if isinstance(patch_embeddings, torch.Tensor):
        embeddings = patch_embeddings.detach().cpu().numpy()
    else:
        embeddings = patch_embeddings
    
    num_patches, embed_dim = embeddings.shape
    
    # Calculate similarity matrix
    if similarity_metric == 'cosine':
        # Normalize embeddings
        embeddings_norm = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
        similarity_matrix = np.dot(embeddings_norm, embeddings_norm.T)
    elif similarity_metric == 'euclidean':
        # Calculate pairwise euclidean distances
        from scipy.spatial.distance import pdist, squareform
        distances = pdist(embeddings, metric='euclidean')
        distance_matrix = squareform(distances)
        # Convert to similarity (higher = more similar)
        similarity_matrix = 1 / (1 + distance_matrix)
    else:
        raise ValueError("similarity_metric must be 'cosine' or 'euclidean'")
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    fig.suptitle(f"{title} - {similarity_metric.title()} Similarity", fontsize=14)
    
    # Plot 1: Similarity matrix
    im = axes[0].imshow(similarity_matrix, cmap='viridis', aspect='auto')
    axes[0].set_title('Patch Similarity Matrix')
    axes[0].set_xlabel('Patch Index')
    axes[0].set_ylabel('Patch Index')
    plt.colorbar(im, ax=axes[0], label='Similarity')
    
    # Plot 2: Similarity distribution
    # Get upper triangle (excluding diagonal) for distribution
    upper_tri_indices = np.triu_indices_from(similarity_matrix, k=1)
    similarity_values = similarity_matrix[upper_tri_indices]
    
    axes[1].hist(similarity_values, bins=50, alpha=0.7, density=True)
    axes[1].axvline(x=np.mean(similarity_values), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(similarity_values):.3f}')
    axes[1].set_xlabel('Similarity Value')
    axes[1].set_ylabel('Density')
    axes[1].set_title('Pairwise Similarity Distribution')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Patch similarity visualization saved to: {save_path}")
    
    plt.show()


# Updated example usage function
def example_usage():
    """
    Example of how to use all the visualization functions.
    """
    print("=== Feature Map Visualization Examples ===")
    
    # Example 1: Conv feature maps
    conv_features = torch.randn(1, 32, 28, 28)
    print("1. Conv Feature Maps:")
    visualize_feature_maps(conv_features, title="Conv Layer Output", max_channels=8)
    
    # Example 2: Feature vector
    feature_vector = torch.randn(1, 512)
    print("\n2. Feature Vector:")
    visualize_feature_vector(feature_vector, title="FC Layer Output", show_top_k=20)
    
    # Example 3: Attention weights
    attention_weights = torch.softmax(torch.randn(1, 8, 49, 49), dim=-1)
    print("\n3. Attention Weights:")
    visualize_attention_weights(attention_weights, title="Self-Attention")
    
    # Example 4: Transformer patches
    # Simulate ViT patches: 49 patches of 16x16x3 (for 224x224 image with 32x32 patches)
    patch_embeddings = torch.randn(49, 768)  # Typical ViT-Base embedding dim
    print("\n4. Transformer Patches:")
    
    # First need to convert back to patch format (assuming 16x16x3 patches)
    patch_dim = 16 * 16 * 3  # 768 for 16x16 RGB patches
    if patch_embeddings.shape[1] != patch_dim:
        # Use a linear layer to project back to patch space (in real scenario)
        patches_raw = torch.randn(49, patch_dim)
    else:
        patches_raw = patch_embeddings
    
    reconstruct_patches_from_transformer(
        patches_raw, 
        patch_size=(16, 16), 
        image_size=(112, 112),  # 7x7 patches of 16x16
        title="ViT Patches"
    )
    
    # Example 5: Patch similarity
    print("\n5. Patch Embedding Similarity:")
    visualize_patch_embeddings_similarity(patch_embeddings, title="Patch Embeddings")


if __name__ == "__main__":
    example_usage()
