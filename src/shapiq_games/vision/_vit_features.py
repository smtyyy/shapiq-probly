"""Frozen ViT features for full images and coalitions of aligned patch regions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self, cast

import numpy as np

from shapiq_games._base import as_bool_coalitions
from shapiq_games._optional import require

from ._batching import pad_batch
from ._fill import fill_image, filled_images
from ._preprocess import as_rgb_array
from ._region_game import resolve_removal
from ._regions import check_regions, pixel_regions, token_players
from ._token_removal import token_remover
from ._vit import VIT_MODEL_ID

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from contextlib import AbstractContextManager
    from pathlib import Path

    from numpy.typing import ArrayLike, NDArray
    from torch import Tensor
    from torch.nn import Module
    from transformers import ViTImageProcessor, ViTModel

    from shapiq.typing import CoalitionMatrix
    from shapiq_games.typing import Fill, MaskStrategy

__all__ = ["ViTRegionEncoder", "ViTRegionFeatures"]


@dataclass(frozen=True, slots=True, eq=False)
class ViTRegionFeatures:
    """An image and its coalition-to-feature mapping returned by :meth:`ViTRegionEncoder.bind`.

    Attributes:
        image: The canonical RGB ``uint8`` image before normalization.
        regions: The zero-based player of every pixel, with the shape of the image's first two axes.
        n_players: The number of regions.
        batch_size: Number of inputs per padded encoder forward pass.
        mask_strategy: The token intervention, or ``None`` for a pixel fill.
        fill: The fixed RGB replacement image, or ``None`` for a token intervention.
    """

    image: np.ndarray
    regions: np.ndarray
    n_players: int
    _hidden_size: int
    _evaluate: Callable[[CoalitionMatrix], np.ndarray]
    batch_size: int
    mask_strategy: MaskStrategy | None
    fill: np.ndarray | None

    def __call__(self, coalitions: ArrayLike) -> NDArray[np.float32]:
        """Encode each coalition's final normalized class token.

        Args:
            coalitions: A coalition vector or a matrix with one boolean column per player.

        Returns:
            Float32 features of shape ``(n_coalitions, hidden_size)``.

        Raises:
            ValueError: If any entry is not binary or the number of columns is incorrect.
        """
        values = np.asarray(coalitions)
        if (
            np.ma.is_masked(coalitions)
            or values.dtype.kind not in "biuf"
            or not np.all((values == 0) | (values == 1))
        ):
            msg = "Coalitions must contain only binary values (0 or 1)."
            raise ValueError(msg)
        masks = as_bool_coalitions(values)
        if masks.ndim != 2 or masks.shape[1] != self.n_players:
            msg = f"Expected a coalition matrix with {self.n_players} columns, got {masks.shape}."
            raise ValueError(msg)
        if len(masks) == 0:
            return np.empty((0, self._hidden_size), dtype=np.float32)
        return self._evaluate(masks).astype(np.float32, copy=False)


class ViTRegionEncoder:
    """Share one frozen ViT backbone across images and choices of region removal.

    Extract the final normalized class token, before any classifier head. Train heads on
    :meth:`encode_images` and use the same features for explanations with :meth:`bind`.
    """

    def __init__(
        self,
        model: ViTModel,
        processor: ViTImageProcessor,
        *,
        device: str = "cpu",
        batch_size: int = 16,
    ) -> None:
        """Take ownership of an initialized ViT backbone and run it in float32 evaluation mode.

        Args:
            model: The ViT backbone. Its parameters are frozen and moved to ``device`` in place.
            processor: The corresponding ViT image processor.
            device: The Torch device.
            batch_size: The fixed number of model inputs per forward pass, padding the last batch.

        Raises:
            ValueError: If the batch size is not a positive integer.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            msg = "batch_size must be a positive integer."
            raise ValueError(msg)
        self._torch = require("torch", purpose="ViT region features")
        self._device = self._torch.device(device)
        # Transformers decorates Module.to in a way that obscures its bound signature.
        backbone = cast("Module", model)
        backbone.to(device=self._device, dtype=self._torch.float32).eval()
        backbone.requires_grad_(requires_grad=False)
        self._model = model
        self._processor = processor
        self._batch_size = batch_size
        self._hidden_size = model.config.hidden_size

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = VIT_MODEL_ID,
        *,
        revision: str | None = None,
        device: str = "cpu",
        batch_size: int = 16,
    ) -> Self:
        """Load a ViT checkpoint and its processor from the same model revision.

        Args:
            model_id: The Hugging Face model ID or local checkpoint directory.
            revision: The checkpoint commit, tag, or branch. Use a commit for reproducible runs.
            device: The Torch device.
            batch_size: The fixed number of model inputs per forward pass.

        Returns:
            The frozen encoder, ready for feature extraction.
        """
        require("torch", purpose="ViT region features")
        transformers = require("transformers", purpose="ViT region features")
        processor = transformers.ViTImageProcessor.from_pretrained(model_id, revision=revision)
        model = transformers.ViTModel.from_pretrained(
            model_id, revision=revision, add_pooling_layer=False
        )
        return cls(model, processor, device=device, batch_size=batch_size)

    def _pixels(self, images: list[np.ndarray], *, resize: bool | None = None) -> Tensor:
        pixels = self._processor.preprocess(
            images, do_resize=resize, input_data_format="channels_last", return_tensors="np"
        )["pixel_values"]
        padded = np.ascontiguousarray(pad_batch(pixels, self._batch_size))
        return self._torch.as_tensor(padded, dtype=self._torch.float32, device=self._device)

    def _encode_batch(
        self, images: list[np.ndarray], *, resize: bool | None = None
    ) -> NDArray[np.float32]:
        """Return the class tokens of a single batch, excluding padding."""
        pixels = self._pixels(images, resize=resize)
        with self._torch.inference_mode(), self._autocast_disabled():
            features = self._model(pixel_values=pixels, return_dict=True).last_hidden_state
            return features[: len(images), 0].cpu().numpy()

    def encode_images(self, images: np.ndarray | Sequence[np.ndarray]) -> NDArray[np.float32]:
        """Encode whole images with the processor's resize and normalization.

        Args:
            images: An RGB batch of shape ``(n_images, height, width, 3)`` or a sequence of
                images. Individual images in a sequence can have different resolutions.

        Returns:
            Float32 features of shape ``(n_images, hidden_size)``.

        Raises:
            ValueError: If an array has no batch dimension or contains invalid images.
        """
        if isinstance(images, np.ndarray) and images.ndim != 4:
            msg = f"Expected an RGB image batch with four dimensions, got {images.shape}."
            raise ValueError(msg)
        result = np.empty((len(images), self._hidden_size), dtype=np.float32)
        for start in range(0, len(images), self._batch_size):
            chunk = [as_rgb_array(image) for image in images[start : start + self._batch_size]]
            result[start : start + len(chunk)] = self._encode_batch(chunk)
        return result

    def _autocast_disabled(self) -> AbstractContextManager[None]:
        return self._torch.autocast(device_type=self._device.type, enabled=False)

    def _encode_tokens(self, tokens: Tensor) -> Tensor:
        with self._autocast_disabled():
            hidden = self._model.encoder(tokens).last_hidden_state
            return self._model.layernorm(hidden)[:, 0]

    def bind(
        self,
        image: np.ndarray | str | Path,
        *,
        grid: tuple[int, int] | None = None,
        patch_regions: np.ndarray | None = None,
        mask_strategy: MaskStrategy | None = None,
        fill: Fill | np.ndarray | None = None,
    ) -> ViTRegionFeatures:
        """Bind an image to a token-aligned group of patches per player.

        Args:
            image: The image to explain, as an array or path.
            grid: Number of player rows and columns. Defaults to ``(3, 3)`` when no
                ``patch_regions`` are supplied.
            patch_regions: Alternative to ``grid``. An integer array with the shape of the
                native patch grid, using each player ID from zero to the maximum at least
                once. A player may cover disjoint patches. The resulting pixel regions
                reflect exactly the assigned patches.
            mask_strategy: ``"mask"`` replaces missing patches' content embeddings with zero
                while preserving position embeddings. ``"remove"`` drops missing patch tokens
                and retains the class token. If neither ``mask_strategy`` nor ``fill`` is given,
                the strategy is ``"mask"``.
            fill: A fixed replacement in image space, such as ``"blur"``. A custom fill image
                must have the canonical resized image's shape.

        Returns:
            A callable returning class-token features, with the resized image and its regions.
            Pass it to ``ImageProblyGame.from_features`` to explain a head on these features.

        Raises:
            ValueError: If the removal strategies conflict, the processor and model disagree on
                the image size, or the grid cannot be laid out on the model patches.
        """
        strategy = resolve_removal(mask_strategy, fill, default="mask")
        resized = self._processor.preprocess(
            as_rgb_array(image),
            do_rescale=False,
            do_normalize=False,
            data_format="channels_last",
            input_data_format="channels_last",
            return_tensors="np",
        )["pixel_values"]
        canonical = np.array(resized[0], dtype=np.uint8, copy=True)
        patch_embedding = self._model.embeddings.patch_embeddings
        height, width = canonical.shape[:2]
        if (height, width) != tuple(patch_embedding.image_size):
            msg = "The processor must produce the ViT backbone's configured image size."
            raise ValueError(msg)
        patch_height, patch_width = patch_embedding.patch_size
        if height % patch_height or width % patch_width:
            msg = "The ViT image size must be divisible by the patch size."
            raise ValueError(msg)
        token_shape = (height // patch_height, width // patch_width)
        if patch_regions is not None:
            if grid is not None:
                msg = "Specify either grid or patch_regions, not both."
                raise ValueError(msg)
            players = check_regions(patch_regions, canonical[::patch_height, ::patch_width])
        else:
            if grid is None:
                grid = (3, 3)
            if len(grid) != 2 or any(
                isinstance(size, bool) or not isinstance(size, int) or not 1 <= size <= axis
                for size, axis in zip(grid, token_shape, strict=True)
            ):
                msg = f"grid must give positive player rows and columns within {token_shape}."
                raise ValueError(msg)
            players = token_players(token_shape, *grid)
        regions = pixel_regions(players, (patch_height, patch_width))
        canonical.setflags(write=False)
        regions.setflags(write=False)

        if fill is not None:
            baseline = fill_image(canonical, fill).copy()
            baseline.setflags(write=False)

            def encode_filled(coalitions: CoalitionMatrix) -> np.ndarray:
                features = np.empty((len(coalitions), self._hidden_size), dtype=np.float32)
                for start in range(0, len(coalitions), self._batch_size):
                    chunk = coalitions[start : start + self._batch_size]
                    images = filled_images(canonical, regions, baseline, chunk)
                    features[start : start + len(chunk)] = self._encode_batch(
                        list(images), resize=False
                    )
                return features

            evaluate: Callable[[CoalitionMatrix], np.ndarray] = encode_filled
        else:
            pixels = self._pixels([canonical], resize=False)
            with self._torch.inference_mode(), self._autocast_disabled():
                embeddings = self._model.embeddings(pixels)[:1]
                # With zero content a missing patch contains only its position embedding.
                masked = self._model.embeddings.position_embeddings.detach()
            evaluate = token_remover(
                strategy or "mask",
                self._torch,
                embeddings,
                masked,
                players,
                self._encode_tokens,
                self._batch_size,
            )
        return ViTRegionFeatures(
            image=canonical,
            regions=regions,
            n_players=int(players.max()) + 1,
            _hidden_size=self._hidden_size,
            _evaluate=evaluate,
            batch_size=self._batch_size,
            mask_strategy=strategy,
            fill=baseline if fill is not None else None,
        )
