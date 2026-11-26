from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from numpy.random import BitGenerator, Generator, RandomState, SeedSequence
from torchgeo.datasets import GeoDataset, IntersectionDataset
from torchgeo.samplers import GeoSampler, RandomPatchSampler, GriddedPatchSampler


def _rows_by_date(dataset: GeoDataset) -> list[tuple[slice, SimpleNamespace]]:
    """The index rows of a dataset, grouped by their time interval.

    Returns (time slice, view) pairs, sorted by time. A view has the rows of one time
    interval as ``index`` and the resolution of the dataset as ``res``, which is all
    that TorchGeo's spatial samplers read from a dataset (as of TorchGeo 0.10; the tests
    in tests/test_samplers.py would catch a change).
    """
    index = dataset.index
    groups: dict[tuple, list[int]] = {}
    for i, key in enumerate(zip(index.index.left, index.index.right)):
        groups.setdefault(key, []).append(i)
    return [
        (slice(left, right), SimpleNamespace(index=index.iloc[rows], res=dataset.res))
        for (left, right), rows in sorted(groups.items())
    ]


def _split_count(total: int, weights: Sequence[float]) -> list[int]:
    """Split ``total`` into whole numbers in proportion to ``weights``."""
    weights = np.asarray(weights, dtype=float)
    exact = total * weights / weights.sum()
    counts = np.floor(exact).astype(int)
    rest = total - counts.sum()
    counts[np.argsort(counts - exact, kind="stable")[:rest]] += 1
    return counts.tolist()


class DatedRandomPatchSampler(GeoSampler):
    """Patches at random locations, each read from the files of a single date.

    This sampler draws the patches of each time interval in the
    dataset's index from the footprint of that interval only, and adds the interval to
    the query, so that each patch is read from one date.

    The patches are shared between the dates in proportion to their area and shuffled.
    Files without a date in their name all have the same (unbounded) time interval, so
    a dataset without dates is sampled as with RandomPatchSampler.

    TorchGeo's ``RandomPatchSampler(...) @ RandomTimestampSampler(...)`` also reads each
    patch from one date, but draws a location over the combined footprint of all dates
    and then a random date among the files there, so the number of patches per date is
    random and areas with many dates are not sampled more. It can also pick a date whose
    files cover only part of the patch, while here each date's patches lie within that
    date's footprint. It queries the index for every patch, which is also about 5x slower.
    """

    def __init__(
        self,
        dataset: GeoDataset,
        *,
        size: tuple[float, float] | float,
        length: int | None = None,
        generator: int
        | BitGenerator
        | Generator
        | RandomState
        | SeedSequence
        | None = None,
    ) -> None:
        """
        Args:
            dataset: Dataset to sample from.
            size: Size of each patch, in pixels.
            length: Number of patches per epoch, over all dates. Defaults to about the
                number of non-overlapping patches that fit into each date's footprint.
            generator: Seed or random number generator.
        """
        self.generator = np.random.default_rng(generator)
        dates = [
            (t, view, view.index.geometry.union_all().area)
            for t, view in _rows_by_date(dataset)
        ]
        dates = [date for date in dates if date[2] > 0]
        if length is None:
            lengths = [None] * len(dates)
        else:
            lengths = _split_count(length, [area for _, _, area in dates])
        # RandomPatchSampler treats a length of 0 as "not given"
        self.samplers = [
            (
                t,
                RandomPatchSampler(
                    view, size=size, length=n, generator=self.generator
                ),
            )
            for (t, view, _), n in zip(dates, lengths)
            if n != 0
        ]
        self._length = sum(len(sampler) for _, sampler in self.samplers)

    def __iter__(self) -> Iterator[tuple[slice, slice, slice]]:
        queries = [(*xy, t) for t, sampler in self.samplers for xy in sampler]
        for i in self.generator.permutation(len(queries)):
            yield queries[i]

    def __len__(self) -> int:
        return self._length


class DatedGriddedPatchSampler(GeoSampler):
    """Patches on a regular grid, each read from the files of a single date.

    Like TorchGeo's GriddedPatchSampler, but the grid is laid over the footprint of
    each time interval in the dataset's index separately, and the interval is added
    to the query. Files of the same area from different dates are thus each sampled,
    instead of being merged into every patch (see :class:`DatedRandomPatchSampler`).
    A dataset without dates in its file names is sampled as with GriddedPatchSampler.

    For dates with the same footprint (e.g. scenes of one tile), this gives the same
    patches as TorchGeo's ``GriddedPatchSampler(...) @ SequentialTimestampSampler(...)``,
    which lays one grid over the combined footprint of all dates instead. That queries
    the index for every grid cell, which is about 5x slower than grouping it by date once.
    """

    def __init__(
        self,
        dataset: GeoDataset,
        *,
        size: tuple[float, float] | float,
        stride: tuple[float, float] | float | None = None,
    ) -> None:
        """
        Args:
            dataset: Dataset to sample from.
            size: Size of each patch, in pixels.
            stride: Distance between neighbouring patches, in pixels. Defaults to
                ``size``.
        """
        self.samplers = [
            (t, GriddedPatchSampler(view, size=size, stride=stride))
            for t, view in _rows_by_date(dataset)
        ]

    def __iter__(self) -> Iterator[tuple[slice, slice, slice]]:
        for t, sampler in self.samplers:
            for xy in sampler:
                yield (*xy, t)

    def __len__(self) -> int:
        if not hasattr(self, "_length"):
            self._length = sum(len(sampler) for _, sampler in self.samplers)
        return self._length


class FileSampler(GeoSampler):
    """Samples the full extent of each image file of a dataset.

    Meant for datasets that were split into patches beforehand, one patch per file,
    e.g. with :func:`eotorch.processing.generate_patches_from_files`. TorchGeo's
    PreChippedGeoSampler is deprecated, and its replacements sample from the combined
    area of all files, which doesn't work for separate, possibly overlapping patches.
    """

    def __init__(
        self,
        dataset: GeoDataset,
        shuffle: bool = False,
        generator: torch.Generator | None = None,
    ) -> None:
        """
        Args:
            dataset: Dataset to sample from.
            shuffle: Whether to sample the files in a new random order every epoch.
            generator: Random number generator used for shuffling.
        """
        # The index of an IntersectionDataset has a row for every overlapping pair of
        # image and label files, so use the index of the images.
        if isinstance(dataset, IntersectionDataset):
            images = dataset.datasets[0].index
            labels = dataset.datasets[1].index.union_all()
            # Image files without labels can't be read as a sample
            self.index = images[images.geometry.intersection(labels).area > 0]
        else:
            self.index = dataset.index
        self.shuffle = shuffle
        self.generator = generator

    def __iter__(self) -> Iterator[tuple[slice, slice, slice]]:
        order = range(len(self))
        if self.shuffle:
            order = torch.randperm(len(self), generator=self.generator).tolist()
        for i in order:
            xmin, ymin, xmax, ymax = self.index.geometry.iloc[i].bounds
            # The time interval tells apart files with the same footprint
            interval = self.index.index[i]
            yield (
                slice(xmin, xmax),
                slice(ymin, ymax),
                slice(interval.left, interval.right),
            )

    def __len__(self) -> int:
        return len(self.index)


@dataclass(frozen=True)
class GridSampling:
    """Sample training patches on a regular grid that covers each file.

    Args:
        overlap: Fraction of the patch size by which neighbouring patches overlap,
            from 0 (patches touch) to just below 1.
    """

    overlap: float = 0.5

    def __post_init__(self) -> None:
        if not 0 <= self.overlap < 1:
            raise ValueError(
                f"overlap must be at least 0 and below 1, got {self.overlap}."
            )


@dataclass(frozen=True)
class RandomSampling:
    """Sample training patches at random locations, newly drawn every epoch.

    Args:
        samples_per_epoch: Number of patches per epoch. If None, about the number of
            non-overlapping patches that fit into the dataset.
    """

    samples_per_epoch: int | None = None

    def __post_init__(self) -> None:
        if self.samples_per_epoch is not None and self.samples_per_epoch < 1:
            raise ValueError(
                f"samples_per_epoch must be at least 1, got {self.samples_per_epoch}."
            )


@dataclass(frozen=True)
class FileSampling:
    """Use each file as one sample, in every split (train, val, test and predict).

    For datasets that were split into patches beforehand, one patch per file, e.g.
    with :func:`eotorch.processing.generate_patches_from_files`. The patch size is
    read from the files. Training files are shuffled every epoch.
    """
