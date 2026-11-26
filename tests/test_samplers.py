"""Tests for the grid and random patch samplers of files with dates."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import rasterio as rst
from torchgeo import samplers

from eotorch.data import RasterDataModule, get_segmentation_dataset
from eotorch.data.samplers import (
    DatedGriddedPatchSampler,
    DatedRandomPatchSampler,
    GridSampling,
    RandomSampling,
    _split_count,
)

TEST_DATA = Path(__file__).parent / "data"
PATCH_SIZE = 32
DATES = ["20200101", "20210101"]
DATED_REGEX = r"^(?P<date>\d{8})_.*"


def _dataset(directory, dated=True):
    if dated:
        kwargs = dict(
            image_glob="*_image.tif",
            label_glob="*_label.tif",
            image_filename_regex=DATED_REGEX,
            label_filename_regex=DATED_REGEX,
            image_date_format="%Y%m%d",
            label_date_format="%Y%m%d",
        )
    else:
        kwargs = dict(image_glob="image_*.tif", label_glob="label_*.tif")
    return get_segmentation_dataset(
        images_dir=directory,
        labels_dir=directory,
        all_image_bands=("red", "green", "blue"),
        cache_size=0,
        **kwargs,
    )


@pytest.fixture
def dated_dir(tmp_path):
    """The same image on two dates, filled with the values 1 and 2."""
    for value, date in enumerate(DATES, start=1):
        with rst.open(TEST_DATA / "image_0.tif") as src:
            profile = src.profile
            data = np.full((src.count, src.height, src.width), value, src.dtypes[0])
        with rst.open(tmp_path / f"{date}_image.tif", "w", **profile) as dst:
            dst.write(data)
        label = (TEST_DATA / "label_0.tif").read_bytes()
        (tmp_path / f"{date}_label.tif").write_bytes(label)
    return tmp_path


def _values(dataset, sampler):
    """The image values of each patch of a sampler, without nodata (0).

    Patches on the edge of a grid extend beyond the files and are padded with 0.
    """
    values = []
    for q in sampler:
        image = dataset[q]["image"].numpy()
        values.append(tuple(int(v) for v in np.unique(image[image != 0])))
    return values


def test_random_patches_are_read_from_one_date(dated_dir):
    dataset = _dataset(dated_dir)
    sampler = DatedRandomPatchSampler(dataset, size=PATCH_SIZE, length=20, generator=0)
    assert len(sampler) == len(list(sampler)) == 20
    # Each patch has the values of one file; both dates are sampled, equally as
    # their footprints are the same
    assert Counter(_values(dataset, sampler)) == {(1,): 10, (2,): 10}


def test_gridded_patches_are_read_from_each_date(dated_dir):
    dataset = _dataset(dated_dir)
    sampler = DatedGriddedPatchSampler(dataset, size=PATCH_SIZE)
    one_date = samplers.GriddedPatchSampler(dataset, size=PATCH_SIZE)
    assert len(sampler) == len(list(sampler)) == 2 * len(one_date)
    assert Counter(_values(dataset, sampler)) == {
        (1,): len(one_date),
        (2,): len(one_date),
    }


@pytest.mark.parametrize("stride", [None, PATCH_SIZE // 2])
def test_gridded_patches_match_torchgeo_spatiotemporal_sampler(dated_dir, stride):
    """For dates with the same footprint, TorchGeo's spatial @ temporal composition gives
    the same patches; the dated sampler only computes them faster."""
    dataset = _dataset(dated_dir)
    torchgeo_sampler = samplers.GriddedPatchSampler(
        dataset, size=PATCH_SIZE, stride=stride
    ) @ samplers.SequentialTimestampSampler(dataset)

    def corners(sampler):
        return sorted((x.start, y.start, t.start) for x, y, t in sampler)

    assert corners(
        DatedGriddedPatchSampler(dataset, size=PATCH_SIZE, stride=stride)
    ) == corners(torchgeo_sampler)


def test_merging_dates_without_the_dated_samplers(dated_dir):
    """TorchGeo's samplers give no time, so the first date is read every time."""
    dataset = _dataset(dated_dir)
    sampler = samplers.RandomPatchSampler(dataset, size=PATCH_SIZE, length=10)
    assert set(_values(dataset, sampler)) == {(1,)}


def test_undated_dataset_is_sampled_as_by_torchgeo():
    dataset = _dataset(TEST_DATA, dated=False)
    grid = [q[:2] for q in DatedGriddedPatchSampler(dataset, size=PATCH_SIZE)]
    assert grid == list(samplers.GriddedPatchSampler(dataset, size=PATCH_SIZE))

    sampler = DatedRandomPatchSampler(dataset, size=PATCH_SIZE, length=15)
    assert len(sampler.samplers) == 1 and len(list(sampler)) == 15


@pytest.mark.parametrize(
    "sampling, n_train",
    [(RandomSampling(samples_per_epoch=12), 12), (GridSampling(), None)],
)
def test_datamodule_samples_each_date(dated_dir, sampling, n_train):
    dataset = _dataset(dated_dir)
    dm = RasterDataModule(
        train_dataset=dataset,
        val_dataset=dataset,
        batch_size=4,
        patch_size=PATCH_SIZE,
        sampling=sampling,
    )
    dm.setup("fit")
    if n_train is not None:
        assert len(dm.train_sampler) == n_train
    for sampler in (dm.train_sampler, dm.val_sampler):
        assert set(_values(dataset, sampler)) == {(1,), (2,)}


@pytest.mark.parametrize("total", [0, 1, 7, 100])
def test_split_count_adds_up(total):
    counts = _split_count(total, [3.0, 1.0, 0.5])
    assert sum(counts) == total
    assert counts == sorted(counts, reverse=True)
