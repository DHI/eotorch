from pathlib import Path

import folium
import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio as rst
from folium.plugins import Draw, MeasureControl
from folium.raster_layers import ImageOverlay
from matplotlib import cm
from mpl_toolkits.axes_grid1 import make_axes_locatable
from rasterio.plot import show
from rasterio.vrt import WarpedVRT
from rasterio.windows import get_data_window
from torchgeo.datasets import IntersectionDataset

from eotorch import utils


def _files_at(dataset, geom, interval) -> str:
    """
    Names of the files of a dataset that make up the index entry with footprint
    `geom` and time interval `interval`. For an intersection of datasets, the files
    of each dataset are joined with " + ", e.g. "image_3.tif + label_3.tif".
    """
    if hasattr(dataset, "datasets"):
        return " + ".join(_files_at(ds, geom, interval) for ds in dataset.datasets)
    index = dataset.index
    if "filepath" not in index.columns:
        return ""
    point = geom.representative_point()
    match = index.geometry.contains(point) & index.index.overlaps(interval)
    return ", ".join(sorted(Path(f).name for f in index.filepath[match]))


def _format_interval(interval) -> str:
    """Date range of an index entry, or "" for the default unbounded interval."""
    if interval.left == pd.Timestamp.min and interval.right == pd.Timestamp.max:
        return ""
    start, end = (f"{t:%Y-%m-%d}" for t in (interval.left, interval.right))
    return start if start == end else f"{start} to {end}"


def plot_dataset_index(dataset, map=None, color="olive", name=None):
    """
    Plot the boundaries of a geo dataset on a folium map.

    Args:
        dataset: The geo dataset to visualize
        map: Optional existing folium map to add to
        color: Color to use for the dataset boundaries
        name: Name to use in the layer control legend (defaults to "Dataset Boundaries")

    Returns:
        folium.Map: The map with dataset boundaries visualized
    """
    if map is None:
        map = folium.Map()
        # Assume a new map needs controls
        has_draw_control, has_measure_control = False, False
    else:
        # Check if controls already exist on the provided map
        # We will handle LayerControl separately later
        has_draw_control = any(
            isinstance(child, Draw) for child in map._children.values()
        )
        has_measure_control = any(
            isinstance(child, MeasureControl) for child in map._children.values()
        )

    # Create a feature group with a name for the legend including the color
    base_name = f"{name} ({color})" if name else f"Dataset Boundaries ({color})"
    feature_group_name = base_name

    existing_feature_group_names = [
        getattr(child, "layer_name", None)  # Use getattr for safety
        for child in map._children.values()
        if isinstance(child, folium.FeatureGroup)
    ]

    count = 1
    while feature_group_name in existing_feature_group_names:
        feature_group_name = f"{base_name} ({count})"
        count += 1

    feature_group = folium.FeatureGroup(name=feature_group_name, show=True)

    style_dict = {
        "fill": True,
        "fillColor": color,
        "fillOpacity": 0.3,
        "weight": 2,
        "opacity": 0.7,
        "color": color,
    }

    current_bounds = None
    index_gdf = dataset.index

    if index_gdf.empty:
        print(
            f"Warning: No objects found in dataset '{name}'. Skipping bounds fitting and GeoJson addition."
        )
    else:
        current_bounds = tuple(index_gdf.total_bounds)  # [minx, miny, maxx, maxy]

        rows = list(zip(index_gdf.geometry, index_gdf.index))
        footprints = gpd.GeoDataFrame(
            {"file": [_files_at(dataset, geom, interval) for geom, interval in rows]},
            geometry=index_gdf.geometry.values,
            crs=dataset.crs,
        ).to_crs(4326)
        fields, aliases = ["file"], ["File"]
        dates = [_format_interval(interval) for interval in index_gdf.index]
        if any(dates):
            footprints["date"] = dates
            fields.append("date")
            aliases.append("Date")

        folium.GeoJson(
            footprints,
            style_function=lambda _: style_dict,
            tooltip=folium.GeoJsonTooltip(fields=fields, aliases=aliases),
        ).add_to(feature_group)

    # Add the feature group to the map (even if empty, so it appears in LayerControl)
    feature_group.add_to(map)

    # Fit bounds only if we successfully added geometries
    if current_bounds:
        map_bounds = map.get_bounds()
        if map_bounds:
            map.fit_bounds(map_bounds)
        else:  # Fallback if map has no bounds yet (first dataset)
            map.fit_bounds(utils.convert_bounds(current_bounds))

    # Add Draw and Measure controls only if they are needed
    if not has_draw_control:
        Draw(
            export=True,
            draw_options={
                "polyline": False,
                "polygon": False,
                "circle": False,
                "marker": False,
                "circlemarker": False,
            },
        ).add_to(map)
    if not has_measure_control:
        MeasureControl(position="bottomleft").add_to(map)

    # Remove existing LayerControl if present, then add a new one
    # This ensures the control reflects all added layers
    existing_lc = None
    for key, child in list(map._children.items()):  # Iterate over a copy of items
        if isinstance(child, folium.LayerControl):
            existing_lc = key
            break
    if existing_lc:
        del map._children[existing_lc]

    folium.LayerControl().add_to(map)  # Always add/re-add LayerControl

    return map


def plot_samplers_on_map(
    datasets: list,
    samplers: list,
    map=None,
    max_samples: int | None = None,
    colors: list | None = None,
    dataset_colors: list | None = None,
    dataset_names: list | None = None,
    count_labels: bool = False,
):
    """
    Visualize samplers on a folium map rather than on matplotlib plots.

    Args:
        datasets: List of datasets to visualize
        samplers: List of samplers to visualize (must match datasets length)
        map: Optional existing folium map to add to
        max_samples: Maximum number of samples to plot per dataset-sampler pair
        colors: List of colors for the samples from each dataset
        dataset_colors: List of colors for the dataset boundaries
        dataset_names: List of names to use for each dataset in the legend
        count_labels: If True, count the distribution of label pixels across samples

    Returns:
        If count_labels is False:
            folium.Map: The map with samplers visualized
        If count_labels is True:
            tuple: (folium.Map, dict) containing the map and label counts per dataset
    """
    from alive_progress import alive_it
    from torch.utils.data import DataLoader
    from torchgeo.datasets import stack_samples, unbind_samples

    if colors is None:
        colors = ["red", "green", "blue", "purple", "orange", "cadetblue", "black"]

    if dataset_colors is None:
        dataset_colors = [
            "olive",
            "darkgreen",
            "darkblue",
            "darkred",
            "darkpurple",
            "darkorange",
            "gray",
        ]

    if dataset_names is None:
        dataset_names = [f"Dataset {i + 1}" for i in range(len(datasets))]

    # Create a folium map if not provided
    map = map or folium.Map()

    # Dictionary to track label counts if requested, one dict per dataset
    label_counts_per_dataset = (
        {name: {} for name in dataset_names} if count_labels else None
    )

    # Create separate feature groups for dataset boundaries
    for i, dataset in enumerate(datasets):
        color = dataset_colors[i % len(dataset_colors)]
        name = f"{dataset_names[i]} Boundary"

        # Create a feature group for dataset boundaries
        boundary_group = folium.FeatureGroup(name=name)

        # Add dataset boundaries to the feature group
        style_dict = {"fill": False, "weight": 5, "opacity": 0.7, "color": color}

        # Add dataset boundaries without progress bar
        for _, row in dataset.index.iterrows():
            geom_bounds = row.geometry.bounds
            folium.GeoJson(
                utils.torchgeo_bb_to_shapely(geom_bounds, bbox_crs=dataset.crs),
                style_function=lambda x, style=style_dict: style,
            ).add_to(boundary_group)

        # Add the feature group to the map
        boundary_group.add_to(map)

    # Create dataloaders
    dataloaders = []

    for dataset, sampler in zip(datasets, samplers):
        dataloader = DataLoader(
            dataset,
            sampler=sampler,
            collate_fn=stack_samples,
        )
        dataloaders.append(dataloader)

    # Process each dataset and sampler
    print("Sampling bounding boxes and adding them to map...")

    for dataset_idx, (color, dataloader) in enumerate(zip(colors, dataloaders)):
        # Create a feature group for this dataset's samples
        current_dataset_name = dataset_names[dataset_idx]
        feature_group_name = f"{current_dataset_name} Samples ({colors[dataset_idx]})"
        sample_group = folium.FeatureGroup(name=feature_group_name)

        total = (
            min(max_samples, len(samplers[dataset_idx]))
            if max_samples is not None
            else len(samplers[dataset_idx])
        )
        sample_count = 0

        # Create an iterator that will display progress
        dataloader_with_progress = alive_it(
            dataloader,
            total=total,
            title=f"Adding {feature_group_name}",
            force_tty=True,
            max_cols=100,
            # The name is bound now, as the bar may finish after the loop moved on
            finalize=lambda bar, name=feature_group_name: bar.title(f"Added {name}"),
        )

        for batch in dataloader_with_progress:
            samples = unbind_samples(batch)

            for sample in samples:
                # Create geometric representation of sample bounds
                bounds = sample["bounds"]
                poly = utils.torchgeo_bb_to_shapely(
                    bounds, bbox_crs=datasets[dataset_idx].crs
                )

                # Define style for the sample polygon
                style_function = lambda x, c=color: {
                    "fillColor": c,
                    "color": c,
                    "weight": 2,
                    "fillOpacity": 0.2,
                }

                # Add the sample polygon to the sample group
                folium.GeoJson(
                    poly,
                    style_function=style_function,
                    tooltip=f"Sample from {current_dataset_name}",
                ).add_to(sample_group)

                # Count the label values as stored in the files, without nodata
                if count_labels and "mask" in sample:
                    dataset = datasets[dataset_idx]
                    label_ds = (
                        dataset.datasets[1]
                        if isinstance(dataset, IntersectionDataset)
                        else dataset
                    )
                    labels = label_ds.values_as_in_files(sample["mask"])
                    labels = labels[~utils.is_nodata(labels, label_ds.nodata_value)]
                    dataset_label_counts = label_counts_per_dataset[
                        current_dataset_name
                    ]
                    for value, count in zip(*np.unique(labels, return_counts=True)):
                        dataset_label_counts[value] = (
                            dataset_label_counts.get(value, 0) + count
                        )

                sample_count += 1

                # Check if we've reached the maximum sample count for this dataset
                if max_samples is not None and sample_count >= max_samples:
                    break

            # Break out of batch loop if max_samples reached for this dataset
            if max_samples is not None and sample_count >= max_samples:
                break

        # Add the sample feature group to the map
        sample_group.add_to(map)

    # Fit the map to all datasets, in WGS84 (EPSG:4326) for folium
    all_bounds = [
        dataset.index.to_crs("EPSG:4326").total_bounds
        for dataset in datasets
        if not dataset.index.empty
    ]
    if all_bounds:
        bounds = np.array(all_bounds)  # rows of (minx, miny, maxx, maxy)
        min_x, min_y = bounds[:, :2].min(axis=0)
        max_x, max_y = bounds[:, 2:].max(axis=0)
        # folium expects (lat, lon), which is (y, x)
        map.fit_bounds(bounds=((min_y, min_x), (max_y, max_x)))

    # Always add the layer control
    folium.LayerControl().add_to(map)

    Draw(
        export=True,
        draw_options={
            "polyline": False,
            "polygon": False,
            "circle": False,
            "marker": False,
            "circlemarker": False,
        },
    ).add_to(map)
    MeasureControl(position="bottomleft").add_to(map)

    if count_labels:
        return map, label_counts_per_dataset
    else:
        return map


def plot_class_raster(
    tif_file_path: str | Path,
    ax: plt.Axes = None,
    class_mapping: dict[int, str] | None = None,
    colormap=cm.tab20,
    data_window_only: bool = False,
    **kwargs,
) -> plt.Axes:  # Return the axes object
    """
    Plot the first band of a raster: classes with a legend, or continuous values,
    e.g. of regression, with a colorbar. Manages figure creation and display.
    """
    show_plot = False
    if ax is None:
        _, ax = plt.subplots()
        show_plot = True

    with rst.open(tif_file_path) as src:
        plot_numpy_array(
            src.read(1),
            ax=ax,
            class_mapping=class_mapping,
            nodata_value=src.nodata,
            colormap=colormap,
            data_window_only=data_window_only,
            **kwargs,
        )

    if show_plot:
        plt.show()

    return ax  # Return the axes object used for plotting


def stretch_rgb(
    image: np.ndarray,
    nodata: float | None = 0,
    percentiles: tuple[float, float] = (2, 98),
) -> np.ndarray:
    """Stretch an image (bands, height, width) for display, leaving out nodata pixels.

    Each band is stretched linearly between the given percentiles of its valid pixels
    and clipped to [0, 1], so that nodata pixels and a few extreme pixels (e.g. clouds
    or sun glint) don't compress the contrast of the rest. Pixels where all bands are
    ``nodata``, or any band is NaN, are made transparent.

    Args:
        image: Image of shape (bands, height, width), usually its RGB bands. A single
            band is shown in grey.
        nodata: Value of pixels without data, may be NaN. None treats every pixel as
            valid. Defaults to 0.
        percentiles: Lower and upper percentile of the stretch. (0, 100) stretches
            between the minimum and maximum. Defaults to (2, 98).

    Returns:
        RGBA image of shape (height, width, 4) with values in [0, 1], for imshow.
    """
    image = np.asarray(image, dtype="float64")
    if image.ndim != 3:
        raise ValueError(f"Expected an image of shape (bands, height, width), got {image.shape}.")
    if len(image) == 1:
        image = np.repeat(image, 3, axis=0)

    valid = ~(utils.is_nodata(image, nodata).all(axis=0) | np.isnan(image).any(axis=0))
    rgb = np.zeros((*image.shape[1:], len(image)))
    for i, band in enumerate(image):
        values = band[valid]
        if not values.size:
            continue
        low, high = np.percentile(values, percentiles)
        rgb[..., i] = np.clip((band - low) / (high - low if high > low else 1.0), 0, 1)
    rgb = np.nan_to_num(rgb)
    return np.dstack([rgb, valid.astype("float64")])


def plot_numpy_array(
    array: np.ndarray,
    ax: plt.Axes = None,
    class_mapping: dict[int, str] | None = None,
    nodata_value: float | None = None,
    colormap=cm.tab20,
    data_window_only: bool = False,
    nodata_color: str = "black",
    **kwargs,
):
    """
    Plot a numpy array with class labels onto a given Axes object.

    Args:
        array: The input array to plot
        ax: Matplotlib axes to plot on.
        class_mapping: Dictionary mapping class values to their string labels
        nodata_value: Value to treat as no data, may be NaN. If None, treat as no nodata.
        colormap: Matplotlib colormap to use for data values
        data_window_only: If True, crops to non-nodata region
        nodata_color: Color to use for the nodata value.
        **kwargs: Additional arguments for rasterio's show function
    """
    if ax is None:
        _, ax = plt.subplots()

    if nodata_value is not None:
        array = np.ma.masked_array(array, mask=utils.is_nodata(array, nodata_value))

    if data_window_only and nodata_value is not None:
        window = get_data_window(array)  # the window of the unmasked pixels
        plot_array = array[utils.window_to_np_idc(window)]
    else:
        plot_array = array

    nodata_present = nodata_value is not None and bool(plot_array.mask.any())

    # Get unique values present in the data (excluding nodata if applicable)
    data_values = np.unique(
        plot_array.compressed() if nodata_value is not None else plot_array.ravel()
    ).tolist()

    # Determine min/max class values based *only* on data values and mapping
    potential_data_values = set(data_values)
    if class_mapping:
        potential_data_values.update(
            k for k in class_mapping if nodata_value is None or k != nodata_value
        )

    numeric_data_values = {
        v
        for v in potential_data_values
        if isinstance(v, (int, float, np.integer, np.floating))
    }

    cmap = plt.get_cmap(colormap).copy()
    if nodata_value is not None:
        cmap.set_bad(color=nodata_color)  # Set nodata color only if nodata exists

    if not numeric_data_values:
        # Handle case with only nodata or empty array
        norm = None
        # Plot showing only nodata color or blank if no nodata
        show(plot_array, ax=ax, cmap=cmap, vmin=-1, vmax=0, **kwargs)

    else:
        min_val = min(numeric_data_values)
        max_val = max(numeric_data_values)

        # Use BoundaryNorm for discrete data (int values) and Normalize for continuous data
        if all(isinstance(v, (int, np.integer)) for v in numeric_data_values):
            # For discrete data (classification)
            bounds = np.arange(min_val - 0.5, max_val + 1.5)
            if len(bounds) < 2:
                bounds = np.array([min_val - 0.5, min_val + 0.5])
            n_classes = len(bounds) - 1
            if n_classes > cmap.N:
                # More classes than colors in the colormap, e.g. tab20 has 20
                cmap = plt.get_cmap("turbo", n_classes).with_extremes(bad=nodata_color)
            norm = plt.matplotlib.colors.BoundaryNorm(bounds, cmap.N)
        else:
            # For continuous data (regression)
            norm = plt.matplotlib.colors.Normalize(vmin=min_val, vmax=max_val)

        show(plot_array, ax=ax, cmap=cmap, norm=norm, **kwargs)

    # --- Legend Handling ---
    legend_patches = []
    effective_class_mapping = {}
    if class_mapping:
        effective_class_mapping.update(
            {
                k: v
                for k, v in class_mapping.items()
                if nodata_value is None or k != nodata_value
            }
        )

    for v in data_values:
        if v not in effective_class_mapping:
            effective_class_mapping[v] = str(v)

    # For continuous data, create a colorbar instead of discrete legend patches
    is_continuous = not all(
        isinstance(v, (int, np.integer)) for v in numeric_data_values
    )

    if is_continuous:
        # For continuous data (regression), position colorbar without resizing axes
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    else:
        # For discrete data, create legend patches
        present_data_values = sorted(
            {v for v in data_values if isinstance(v, (int, np.integer))}
        )

        if norm:
            for i in present_data_values:
                if isinstance(norm, plt.matplotlib.colors.BoundaryNorm):
                    if i >= norm.boundaries[0] and i < norm.boundaries[-1]:
                        color = cmap(norm(i))
                        label = effective_class_mapping.get(i, str(i))
                        legend_patches.append(mpatches.Patch(color=color, label=label))
                else:
                    color = cmap(norm(i))
                    label = effective_class_mapping.get(i, str(i))
                    legend_patches.append(mpatches.Patch(color=color, label=label))

        if nodata_present:  # Add nodata legend only if it was actually present
            legend_patches.append(mpatches.Patch(color=nodata_color, label="No Data"))

        if legend_patches:
            ax.legend(
                handles=legend_patches,
                bbox_to_anchor=(1.05, 1),
                loc=2,
                borderaxespad=0.0,
            )


def plot_label_distribution(
    label_counts_per_dataset: dict[str, dict], class_mapping: dict | None = None
) -> None:
    """Show a pie chart of the label pixel counts of each dataset.

    Each class has the same color in all pie charts.
    """
    counts_per_dataset = {
        name: counts for name, counts in label_counts_per_dataset.items() if counts
    }
    if not counts_per_dataset:
        print("No labels found in datasets.")
        return

    all_classes = sorted(set().union(*counts_per_dataset.values()))
    colors = list(mcolors.TABLEAU_COLORS.values())
    class_colors = {c: colors[i % len(colors)] for i, c in enumerate(all_classes)}
    class_mapping = class_mapping or {}

    n_datasets = len(counts_per_dataset)
    _, axes = plt.subplots(1, n_datasets, figsize=(n_datasets * 6, 6), squeeze=False)
    for ax, (name, counts) in zip(axes[0], counts_per_dataset.items()):
        ax.pie(
            list(counts.values()),
            labels=[class_mapping.get(c, f"Class {c}") for c in counts],
            colors=[class_colors[c] for c in counts],
            autopct=_percentage_and_count(total=sum(counts.values())),
            startangle=90,
        )
        ax.axis("equal")
        ax.set_title(f"Label Distribution - {name}")
    plt.tight_layout()
    plt.show()


def _percentage_and_count(total: int):
    """Label of a pie chart wedge, e.g. "25.0%\n(1,000)"."""

    def label(percentage: float) -> str:
        return f"{percentage:.1f}%\n({round(percentage * total / 100):,})"

    return label


def plot_samples(
    dataset,
    n: int = 3,
    patch_size: int = 256,
    show_filepaths: bool = False,
    nodata: float | None = 0,
):
    """Plot n random samples of a dataset, leaving out samples without data.

    A sample is left out if all its image pixels are ``nodata``, or all its labels are
    the nodata value of the label dataset.

    Args:
        dataset: Dataset with a ``plot`` method, e.g. from get_segmentation_dataset.
        n: Number of samples to plot.
        patch_size: Size of the samples, in pixels.
        show_filepaths: If True, show the files of each sample as its title.
        nodata: Image value of pixels without data, may be NaN. These pixels are
            shown transparent and left out of the contrast stretch. None keeps samples
            whatever their image values. Defaults to 0.
    """
    assert hasattr(dataset, "plot"), "Dataset must have a plot method"
    # The labels of a dataset of images and labels are in its second dataset
    label_ds = (
        dataset.datasets[1] if isinstance(dataset, IntersectionDataset) else dataset
    )

    def is_empty(sample: dict) -> bool:
        if "image" in sample and utils.is_nodata(sample["image"].numpy(), nodata).all():
            return True
        if "mask" in sample:
            labels = label_ds.values_as_in_files(sample["mask"])
            return bool(utils.is_nodata(labels, label_ds.nodata_value).all())
        return False

    # Sample a random patch from a random file. TorchGeo's RandomPatchSampler samples
    # from the combined area of all files shrunk by half a patch, which leaves nothing
    # to sample from files that are about the size of a patch.
    rng = np.random.default_rng()
    width, height = patch_size * dataset.res[0], patch_size * dataset.res[1]
    samples = []
    for _ in range(100):
        try:
            row = rng.integers(len(dataset.index))
            xmin, ymin, xmax, ymax = dataset.index.geometry.iloc[row].bounds
            x = rng.uniform(xmin, max(xmin, xmax - width))
            y = rng.uniform(ymin, max(ymin, ymax - height))
            sample = dataset[x : x + width, y : y + height]
            if is_empty(sample):
                continue
            samples.append(sample)
            if len(samples) == n:
                break
        except IndexError:
            continue

    if not samples:
        print("No valid samples found.")
        return

    for i, sample in enumerate(samples):
        # Only image plots take the image nodata value
        image_kwargs = {"image_nodata": nodata} if "image" in sample else {}
        dataset.plot(sample, show_filepaths=show_filepaths, **image_kwargs)
        if isinstance(dataset, IntersectionDataset):
            plt.suptitle(f"Sample {i + 1}")
        else:
            if not show_filepaths:
                plt.title(f"Sample {i + 1}")
        plt.show()


def label_map(label_file_paths: str | list, map: folium.Map = None):
    """
    Visualize label maps on a folium map.

    Args:
        label_file_paths: List of paths to label files
        map: Optional existing folium map to add to

    Returns:
        folium.Map: The map with label maps visualized
    """
    map = map or folium.Map()

    if not isinstance(label_file_paths, list):
        label_file_paths = [label_file_paths]

    # Keep track of bounds
    bounds_list = []

    # Pre-compute the colormap once - using tab20 which has good color distinction for categorical data
    # Create a static dictionary for faster lookup
    tab20_colors = {}
    for i in range(20):
        # Pre-compute and store as RGB float values
        tab20_colors[i] = [float(c) for c in cm.tab20(i / 20.0)[:3]]

    # Fast lookup colormap function
    def fast_colormap(x):
        return tab20_colors[int(x) % 20]

    # Process files in a single loop
    for label_file_path in label_file_paths:
        with (
            rst.open(label_file_path) as src,
            WarpedVRT(src, crs="EPSG:4326") as vrt,
        ):
            bounds = utils.convert_bounds(vrt.bounds)
            array = vrt.read(1)

        # Store bounds for map fitting
        bounds_list.append(bounds)

        # Create overlay and add to map in one step
        ImageOverlay(
            image=array,
            bounds=bounds,
            colormap=fast_colormap,
            opacity=0.7,
            name=Path(label_file_path).name,
            mercator_project=True,
        ).add_to(map)

    # Calculate map bounds if we have any overlays
    if bounds_list:
        min_lat = min(bounds[0][0] for bounds in bounds_list)
        max_lat = max(bounds[1][0] for bounds in bounds_list)
        min_lon = min(bounds[0][1] for bounds in bounds_list)
        max_lon = max(bounds[1][1] for bounds in bounds_list)
        map.fit_bounds(bounds=((min_lat, min_lon), (max_lat, max_lon)))

    # Add controls
    folium.LayerControl().add_to(map)
    Draw(
        export=True,
        draw_options={
            "polyline": False,
            "polygon": False,
            "circle": False,
            "marker": False,
            "circlemarker": False,
        },
    ).add_to(map)
    MeasureControl(position="bottomleft").add_to(map)

    return map
