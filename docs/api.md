# API

```{eval-rst}

Import Harpy as::

    import harpy as hp

.. module:: harpy
```

## Spatial bounds

```{eval-rst}

.. currentmodule:: harpy

.. autosummary::
    :toctree: generated

    SpatialBounds
```

## Metadata

Read the metadata that readers record for the coordinate systems they write, find the coordinate
system with Harpy metadata of an element and its pixel size, and validate that metadata against its
rules.

```{eval-rst}

.. currentmodule:: harpy

.. autosummary::
    :toctree: generated

    get_coordinate_system_metadata
    get_element_coordinate_system
    get_element_microns_per_pixel
    validate_coordinate_system_metadata
```

## I/O

```{eval-rst}

.. module:: harpy.io
.. currentmodule:: harpy

```

### SpatialData stores

Read existing SpatialData Zarr stores.

```{eval-rst}

.. autosummary::
    :toctree: generated

    io.read_zarr
```

### Platform-specific import

Import platform-specific data, with related configuration and validation helpers.

```{eval-rst}

.. autosummary::
    :toctree: generated

    io.CosmxSample
    io.cosmx
    io.add_cosmx_samples
    io.validate_cosmx_store
    io.assign_cosmx_fovs
    io.phenocycler
    io.macsima
    io.merscope
    io.xenium
    io.visium
    io.visium_hd
    io.stratamap
```

### Transcript readers

Read transcript coordinates from generic or platform-specific files.

```{eval-rst}

.. autosummary::
    :toctree: generated

    io.read_transcripts
    io.read_resolve_transcripts
    io.read_merscope_transcripts
    io.read_stereoseq_transcripts
```

### Helpers

```{eval-rst}

.. autosummary::
    :toctree: generated

    io.convert_to_zarr_2
```

## Image

Operations on image and labels elements.

```{eval-rst}

.. module:: harpy.im
.. currentmodule:: harpy

.. autosummary::
    :toctree: generated

    im.add_image
    im.add_labels
    im.get_dataarray
    im.map_image
    im.tiling_correction
    im.enhance_contrast
    im.normalize
    im.percentile
    im.min_max_filtering
    im.gaussian_filtering
    im.transcript_density
    im.combine
    im.segment
    im.cellpose_callable
    im.instanseg_callable
    im.add_grid_labels
    im.expand_labels
    im.align_labels
    im.map_labels
    im.filter_labels
    im.merge_labels
    im.match_labels_to_reference
    im.rasterize
    im.pixel_clustering_preprocess
    im.flowsom
```

## Shape

Operations on shapes (polygons) elements.

```{eval-rst}

.. module:: harpy.sh
.. currentmodule:: harpy

.. autosummary::
    :toctree: generated

    sh.vectorize
    sh.add_shapes
    sh.filter_shapes
    sh.create_voronoi_boundaries
```

## Table

Operations on table (`AnnData` object) elements.

```{eval-rst}

.. module:: harpy.tb
.. currentmodule:: harpy

```

(table-io)=

### I/O

For AnnData tables in SpatialData Zarr stores, see the
[storage contracts (developer documentation)](development/storage.md) for details on
reading modes, update scopes, overwrite guarantees, and storage-backed references.

#### Reading

```{eval-rst}

.. autosummary::
    :toctree: generated

    tb.io.read_table
    tb.io.read_table_components
```

#### Writing directly to storage

These functions update the Zarr store without changing tables attached to an
in-memory `SpatialData` object.

```{eval-rst}

.. autosummary::
    :toctree: generated

    tb.io.write_table
    tb.io.write_table_updates
    tb.io.write_table_components
    tb.io.write_table_components_by_region
    tb.io.delete_table_components
```

#### Updating SpatialData tables

These functions update tables attached to `SpatialData` and also persist the
changes when it is backed by a Zarr store.

```{eval-rst}

.. autosummary::
    :toctree: generated

    tb.io.add_table
    tb.io.add_table_updates
    tb.io.add_table_components
    tb.io.add_table_components_by_region
    tb.io.remove_table_components
```

### Preprocessing

Normalisations that scanpy does not provide, and the QC metrics of a table's
count matrices, per class. Like `scanpy.pp`, they change an `AnnData` table in
place, in memory or lazy; write the results back with
`tb.io.add_table_updates` or `tb.io.write_table_updates`, with
`overwrite=True` for the stored `obs` and `var`.

```{eval-rst}

.. autosummary::
    :toctree: generated

    tb.pp.normalize_by_size
    tb.pp.normalize_by_quantile
    tb.pp.calculate_qc_metrics
```

### Plotting

Plots of the numeric `.obs` and `.var` columns of an `AnnData` table, such as
the QC metrics of `scanpy.pp.calculate_qc_metrics`. Like `scanpy.pl`, they take
the table, for example `sdata.tables["table"]`.

```{eval-rst}

.. autosummary::
    :toctree: generated

    tb.pl.histogram
    tb.pl.histograms
    tb.pl.scatter
```

### Canonical centers

Centers of a table's label instances, stored in `obsm["spatial_canonical"]`
for exchange with downstream packages. `tb.aggregate_points` writes them with
the table; see [canonical-center interoperability](development/canonical_centers.md) for
the contract.

```{eval-rst}

.. autosummary::
    :toctree: generated

    tb.add_canonical_centers
    tb.canonical_centers.validate_canonical_centers
    tb.canonical_centers.CanonicalMetadata
    tb.canonical_centers.CanonicalRegionMetadata
    tb.canonical_centers.CANONICAL_OBSM_KEY
    tb.canonical_centers.SPATIAL_COORDINATES_KEY
    tb.canonical_centers.CANONICAL_AXES
    tb.canonical_centers.CANONICAL_SCHEMA_VERSION
    tb.canonical_centers.CANONICAL_ALGORITHM_VERSION
```

### Building tables

```{eval-rst}

.. autosummary::
    :toctree: generated

    tb.aggregate_points
    tb.aggregate_image
    tb.bin_counts
    tb.add_regionprops
    tb.add_feature_matrix
    tb.featurize
    tb.validate_table
    tb.concat
```

### Instance images

```{eval-rst}

.. autosummary::
    :toctree: generated

    tb.extract_instances
    tb.ZarrIterableInstances
    tb.ZarrDataLoader
```

### Analysis

```{eval-rst}

.. autosummary::
    :toctree: generated

    tb.score_genes
    tb.score_genes_iter
    tb.nhood_kmeans
    tb.cluster_intensity
    tb.cluster_intensity_SOM
    tb.spatial_pixel_neighbors
    tb.cell_clustering_preprocess
    tb.flowsom
    tb.weighted_channel_expression
```

## Points

Operations on points (`Dask` `DataFrame` object) elements.

```{eval-rst}

.. module:: harpy.pt
.. currentmodule:: harpy

.. autosummary::
    :toctree: generated

    pt.add_points
    pt.add_feature_panel
    pt.validate_points
```

## Externals

External integrations.

```{eval-rst}

.. module:: harpy.externals
.. currentmodule:: harpy

.. autosummary::
    :toctree: generated

    externals.ilastik.run_object_classification
```

## Quality Control

Quality control functions.

### Images

```{eval-rst}

.. module:: harpy.qc
.. currentmodule:: harpy.qc

.. autosummary::
    :toctree: generated

    image_histogram
```

### Segmentation

```{eval-rst}

.. currentmodule:: harpy.qc

.. autosummary::
    :toctree: generated

    segmentation_coverage
    segmentation_histogram
```

### Tables

```{eval-rst}

.. currentmodule:: harpy.qc

.. autosummary::
    :toctree: generated

    summarize_table
    summarize_table_by_feature
    table_histogram
    table_histograms
    obs_scatter
    instance_histogram
    instance_histogram_by_feature
    instance_scatter
```

#### Summary result types

```{eval-rst}

.. currentmodule:: harpy.qc

.. autosummary::
    :toctree: generated

    TableSummary
    FeatureTableSummary
    TableSummaryMetadata
```

### Points

```{eval-rst}

.. currentmodule:: harpy.qc

.. autosummary::
    :toctree: generated

    summarize_points
    summarize_points_by_feature
    point_retention
    spatial_bin_histogram
    spatial_bin_histogram_by_feature
```

#### Summary result types

```{eval-rst}

.. currentmodule:: harpy.qc

.. autosummary::
    :toctree: generated

    PointsSummary
    FeaturePointsSummary
    PointsSummaryMetadata
    SpatialBinSummary
    FeatureSpatialBinSummary
```

## Plotting

Plotting functions.

### General plots

```{eval-rst}

.. module:: harpy.pl
.. currentmodule:: harpy.pl

.. autosummary::
    :toctree: generated

    plot_sdata
    plot_sdata_genes
    plot_instance_density
```

### Proteomics plots

```{eval-rst}

.. currentmodule:: harpy.pl

.. autosummary::
    :toctree: generated

    cluster_intensity_heatmap

    pixel_clusters
    pixel_clusters_heatmap

    snr_ratio
    group_snr_ratio
    snr_clustermap
    signal_clustermap
    clustermap
```

### Transcriptomics plots

```{eval-rst}

.. currentmodule:: harpy.pl

.. autosummary::
    :toctree: generated

    plot_points_density
```

## Aggregation

Per-instance statistics of labels and image intensities, from Dask arrays.

```{eval-rst}

.. module:: harpy.aggregation
.. currentmodule:: harpy

.. autosummary::
    :toctree: generated

    aggregation.MomentAggregator
    aggregation.DistributionAggregator
```

## Utils

Utility functions.

```{eval-rst}

.. module:: harpy.utils
.. currentmodule:: harpy

.. autosummary::
    :toctree: generated

    utils.Featurizer
    utils.kronos_embedding
    utils.bounding_box_query
```

## Datasets

Dataset loaders.

```{eval-rst}

.. module:: harpy.datasets
.. currentmodule:: harpy

.. autosummary::
    :toctree: generated

    datasets.cluster_blobs
    datasets.multisample_blobs
    datasets.pixie_example
    datasets.macsima_example
    datasets.macsima_colorectal_carcinoma
    datasets.macsima_colorectal_carcinoma_course
    datasets.macsima_tonsil
    datasets.codex_example
    datasets.mibi_example
    datasets.vectra_example
    datasets.resolve_example
    datasets.merscope_mouse_liver
    datasets.xenium_human_lung_cancer
    datasets.xenium_human_ovarian_cancer
    datasets.xenium_human_ovarian_cancer_course
    datasets.visium_hd_example
    datasets.visium_hd_example_custom_binning
    datasets.get_registry
    datasets.get_spatialdata_registry
```
