# Model coupling

mGV implements the [Basic Model Interface](https://bmi.csdms.org/) (BMI), allowing it to
be coupled to other models. The variables exposed through the BMI are set in the `[API]`
section of the configuration file:

```toml
[API]
variables = [
    "land_subsurface__runoff",
    "channel_water__volume_flow_rate",
]
```

### Grid

The model only holds the active (land) cells of the input grid (see
[Model input data](input_data.md)), so the BMI grids are `"unstructured"`: a variable's
values are a vector with one value per active cell. The grid nodes are the cell centers,
and all values are located on the nodes (`get_var_location` returns `"node"`); the grids
have no edges or faces. `get_grid_x` and `get_grid_y` give the longitude and latitude of
each cell. The cells are in the order of the input grid, with
longitude varying fastest.

Per-layer variables (names ending in `_layer_N`) have one value per cell as well, except
`soil__moisture~tile_layer_N`, which has one value per tile (their areas:
`land_tile__area_fraction`). HYLA stores the soil water per tile, not per cell. `set_value`
divides a soil moisture set per cell (`soil__moisture_layer_N`) over the tiles of the cell,
and adds up a soil moisture set per tile to the cell. A coupled model (for example MODFLOW)
that writes into these arrays directly must call `mGV.divide_moisture_over_tiles!(model)`
after writing cell values, or `mGV.aggregate_soil!(model)` after writing tile values.

Variables per snow band and vegetation type are only stored for the combinations that cover
part of a cell: the tiles. A cell has a tile for every snow band with an area fraction above
zero, and every vegetation type in it with a vegetation fraction above zero. The grid of
these variables has a node per tile. The tiles are ordered by cell (in the order above), then
snow band, then vegetation type. `get_grid_x` and `get_grid_y` give the coordinates of the
cell of each tile, and `get_grid_z` its vegetation type (the last one is bare soil).

### Units

Values are exchanged in mGV's native units, as reported by `get_var_units`. These are not
necessarily SI units: for example, runoff is in mm day⁻¹ and temperatures are in °C. The
coupling framework is responsible for converting them to the units of the other model.

## Coupling with a groundwater model (MODFLOW)

The VIC-WUR coupling with MODFLOW exchanges three variables. Their mGV counterparts are:

| VIC-WUR                              | mGV (BMI name)                                       |
| ------------------------------------ | -----------------------------------------------------|
| `OUT_DISCHARGE`                      | `channel_water__volume_flow_rate`                    |
| `OUT_GWRECHARGE`                     | `land_subsurface__runoff`                            |

### River discharge

River discharge (m³ s⁻¹) is available as `channel_water__volume_flow_rate`, which requires
`enable_routing = true`. MODFLOW only needs the river stage: its RIV package derives the
river head from the discharge using its own channel shape parameterization, and uses
that head to compute the exchange between river and aquifer.

### Groundwater recharge

mGV computes subsurface runoff (baseflow from the bottom soil layer) in the land module
and by default adds it to the total runoff (`land__runoff~total`), which feeds the river
routing. When a groundwater model handles the subsurface flow, this baseflow would be
counted twice. Disable it with:

```toml
[API]
# set the following to `true` to manually solve subsurface routing via BMI
#  with a groundwater model (e.g. MODFLOW).
external_groundwater_routing = true
```

With this setting the routing only receives the surface runoff, and the subsurface
runoff (`land_subsurface__runoff`) should be passed to the groundwater model as
recharge.

!!! note
    With `external_groundwater_routing = true` the `total_runoff` output also excludes
    the subsurface runoff.

### Groundwater abstraction

Groundwater abstraction is not implemented in mGV. Water demand and supply belong in a
human water use model, which can be added as an additional model in the coupling framework.
