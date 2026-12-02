import astropy.units as u
import numpy as np
from numba import njit

__all__ = [
    "load_DL2_data_MC",
    "load_DL2_data",
    "load_DL2_data_RF",
    "load_true_shower_parameters",
]


def _resolve_dl2_table(h5file, subpath: str, task: str, reco_method: str, tel_suffix: str = ""):
    """Return (table_path, column_prefix) supporting CTLearn >=0.12 and legacy layouts."""
    tel_part = f"/{tel_suffix}" if tel_suffix else ""
    if reco_method == "CTLearn":
        v12_candidates = {
            "type": [("particle_type", "CTLearnClassifier")],
            "energy": [("energy", "CTLearnRegressor")],
            "geometry": [
                ("geometry", "CTLearnSkyReconstructor"),
                ("geometry", "CTLearnCameraReconstructor"),
            ],
        }.get(task, [])
        for group, prefix in v12_candidates:
            path = f"dl2/event/{subpath}/{group}/{prefix}{tel_part}"
            if path in h5file:
                return path, prefix
    legacy_group = "classification" if task == "type" else task
    legacy_path = f"dl2/event/{subpath}/{legacy_group}/{reco_method}{tel_part}"
    if legacy_path in h5file:
        return legacy_path, reco_method
    return None, None


def _read_pointing_table(input_file, subarray_string: str, tel_id_string: str):
    import h5py
    from ctapipe.io import read_table

    primary = f"dl1/monitoring/{subarray_string}/pointing"
    if tel_id_string:
        primary = f"{primary}/{tel_id_string}"
    target = primary
    with h5py.File(input_file, "r") as h5f:
        if primary not in h5f:
            if "dl1/monitoring/subarray/pointing" in h5f:
                target = "dl1/monitoring/subarray/pointing"
            elif "dl1/monitoring/telescope/pointing" in h5f and len(h5f["dl1/monitoring/telescope/pointing"]) > 0:
                first_tel = sorted(h5f["dl1/monitoring/telescope/pointing"].keys())[0]
                target = f"dl1/monitoring/telescope/pointing/{first_tel}"
    return read_table(input_file, target)


def _stack_pointing(table, pointing):
    """Horizontally stack compatible pointing columns without colliding on key columns."""
    extra_pt = pointing[[c for c in pointing.colnames if c not in table.colnames]]
    if len(extra_pt.colnames) == 0:
        return table
    if len(extra_pt) == len(table):
        from astropy.table import hstack

        return hstack([table, extra_pt])
    if len(extra_pt) == 1:
        from astropy.table import hstack, Table

        repeated = Table({c: np.repeat(extra_pt[c], len(table)) for c in extra_pt.colnames})
        return hstack([table, repeated])
    return table


def _prepare_dl2_inputs(input_file, DL2DataProcessor):
    """Resolve pointing table, DL2 table paths, and optional DL1 parameters path."""
    import h5py

    tel_id = DL2DataProcessor.telescope_id
    if isinstance(tel_id, (list, tuple, np.ndarray)):
        tel_id = tel_id[0]
    reco_method = DL2DataProcessor.reconstruction_method
    tel = f"tel_{tel_id:03d}"

    pointing = _read_pointing_table(input_file, "telescope", tel)
    pointing.sort("time")
    with h5py.File(input_file, "r") as h5f:
        table_paths = {
            key: p
            for key, task in (("classification", "type"), ("energy", "energy"), ("geometry", "geometry"))
            if (p := _resolve_dl2_table(h5f, "subarray", task, reco_method)[0]) is not None
        }
        dl1_path = f"dl1/event/telescope/parameters/{tel}"
        if dl1_path in h5f and not isinstance(DL2DataProcessor.telescope_id, (list, tuple, np.ndarray)):
            table_paths["dl1"] = dl1_path
        lengths = {k: len(h5f[p]) for k, p in table_paths.items()}
    return pointing, reco_method, table_paths, lengths


def load_DL2_data_MC(input_file, tel_id=None):
    import h5py
    from astropy.table import hstack, join
    from ctapipe.io import read_table

    subarray_string = "subarray" if tel_id is None else "telescope"
    tel_id_string = "" if tel_id is None else f"tel_{tel_id:03d}"
    pointing = _read_pointing_table(input_file, subarray_string, tel_id_string)
    key_tel = "" if tel_id is None else "tel_"

    dl2_tables = []
    with h5py.File(input_file, "r") as h5f:
        resolved = [
            (task, col, *_resolve_dl2_table(h5f, subarray_string, task, "CTLearn", tel_id_string))
            for task, col in (("type", "prediction"), ("energy", "energy"), ("geometry", "alt"))
        ]

    for task, col, table_path, prefix in resolved:
        if table_path is None:
            print(f"{task.title()} table not found for {subarray_string} ({tel_id_string or 'subarray'})")
            continue
        table = read_table(input_file, table_path)
        if len(dl2_tables) == 0:
            table = _stack_pointing(table, pointing)
        table = table[~np.isnan(table[f"{prefix}_{key_tel}{col}"])]
        dl2_tables.append(table)

    if dl2_tables:
        dl2 = dl2_tables[0]
        for table in dl2_tables[1:]:
            dl2 = join(dl2, table, keys=["obs_id", "event_id"])
        return dl2
    raise ValueError("No DL2 tables found")


def load_true_shower_parameters(input_file):
    from ctapipe.io import read_table

    true_shower_parameters = read_table(input_file, "simulation/event/subarray/shower")
    return true_shower_parameters


@njit
def compute_diff(arr):
    n = len(arr)
    diff = np.empty(n, dtype=arr.dtype)
    diff[0] = 0  # Assuming the first difference is 0
    for i in range(1, n):
        diff[i] = arr[i] - arr[i - 1]
    return diff


def load_DL2_data_chunked(input_file, DL2DataProcessor, chunk_size=10000):
    """Load DL2 data in chunks to avoid memory issues."""
    from astropy.table import join, vstack
    from ctapipe.io import read_table

    pointing, _, table_paths, lengths = _prepare_dl2_inputs(input_file, DL2DataProcessor)
    tables_info = {
        k: {"path": p, "length": lengths[k]}
        for k, p in table_paths.items()
        if lengths[k] > 0
    }
    if not tables_info:
        raise ValueError("No DL2 tables found")
    
    # Use the maximum length among available tables
    max_length = max(info['length'] for info in tables_info.values())
    num_chunks = (max_length + chunk_size - 1) // chunk_size
    print(f"Processing {max_length} events in {num_chunks} chunks of {chunk_size}")
    
    dl2_chunks = []
    
    for chunk_idx in range(num_chunks):
        start = chunk_idx * chunk_size
        stop = min((chunk_idx + 1) * chunk_size, max_length)
        print(f"Processing chunk {chunk_idx + 1}/{num_chunks} (rows {start}-{stop})")
        
        chunk_tables = []
        
        # Load each available table chunk
        for table_name, info in tables_info.items():
            if start >= info["length"]:
                continue
            chunk_stop = min(stop, info["length"])
            try:
                if table_name == "dl1":
                    chunk_table = read_table(input_file, info["path"], start=start, stop=chunk_stop)[
                        ["obs_id", "event_id", "hillas_intensity"]
                    ]
                else:
                    chunk_table = read_table(input_file, info["path"], start=start, stop=chunk_stop)
                
                if len(chunk_tables) == 0:
                    chunk_tables.append(chunk_table)
                else:
                    # Join with previous tables
                    chunk_tables[0] = join(chunk_tables[0], chunk_table, keys=["obs_id", "event_id"])
            except Exception as e:
                print(f"Error loading {table_name} chunk: {e}")
                continue
        
        if chunk_tables:
            chunk_dl2 = chunk_tables[0]
            dl2_chunks.append(chunk_dl2)
    
    if not dl2_chunks:
        raise ValueError("No data chunks could be processed")
    
    # Combine all chunks first
    print("Combining chunks...")
    dl2 = vstack(dl2_chunks)
    
    # Now sort and add pointing data more efficiently
    dl2.sort("event_id")
    
    # Add pointing data by joining on obs_id or using a more memory-efficient method
    # Instead of hstack, we'll add pointing columns manually to avoid broadcasting issues
    print("Adding pointing data...")
    if "obs_id" in pointing.colnames:
        n_events = len(dl2)
        pointing_cols = {}
        for col_name in pointing.colnames:
            if col_name != "obs_id":
                col = pointing[col_name]
                if hasattr(col, "unit") and col.unit is not None:
                    pointing_cols[col_name] = np.full(n_events, np.nan) * col.unit
                elif hasattr(col, "jd"):
                    from astropy.time import Time

                    pointing_cols[col_name] = Time(np.zeros(n_events), format="jd", scale=col.scale)
                else:
                    pointing_cols[col_name] = np.full(n_events, np.nan, dtype=col.dtype)

        for obs_id in np.unique(dl2["obs_id"]):
            pointing_mask = pointing["obs_id"] == obs_id
            if np.any(pointing_mask):
                pointing_row = pointing[pointing_mask][0]
                dl2_mask = dl2["obs_id"] == obs_id
                for col_name in pointing_cols:
                    pointing_cols[col_name][dl2_mask] = pointing_row[col_name]
        for col_name, col_data in pointing_cols.items():
            dl2[col_name] = col_data
    else:
        dl2 = _stack_pointing(dl2, pointing)
    
    dl2.sort("time")

    print("Computing time differences...")
    t_diff = compute_diff(dl2["time"].to_value("unix"))
    dl2["delta_t"] = t_diff
    
    print(f"Loaded {len(dl2)} events total")
    return dl2


def load_DL2_data(input_file, DL2DataProcessor, use_chunking=False, chunk_size=10000):
    """Load DL2 data with optional chunking for memory efficiency."""
    if use_chunking:
        return load_DL2_data_chunked(input_file, DL2DataProcessor, chunk_size)

    from astropy.table import join
    from ctapipe.io import read_table

    pointing, reco_method, table_paths, _ = _prepare_dl2_inputs(input_file, DL2DataProcessor)
    dl2 = None
    for key in ("classification", "energy", "geometry"):
        table_path = table_paths.get(key)
        if table_path is None:
            print(f"{key.title()} table not found for {reco_method}/")
            continue
        print(table_path)
        part = read_table(input_file, table_path)
        dl2 = join(dl2, part, keys=["obs_id", "event_id"]) if dl2 is not None else part

    if "dl1" in table_paths:
        dl1 = read_table(input_file, table_paths["dl1"])[
            ["obs_id", "event_id", "hillas_intensity"]
        ]
        dl2 = join(dl2, dl1, keys=["obs_id", "event_id"]) if dl2 is not None else dl1
    elif dl2 is None:
        raise ValueError("No DL2 tables found")

    dl2.sort("event_id")
    dl2 = _stack_pointing(dl2, pointing)
    dl2.sort("time")

    print("Computing time differences...")
    dl2["delta_t"] = compute_diff(dl2["time"].to_value("unix"))
    print(f"Loaded {len(dl2)} events")
    return dl2


def load_DL2_data_RF(input_file, DL2DataProcessor):
    path = "subarray" if DL2DataProcessor.stereo else "telescope"
    from ctapipe.io import read_table

    dl2 = read_table(input_file, f"dl2/event/{path}/parameters/LST_LSTCam")

    useful_cols = [
        "obs_id",
        "event_id",
        "intensity",
        "alt_tel",
        "az_tel",
        "dragon_time",
        "delta_t",
        "reco_energy",
        "reco_alt",
        "reco_az",
        "gammaness",
    ]

    dl2 = dl2[dl2["event_type"] == 32]
    dl2 = dl2[useful_cols]
    dl2.rename_column("intensity", "hillas_intensity")
    dl2.rename_column("alt_tel", "altitude")
    dl2.rename_column("az_tel", "azimuth")
    dl2.rename_column("dragon_time", "time")
    dl2.rename_column("reco_energy", "RF_tel_energy")
    dl2.rename_column("reco_alt", "RF_tel_alt")
    dl2.rename_column("reco_az", "RF_tel_az")
    dl2.rename_column("gammaness", "RF_tel_prediction")

    dl2["altitude"] = dl2["altitude"] * u.rad
    dl2["azimuth"] = dl2["azimuth"] * u.rad
    dl2["RF_tel_energy"] = dl2["RF_tel_energy"] * u.TeV
    dl2["RF_tel_alt"] = dl2["RF_tel_alt"] * u.rad
    dl2["RF_tel_az"] = dl2["RF_tel_az"] * u.rad
    dl2["delta_t"] = dl2["delta_t"] * u.s
    dl2 = dl2[dl2["hillas_intensity"] > 50]
    return dl2
