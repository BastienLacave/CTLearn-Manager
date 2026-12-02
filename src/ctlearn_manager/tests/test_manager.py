import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import pytest
import yaml
from astropy.table import QTable, Table
from astropy.time import Time
from ctapipe.io import write_table

from ctlearn_manager import CTLearnManagerProject, CTLearnModelManager
from ctlearn_manager.io.io import load_DL2_data, load_DL2_data_MC
from ctlearn_manager.utils.utils import (
    DataSample,
    ParticleType,
    get_cwl_workflow_path,
    resolve_model_path,
)


def _setup_tri(tmp_path, monkeypatch, name, framework="pytorch", stereo=True):
    cmds = []
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, **kw: cmds.append(cmd) or SimpleNamespace(returncode=0)
    )
    samples = []
    for tag, pt in (("sig", ParticleType.GAMMA_DIFFUSE), ("bg", ParticleType.PROTON)):
        d = tmp_path / tag
        d.mkdir(exist_ok=True)
        (d / f"{tag}_run1.h5").write_bytes(b"")
        s = DataSample.__new__(DataSample)
        s.__dict__.update(
            directory=str(d), pattern="*.h5", particle_type=pt,
            zenith_distance=20.0 * u.deg, azimuth=0.0 * u.deg,
            energy_range=(0.02, 20.0) * u.TeV, nsb_range=(0.0, 1.0) * u.Hz,
        )
        samples.append(s)
    proj = CTLearnManagerProject(str(tmp_path / "proj"))
    proj.create_tri_model({
        "tri_model_nickname": name,
        "direction_reco": "skydirection" if stereo else "cameradirection",
        "telescope_names": ["LST-1", "LST-2"] if stereo else ["LST-1"],
        "telescope_ids": [1, 2] if stereo else [1],
        "max_training_epochs": 5, "framework": framework, "training_samples": samples,
        "stereo": stereo, "min_telescopes": 2 if stereo else 1,
    })
    return proj.open_tri_model(name), cmds


def _write_v0(model, filename, payload=b"pt"):
    bdir = model.model_parameters_table["model_dir"][0]
    base = Path(bdir.decode() if isinstance(bdir, bytes) else bdir)
    v0 = base / f"{model.model_nickname}_v0"
    v0.mkdir(parents=True, exist_ok=True)
    (v0 / filename).write_bytes(payload)
    return base


def test_resolve_model_path_and_cwl_paths(tmp_path):
    vdir = tmp_path / "m_v0"
    vdir.mkdir()
    assert resolve_model_path(vdir, "pytorch") == vdir / "ctlearn_model.pth"
    (vdir / "ctlearn_model.keras").write_bytes(b"k")
    # PyTorch never crosses over to Keras or .cpk
    assert resolve_model_path(vdir, "pytorch") == vdir / "ctlearn_model.pth"
    pth = vdir / "ctlearn_model.pth"
    pth.write_bytes(b"pt")
    assert resolve_model_path(vdir, "pytorch") == pth

    legacy = tmp_path / "m_legacy" / "ctlearn_model.cpk"
    legacy.mkdir(parents=True)
    (legacy / "saved_model.pb").write_bytes(b"pb")
    assert resolve_model_path(legacy.parent, "keras") == legacy
    for wf in ("train_ctlearn_models.cwl", "predict_ctlearn_models.cwl", "merge_dl1.cwl"):
        assert get_cwl_workflow_path(wf).is_file()


def test_project_framework_overwrite_and_legacy_fallback(tmp_path):
    proj = CTLearnManagerProject(str(tmp_path / "proj"))
    proj.create_dummy_tri_model("demo", framework="pytorch")
    assert proj.open_tri_model("demo").framework == "pytorch"

    proj.create_dummy_tri_model("demo", framework="keras", overwrite=True)
    tri_k = proj.open_tri_model("demo")
    assert tri_k.framework == "keras" and tri_k.gammaness_key == "CTLearnClassifier_tel_prediction"

    idx_file = tri_k.project_directories.model_index_file
    tbl = QTable.read(idx_file, format="hdf5", path="demo_type/parameters")
    tbl.remove_column("framework")
    tbl.write(idx_file, format="hdf5", path="demo_type/parameters", append=True, overwrite=True)
    assert CTLearnModelManager({"model_nickname": "demo_type"}, tri_k.project_directories, load=True).framework == "keras"


@pytest.mark.parametrize("framework,expected_ext", [("keras", ".keras"), ("pytorch", ".pth")])
def test_launch_training_cwl_cli_and_epoch_extension(tmp_path, monkeypatch, framework, expected_ext):
    tri, cmds = _setup_tri(tmp_path, monkeypatch, "tri", framework=framework)
    assert tri.gammaness_key == "CTLearnClassifier_prediction"
    assert tri.reco_alt_key == "CTLearnSkyReconstructor_alt"

    override = tmp_path / "override.json"
    override.write_text(json.dumps({"DLImageReader": {"min_telescopes": 3}}))
    tri.type_model.launch_training(n_epochs=2, config_file=str(override), use_cwl=True)
    assert cmds[-1][0] == "cwltool" and "train_ctlearn_models.cwl" in cmds[-1][-2]
    cwl_in = yaml.safe_load(Path(cmds[-1][-1]).read_text())
    assert (cwl_in["framework"], cwl_in["reconstruction_task"], cwl_in["output_directory"]) == (framework, "type", "tri_type_v0")
    assert len(cwl_in["config_files"]) == 1
    cfg = json.loads(Path(cwl_in["config_files"][0]["path"]).read_text())
    assert "overwrite" not in cfg["TrainCTLearnModel"] and "output_dir" not in cfg["TrainCTLearnModel"]
    assert cfg["DLImageReader"]["min_telescopes"] == 3

    # Small valid checkpoint preserves v0 -> v1 and epoch extension updates max_training_epochs correctly
    base = _write_v0(tri.type_model, f"ctlearn_model{expected_ext}", b"ckpt")
    (base / "tri_type_v0" / "training_log.csv").write_text("epoch,loss,val_loss\n" + "".join(f"{i},0.5,0.4\n" for i in range(4)))
    assert tri.type_model.get_n_epoch_trained() == 4
    tri.type_model.launch_training(n_epochs=2, use_cwl=False)
    assert cmds[-1][0] == f"ctlearn-train-{framework}-model" and "--overwrite" not in cmds[-1]
    assert int(tri.type_model.model_parameters_table["max_training_epochs"][0]) == 6
    v1_cfg = json.loads((base / "train_config_tri_type_v1.json").read_text())
    assert v1_cfg["TrainCTLearnModel"]["model_type"] == "LoadedModel"
    assert v1_cfg["LoadedModel"]["load_model_from"].endswith(expected_ext)


def test_predict_lstchain_and_merge_cwl_cli(tmp_path, monkeypatch):
    tri, cmds = _setup_tri(tmp_path, monkeypatch, "stereo", framework="pytorch", stereo=True)
    for m in (tri.type_model, tri.energy_model, tri.direction_model):
        _write_v0(m, "ctlearn_model.pth")

    (in_dl1 := tmp_path / "in.dl1.h5").write_bytes(b"dl1")
    out_dl2 = tmp_path / "out" / "pred.dl2.h5"
    tri.predict_data(str(in_dl1), str(out_dl2), use_cwl=True)
    assert "predict_ctlearn_models.cwl" in cmds[-1][-2]
    pred_yml = yaml.safe_load(Path(cmds[-1][-1]).read_text())
    assert pred_yml["mode"] == "stereo" and pred_yml["skydirection_model"]["path"].endswith("ctlearn_model.pth")

    (proc_cfg := tmp_path / "proc.yml").write_text("{}\n")
    tri.predict_data(str(in_dl1), str(out_dl2), use_cwl=True, processing_config=str(proc_cfg), overwrite=True)
    assert "workflow_dl0_to_dl2.cwl" in cmds[-1][-2]
    assert yaml.safe_load(Path(cmds[-1][-1]).read_text())["dl1_filename"] == "pred.dl1.h5"

    with pytest.raises(ValueError, match="use_cwl=True"):
        tri.predict_data(str(in_dl1), str(out_dl2), use_cwl=False, processing_config=str(proc_cfg), overwrite=True)
    with pytest.raises(ValueError, match="cameradirection"):
        tri.predict_lstchain_data(str(in_dl1), str(out_dl2))

    tri.predict_data(str(in_dl1), str(out_dl2), use_cwl=False, overwrite=True)
    assert cmds[-1][0] == "ctlearn-predict-stereo-model"

    mc_dir = Path(tri.project_directories.get_dl2_mc_directory(ParticleType.GAMMA_POINT, 20 * u.deg, 0 * u.deg))
    mc_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("a.dl2.h5", "b.dl2.h5", "a.dl1.h5"):
        (mc_dir / fname).write_bytes(fname.encode())
    tri.merge_DL2_files(20 * u.deg, 0 * u.deg, ParticleType.GAMMA_POINT, use_cwl=True, overwrite=True)
    assert "merge_dl1.cwl" in cmds[-1][-2]
    assert len(yaml.safe_load(Path(cmds[-1][-1]).read_text())["input_files"]) == 2
    tri.merge_DL2_files(20 * u.deg, 0 * u.deg, ParticleType.GAMMA_POINT, use_cwl=False, merge_strategy="events-single-ob", overwrite=True)
    assert "--merge-strategy=events-single-ob" in cmds[-1]


def _write_synthetic_dl2(path, v12: bool):
    ev = {"obs_id": [1, 1], "event_id": [10, 11]}
    pt = Table({"time": Time([100.0, 101.0], format="unix"), "altitude": [70.0, 70.0] * u.deg, "azimuth": [0.0, 0.0] * u.deg})
    for p in ("/dl1/monitoring/subarray/pointing", "/dl1/monitoring/telescope/pointing/tel_001"):
        write_table(pt, path, p, overwrite=True)
    grp_t, p_t, p_e, p_g = (
        ("particle_type", "CTLearnClassifier", "CTLearnRegressor", "CTLearnSkyReconstructor")
        if v12 else ("classification", "CTLearn", "CTLearn", "CTLearn")
    )
    for p, cols in (
        ("/dl1/event/telescope/parameters/tel_001", {"hillas_intensity": [120.0, 150.0]}),
        (f"/dl2/event/subarray/{grp_t}/{p_t}", {f"{p_t}_prediction": [0.9, 0.2]}),
        (f"/dl2/event/subarray/energy/{p_e}", {f"{p_e}_energy": [1.2, 0.5]}),
        (f"/dl2/event/subarray/geometry/{p_g}", {f"{p_g}_alt": [70.1, 70.2], f"{p_g}_az": [0.1, 0.2]}),
    ):
        write_table(Table({**ev, **cols}), path, p, overwrite=True)


@pytest.mark.parametrize("v12", [True, False])
def test_load_dl2_v12_and_legacy(tmp_path, v12):
    _write_synthetic_dl2(f := tmp_path / f"dl2_{v12}.h5", v12=v12)
    assert len(load_DL2_data_MC(str(f))) == 2
    proc = SimpleNamespace(telescope_id=[1, 2], reconstruction_method="CTLearn")
    assert len(dl2 := load_DL2_data(str(f), proc)) == 2 and "delta_t" in dl2.colnames
    assert len(load_DL2_data(str(f), proc, use_chunking=True, chunk_size=1)) == 2
