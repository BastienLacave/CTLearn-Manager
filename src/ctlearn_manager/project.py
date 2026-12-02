import shutil
from pathlib import Path
from uuid import uuid4

from . import CTLearnModelManager, CTLearnTriModelManager, DataSample
from .utils import (
    ClusterConfiguration,
    ColorTheme,
    CTLMDirectories,
    ParticleType,
    build_cwl_command,
    get_user_confirmation,
    remove_model_from_index,
    run_command,
    set_global_theme,
)

__all__ = [
    'CTLearnManagerProject',
]


class CTLearnManagerProject:


    def __init__(self, project_directory: str, theme:ColorTheme = ColorTheme.light_theme):

        if not Path(project_directory).resolve().is_absolute():
            raise ValueError("The project directory must be an absolute path.")

        Path(project_directory).mkdir(parents=True, exist_ok=True)

        self.project_directory = project_directory
        set_global_theme(theme)

    def create_tri_model(
        self,
        tri_model_parameters: dict,
        overwrite: bool = False,
        confirm: bool = True,
    ):
        """
        Create a CTLearn model manager instance with the given parameters.
        """
        tri_model_nickname = tri_model_parameters.get("tri_model_nickname")
        tri_models_directory = Path(self.project_directory) / "models" / tri_model_nickname
        index_file = Path(self.project_directory) / "model_index.h5"
        if tri_models_directory.exists() and not overwrite:
            raise FileExistsError(
                f"TriModel {tri_model_nickname} already exists in {self.project_directory}. Use 'overwrite=True' to overwrite."
            )
        if overwrite:
            if tri_models_directory.exists() and confirm:
                get_user_confirmation(
                    prompt=f"TriModel {tri_model_nickname} already exists. Do you want to overwrite it?\n This will delete the existing model and all its data."
                )
            shutil.rmtree(tri_models_directory, ignore_errors=True)
            if index_file.exists():
                for suffix in ("type", "energy", "direction"):
                    remove_model_from_index(
                        f"{tri_model_nickname}_{suffix}",
                        str(index_file),
                        confirm=False,
                    )
        project_directories = CTLMDirectories(self.project_directory, tri_model_nickname)

        direction_reco = tri_model_parameters.get("direction_reco", "cameradirection")
        assert direction_reco in ["cameradirection", "skydirection"], (
            f"direction_reco must be one of ['cameradirection', 'skydirection']: {direction_reco}"
        )
        recos = ["type", "energy", direction_reco]
        raw_samples = tri_model_parameters.get("training_samples")
        if isinstance(raw_samples, dict):
            missing = [reco for reco in recos if reco not in raw_samples]
            if missing:
                raise KeyError(f"training_samples dict is missing required keys: {missing}")
            training_samples = [raw_samples[reco] for reco in recos]
        elif isinstance(raw_samples, list):
            training_samples = [raw_samples] * 3
        else:
            raise ValueError(
                "training_samples must be a dict keyed by task or a list of DataSample instances."
            )

        for reco, training_sample in zip(recos, training_samples):
            reco_suffix = "direction" if "direction" in reco else reco
            model_dir = getattr(project_directories, f"{reco_suffix}_model_directory")
            model_parameters = {
                "model_nickname": f"{tri_model_nickname}_{reco_suffix}",
                "model_dir": model_dir,
                "reco": reco,
                "telescope_names": tri_model_parameters.get("telescope_names"),
                "telescope_ids": tri_model_parameters.get("telescope_ids"),
                "max_training_epochs": tri_model_parameters.get("max_training_epochs"),
                "training_samples": training_sample,
                "stereo": tri_model_parameters.get("stereo"),
                "framework": tri_model_parameters.get("framework", "keras"),
                "channels": tri_model_parameters.get(
                    "channels", ["cleaned_image", "cleaned_relative_peak_time"]
                ),
                "min_telescopes": tri_model_parameters.get("min_telescopes", 1),
                "notes": tri_model_parameters.get("notes", ""),
            }
            CTLearnModelManager(model_parameters, project_directories)

    def delete_tri_model(
        self,
        tri_model_nickname: str,
        confirm: bool = True,
    ):
        """Delete an existing CTLearn tri-model and remove its index entries."""
        tri_models_directory = Path(self.project_directory) / "models" / tri_model_nickname
        if not tri_models_directory.exists():
            raise FileNotFoundError(
                f"TriModel {tri_model_nickname} does not exist in {self.project_directory}."
            )
        if confirm:
            get_user_confirmation(
                prompt=f"Are you sure you want to delete TriModel {tri_model_nickname} and all its data? This action cannot be undone."
            )
        shutil.rmtree(tri_models_directory)
        project_directories = CTLMDirectories(self.project_directory, tri_model_nickname)
        for suffix in ("type", "energy", "direction"):
            remove_model_from_index(
                f"{tri_model_nickname}_{suffix}",
                project_directories.model_index_file,
                confirm=False,
            )

    def open_tri_model(
        self,
        tri_model_nickname: str,
        cluster_configuration:ClusterConfiguration=ClusterConfiguration(),
    ):
        """
        Open an existing CTLearn model manager instance with the given nickname.
        
        Parameters:
            tri_model_nickname (str): Nickname for the model.
            cluster_configuration (dict, optional): Configuration for the cluster.
        
        Returns:
            CTLearnModelManager: Instance of the CTLearnModelManager.
        """
        project_directories = CTLMDirectories(self.project_directory, tri_model_nickname)
        if not Path(project_directories.tri_models_directory).exists():
            raise FileNotFoundError(
                f"TriModel {tri_model_nickname} does not exist in {self.project_directory}."
            )

        type_model = project_directories.load_model_from_index(
            f"{tri_model_nickname}_type",
            project_directories.model_index_file,
        )

        energy_model = project_directories.load_model_from_index(
            f"{tri_model_nickname}_energy",
            project_directories.model_index_file,
        )

        direction_model = project_directories.load_model_from_index(
            f"{tri_model_nickname}_direction",
            project_directories.model_index_file,
        )

        tri_model = CTLearnTriModelManager(
            direction_model=direction_model,
            energy_model=energy_model,
            type_model=type_model,
            cluster_configuration=cluster_configuration,
            project_directories=project_directories,
        )
        return tri_model

    def create_dummy_tri_model(
        self,
        tri_model_nickname: str,
        framework: str = "keras",
        overwrite: bool = True,
    ):
        """Create a minimal placeholder TriModel entry without real input files."""
        self.create_tri_model(
            {
                "tri_model_nickname": tri_model_nickname,
                "direction_reco": "cameradirection",
                "telescope_names": ["LST-1"],
                "telescope_ids": [1],
                "max_training_epochs": 10,
                "framework": framework,
                "training_samples": [
                    DataSample(directory="~/", pattern="", allow_none=True, particle_type=pt)
                    for pt in (ParticleType.GAMMA_DIFFUSE, ParticleType.PROTON)
                ],
                "stereo": False,
            },
            overwrite=overwrite,
            confirm=False,
        )

    def run_cwl_workflow(
        self,
        workflow_name: str,
        inputs: dict,
        outdir: str | Path | None = None,
        cluster_configuration: ClusterConfiguration | None = None,
        inputs_file: str | Path | None = None,
    ) -> int:
        """Run a shipped CTLearn CWL workflow inside this project."""
        target_outdir = Path(outdir) if outdir is not None else Path(self.project_directory)
        target_outdir.mkdir(parents=True, exist_ok=True)
        yml_path = (
            Path(inputs_file)
            if inputs_file is not None
            else target_outdir / f"{Path(workflow_name).stem}_{uuid4().hex[:8]}_inputs.yml"
        )
        cmd = build_cwl_command(workflow_name, inputs, yml_path, target_outdir)
        return run_command(
            cmd,
            cluster_configuration=cluster_configuration,
            job_name=Path(workflow_name).stem,
            log_dir=target_outdir,
        )
