import os
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
ENV_PATH = PROJECT_ROOT / ".env"


def load_env_file(path):
    if not path.exists():
        return

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        name, value = line.split("=", 1)
        name = name.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(name, value)


def get_required_env(name):
    value = os.getenv(name)
    if not value:
        raise RuntimeError(
            f"{name} is not set. Add it to {ENV_PATH} like this:\n"
            f"{name}=your_value_here"
        )
    return value


def get_env(name, default):
    return os.getenv(name, default).strip()


def get_version_numbers(project):
    versions = project.get_version_information()
    version_numbers = []

    for version in versions:
        version_id = version.get("id", "")
        version_number = Path(version_id).name
        if version_number:
            version_numbers.append(version_number)

    return version_numbers


def main():
    try:
        from roboflow import Roboflow
        from roboflow.adapters.rfapi import RoboflowError
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "roboflow is not installed in the Python environment running this file.\n"
            f"Current Python: {sys.executable}\n"
            "Install it with:\n"
            "  python -m pip install roboflow\n"
            "If you use VS Code, select the same Python interpreter used in PowerShell."
        ) from exc

    load_env_file(ENV_PATH)

    target_path = Path(r"C:\aipj\raw_datasets\clothing-detection")
    target_path.mkdir(parents=True, exist_ok=True)
    os.chdir(target_path)
    print(f"[{target_path}] download folder is ready.")

    api_key = get_required_env("ROBOFLOW_API_KEY")
    rf = Roboflow(api_key=api_key)

    workspace_name = get_env("ROBOFLOW_WORKSPACE", "fg9op")
    project_name = get_env("ROBOFLOW_PROJECT", "clothing-detection-scn9m")
    version_number = int(get_env("ROBOFLOW_VERSION", "1"))

    print("Starting Roboflow dataset download...")
    print(f"Workspace: {workspace_name}")
    print(f"Project: {project_name}")
    print(f"Version: {version_number}")

    try:
        project = rf.workspace(workspace_name).project(project_name)
    except RoboflowError as exc:
        raise RuntimeError(
            "Roboflow could not load the configured workspace/project.\n"
            f"Configured workspace: {workspace_name}\n"
            f"Configured project: {project_name}\n\n"
            "This usually means one of these is true:\n"
            "- ROBOFLOW_WORKSPACE is not the workspace slug your API key can access.\n"
            "- ROBOFLOW_PROJECT is not inside that workspace.\n"
            "- The API key belongs to a different Roboflow account or lacks permission.\n\n"
            f"Fix by adding the correct values to {ENV_PATH}:\n"
            "ROBOFLOW_API_KEY=your_api_key_here\n"
            "ROBOFLOW_WORKSPACE=your_workspace_slug\n"
            "ROBOFLOW_PROJECT=your_project_slug\n"
            "ROBOFLOW_VERSION=1"
        ) from exc

    try:
        version = project.version(version_number)
    except RuntimeError as exc:
        if "Version number" not in str(exc):
            raise

        version_numbers = get_version_numbers(project)
        available_versions = ", ".join(version_numbers) if version_numbers else "none"
        raise RuntimeError(
            f"Roboflow project was found, but version {version_number} does not exist.\n"
            f"Available versions: {available_versions}\n\n"
            f"Fix ROBOFLOW_VERSION in {ENV_PATH} to one of the available version numbers.\n"
            "If there are no versions, create/generate a dataset version in Roboflow first."
        ) from exc

    version.download("yolov8")

    print("\n" + "=" * 50)
    print("Download complete.")
    print(f"Location: {target_path}")
    print("=" * 50)


if __name__ == "__main__":
    main()
