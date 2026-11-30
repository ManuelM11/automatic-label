"""WorkspaceConnector adapter: opens Roboflow workspaces with the keys in the environment."""

from __future__ import annotations

from src.adapters.roboflow.credentials import Credentials
from src.adapters.roboflow.roboflow_workspace import RoboflowWorkspace
from src.ports.dataset_workspace import WorkspaceConnector


class RoboflowConnector(WorkspaceConnector):
    def __init__(self, license: str, workers: int, retries: int) -> None:
        self._license = license
        self._workers = workers
        self._retries = retries

    def workspaceId(self, side: str) -> str:
        return Credentials.workspaceOf(side)

    def connect(self, side: str) -> RoboflowWorkspace:
        credentials = Credentials.fromEnv(side)
        from roboflow import Roboflow

        sdk_workspace = Roboflow(api_key=credentials.api_key).workspace(credentials.workspace)
        return RoboflowWorkspace(sdk_workspace, self._license, self._workers, self._retries)
