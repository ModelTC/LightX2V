from .base import BaseGenerationService


class ReconstructionGenerationService(BaseGenerationService):
    def get_output_extension(self) -> str:
        return ".npz"

    def get_task_type(self) -> str:
        return "recon"
