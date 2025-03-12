from .audio_reasoning import AudioReasoningTask
from .base import Task
from .cross_modal import CrossModalReasoningTask, ModalityAblationTask
from .visual_reasoning import VisualReasoningTask

TASK_REGISTRY = {
    "visual_reasoning": VisualReasoningTask,
    "audio_reasoning": AudioReasoningTask,
    "cross_modal": CrossModalReasoningTask,
    "modality_ablation": ModalityAblationTask,
}
