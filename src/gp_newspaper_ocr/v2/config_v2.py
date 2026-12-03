"""v2 GPU 클러스터 순차 배치 파이프라인 모델/프로파일 설정 모듈."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Tuple

DEFAULT_V2_PROFILE = "v2-100k"
COMMERCIAL_VERIFIER_MODEL = "naver-hyperclovax/HyperCLOVAX-SEED-Think-32B"
V2_STAGE_ORDER: Tuple[str, ...] = (
    "stage1a_layout",
    "stage1a_visual",
    "stage1b_grouping",
    "stage2a_draft",
    "stage2b_ocr",
    "stage3_verify",
)

_VALID_PARALLEL_MODES = {"dp2", "tp2", "single", "local_cv"}
_VALID_DTYPES = {"fp8", "bfloat16", "float16", "half", "auto", "float32"}


@dataclass
class StageModelSpec:
    """v2 파이프라인 단일 단계의 모델 및 vLLM 서빙 규격."""

    stage_id: str
    role: str
    repo_id: str
    parallel_mode: Literal["dp2", "tp2", "single", "local_cv"]
    dtype: Literal["fp8", "bfloat16", "float16", "half", "auto", "float32"]
    max_model_len: int = 16384
    gpu_memory_utilization: float = 0.90
    temperature: float = 0.0
    guided_json: bool = True
    multimodal: bool = True
    extra_vllm_args: List[str] = field(default_factory=list)

    def safe_max_tokens(self, requested: int = 8192) -> int:
        """서버 max_model_len을 초과하지 않도록 안전한 max_tokens 상한을 반환합니다."""
        cap = max(1, self.max_model_len // 2)
        floor = min(256, cap)
        return max(floor, min(int(requested), cap))

    def __post_init__(self) -> None:
        if self.extra_vllm_args is None:
            self.extra_vllm_args = []
        if self.parallel_mode not in _VALID_PARALLEL_MODES:
            raise ValueError(
                f"Invalid parallel_mode {self.parallel_mode!r}; expected one of {sorted(_VALID_PARALLEL_MODES)}"
            )
        if self.dtype not in _VALID_DTYPES:
            raise ValueError(
                f"Invalid dtype {self.dtype!r}; expected one of {sorted(_VALID_DTYPES)}"
            )
        if self.max_model_len <= 0:
            raise ValueError(f"max_model_len must be positive, got {self.max_model_len}")
        if not (0.0 < self.gpu_memory_utilization <= 1.0):
            raise ValueError(
                f"gpu_memory_utilization must be in (0.0, 1.0], got {self.gpu_memory_utilization}"
            )


@dataclass
class V2ProfileConfig:
    """2x H100 순차 배치 파이프라인 전체 단계 모델 프로파일."""

    name: str
    description: str
    commercial_safe: bool
    stages: Dict[str, StageModelSpec]

    def get_stage(self, stage_id: str) -> StageModelSpec:
        """지정한 stage_id의 StageModelSpec을 반환합니다."""
        if stage_id not in self.stages:
            raise KeyError(
                f"Unknown v2 stage_id {stage_id!r} in profile {self.name!r}. "
                f"Available: {sorted(self.stages.keys())}"
            )
        return self.stages[stage_id]

    def all_repo_ids(self) -> List[str]:
        """프로파일에서 사용하는 모든 Hugging Face 모델 저장소 ID를 중복 없이 반환합니다."""
        seen: set[str] = set()
        repos: List[str] = []
        ordered_keys = [k for k in V2_STAGE_ORDER if k in self.stages] + [
            k for k in self.stages if k not in V2_STAGE_ORDER
        ]
        for key in ordered_keys:
            repo = self.stages[key].repo_id
            if repo and repo not in seen:
                seen.add(repo)
                repos.append(repo)
        return repos


def _build_50k_stages() -> Dict[str, StageModelSpec]:
    return {
        "stage1a_layout": StageModelSpec(
            stage_id="stage1a_layout",
            role="Deterministic layout block detection (PP-DocLayoutV3 + OpenCV rule lines)",
            repo_id="PaddlePaddle/PP-DocLayoutV3_safetensors",
            parallel_mode="local_cv",
            dtype="float32",
            guided_json=False,
        ),
        "stage1a_visual": StageModelSpec(
            stage_id="stage1a_visual",
            role="Visual asset vs inverted text banner refinement",
            repo_id="Qwen/Qwen3.8-27B-FP8",
            parallel_mode="dp2",
            dtype="fp8",
            temperature=0.0,
            guided_json=True,
        ),
        "stage1b_grouping": StageModelSpec(
            stage_id="stage1b_grouping",
            role="SoM article grouping, reading order, and standalone separation",
            repo_id="Qwen/Qwen3.8-27B-FP8",
            parallel_mode="dp2",
            dtype="fp8",
            temperature=0.0,
            guided_json=True,
        ),
        "stage2a_draft": StageModelSpec(
            stage_id="stage2a_draft",
            role="Fast anti-hallucination raw OCR draft per crop",
            repo_id="PaddlePaddle/PaddleOCR-VL-1.6",
            parallel_mode="dp2",
            dtype="bfloat16",
            temperature=0.0,
            guided_json=False,
            extra_vllm_args=[
                "--no-enable-prefix-caching",
                "--mm-processor-cache-gb",
                "0",
                "--max-num-batched-tokens",
                "16384",
            ],
        ),
        "stage2b_ocr": StageModelSpec(
            stage_id="stage2b_ocr",
            role="Precision crop OCR transcription anchored to Stage 2-A draft",
            repo_id="Qwen/Qwen3.8-27B-FP8",
            parallel_mode="dp2",
            dtype="fp8",
            temperature=0.0,
            guided_json=True,
        ),
        "stage3_verify": StageModelSpec(
            stage_id="stage3_verify",
            role="Visual-grounded snippet patch verification preserving historical orthography",
            repo_id="LGAI-EXAONE/EXAONE-4.5-33B-FP8",
            parallel_mode="dp2",
            dtype="fp8",
            temperature=0.0,
            guided_json=True,
        ),
    }


def _build_100k_stages() -> Dict[str, StageModelSpec]:
    return {
        "stage1a_layout": StageModelSpec(
            stage_id="stage1a_layout",
            role="Deterministic layout block detection (PP-DocLayoutV3 + OpenCV rule lines)",
            repo_id="PaddlePaddle/PP-DocLayoutV3_safetensors",
            parallel_mode="local_cv",
            dtype="float32",
            guided_json=False,
        ),
        "stage1a_visual": StageModelSpec(
            stage_id="stage1a_visual",
            role="Visual asset vs inverted text banner refinement",
            repo_id="Qwen/Qwen3.8-27B-FP8",
            parallel_mode="dp2",
            dtype="fp8",
            temperature=0.0,
            guided_json=True,
        ),
        "stage1b_grouping": StageModelSpec(
            stage_id="stage1b_grouping",
            role="SoM article grouping, reading order, and standalone separation",
            repo_id="Qwen/Qwen3.5-122B-A10B-FP8",
            parallel_mode="tp2",
            dtype="fp8",
            temperature=0.0,
            guided_json=True,
        ),
        "stage2a_draft": StageModelSpec(
            stage_id="stage2a_draft",
            role="Fast anti-hallucination raw OCR draft per crop",
            repo_id="PaddlePaddle/PaddleOCR-VL-1.6",
            parallel_mode="dp2",
            dtype="bfloat16",
            temperature=0.0,
            guided_json=False,
            extra_vllm_args=[
                "--no-enable-prefix-caching",
                "--mm-processor-cache-gb",
                "0",
                "--max-num-batched-tokens",
                "16384",
            ],
        ),
        "stage2b_ocr": StageModelSpec(
            stage_id="stage2b_ocr",
            role="Precision crop OCR transcription anchored to Stage 2-A draft",
            repo_id="Qwen/Qwen3.8-27B",
            parallel_mode="dp2",
            dtype="bfloat16",
            temperature=0.0,
            guided_json=True,
        ),
        "stage3_verify": StageModelSpec(
            stage_id="stage3_verify",
            role="Visual-grounded snippet patch verification preserving historical orthography",
            repo_id="LGAI-EXAONE/EXAONE-4.5-33B",
            parallel_mode="dp2",
            dtype="bfloat16",
            max_model_len=8192,
            gpu_memory_utilization=0.92,
            temperature=0.0,
            guided_json=True,
            extra_vllm_args=["--kv-cache-dtype", "fp8", "--max-num-seqs", "4"],
        ),
    }


def _build_commercial_stages() -> Dict[str, StageModelSpec]:
    stages = _build_100k_stages()
    stages["stage3_verify"] = StageModelSpec(
        stage_id="stage3_verify",
        role="Commercial-safe visual-grounded snippet patch verification",
        repo_id=COMMERCIAL_VERIFIER_MODEL,
        parallel_mode="dp2",
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=0.92,
        temperature=0.0,
        guided_json=True,
        extra_vllm_args=["--kv-cache-dtype", "fp8", "--max-num-seqs", "4"],
    )
    return stages


def _build_24g_stages() -> Dict[str, StageModelSpec]:
    """단일 24GB GPU(RTX PRO 4000 24GB / RTX 4090 / L4) 시스템 실험·검증용 경량 모델 스테이지."""
    return {
        "stage1a_layout": StageModelSpec(
            stage_id="stage1a_layout",
            role="Deterministic layout block detection (PP-DocLayoutV3 + OpenCV rule lines)",
            repo_id="PaddlePaddle/PP-DocLayoutV3_safetensors",
            parallel_mode="local_cv",
            dtype="float32",
            guided_json=False,
        ),
        "stage1a_visual": StageModelSpec(
            stage_id="stage1a_visual",
            role="Visual asset vs inverted text banner refinement (24GB single-GPU)",
            repo_id="Qwen/Qwen3.5-9B",
            parallel_mode="single",
            dtype="bfloat16",
            max_model_len=8192,
            gpu_memory_utilization=0.85,
            temperature=0.0,
            guided_json=True,
            extra_vllm_args=["--kv-cache-dtype", "fp8", "--max-num-seqs", "4"],
        ),
        "stage1b_grouping": StageModelSpec(
            stage_id="stage1b_grouping",
            role="SoM article grouping, reading order, and standalone separation (24GB single-GPU)",
            repo_id="Qwen/Qwen3.5-9B",
            parallel_mode="single",
            dtype="bfloat16",
            max_model_len=8192,
            gpu_memory_utilization=0.85,
            temperature=0.0,
            guided_json=True,
            extra_vllm_args=["--kv-cache-dtype", "fp8", "--max-num-seqs", "4"],
        ),
        "stage2a_draft": StageModelSpec(
            stage_id="stage2a_draft",
            role="Fast anti-hallucination raw OCR draft per crop (24GB single-GPU)",
            repo_id="PaddlePaddle/PaddleOCR-VL-1.6",
            parallel_mode="single",
            dtype="bfloat16",
            max_model_len=8192,
            gpu_memory_utilization=0.80,
            temperature=0.0,
            guided_json=False,
            extra_vllm_args=[
                "--no-enable-prefix-caching",
                "--mm-processor-cache-gb",
                "0",
                "--max-num-batched-tokens",
                "8192",
            ],
        ),
        "stage2b_ocr": StageModelSpec(
            stage_id="stage2b_ocr",
            role="Precision crop OCR transcription anchored to Stage 2-A draft (24GB single-GPU)",
            repo_id="Qwen/Qwen3.5-9B",
            parallel_mode="single",
            dtype="bfloat16",
            max_model_len=8192,
            gpu_memory_utilization=0.85,
            temperature=0.0,
            guided_json=True,
            extra_vllm_args=["--kv-cache-dtype", "fp8", "--max-num-seqs", "4"],
        ),
        "stage3_verify": StageModelSpec(
            stage_id="stage3_verify",
            role="Visual-grounded snippet patch verification preserving historical orthography (24GB single-GPU)",
            repo_id="Qwen/Qwen3.5-9B",
            parallel_mode="single",
            dtype="bfloat16",
            max_model_len=8192,
            gpu_memory_utilization=0.85,
            temperature=0.0,
            guided_json=True,
            extra_vllm_args=["--kv-cache-dtype", "fp8", "--max-num-seqs", "4"],
        ),
    }


def _build_colab_t4_stages() -> Dict[str, StageModelSpec]:
    """Google Colab T4(16GB, Compute Capability 7.5 — FP16 전용, BF16/FP8 미지원) 경량 스테이지."""
    return {
        "stage1a_layout": StageModelSpec(
            stage_id="stage1a_layout",
            role="Deterministic layout block detection (PP-DocLayoutV3 + OpenCV rule lines)",
            repo_id="PaddlePaddle/PP-DocLayoutV3_safetensors",
            parallel_mode="local_cv",
            dtype="float32",
            guided_json=False,
        ),
        "stage1a_visual": StageModelSpec(
            stage_id="stage1a_visual",
            role="Visual asset vs inverted text banner refinement (Colab T4 16GB FP16)",
            repo_id="Qwen/Qwen3.5-4B",
            parallel_mode="single",
            dtype="float16",
            max_model_len=8192,
            gpu_memory_utilization=0.82,
            temperature=0.0,
            guided_json=True,
            extra_vllm_args=["--max-num-seqs", "2", "--enforce-eager"],
        ),
        "stage1b_grouping": StageModelSpec(
            stage_id="stage1b_grouping",
            role="SoM article grouping, reading order, and standalone separation (Colab T4 16GB FP16)",
            repo_id="Qwen/Qwen3.5-4B",
            parallel_mode="single",
            dtype="float16",
            max_model_len=8192,
            gpu_memory_utilization=0.82,
            temperature=0.0,
            guided_json=True,
            extra_vllm_args=["--max-num-seqs", "2", "--enforce-eager"],
        ),
        "stage2a_draft": StageModelSpec(
            stage_id="stage2a_draft",
            role="Fast anti-hallucination raw OCR draft per crop (Colab T4 16GB FP16)",
            repo_id="PaddlePaddle/PaddleOCR-VL-1.6",
            parallel_mode="single",
            dtype="float16",
            max_model_len=6144,
            gpu_memory_utilization=0.78,
            temperature=0.0,
            guided_json=False,
            extra_vllm_args=[
                "--no-enable-prefix-caching",
                "--mm-processor-cache-gb",
                "0",
                "--max-num-batched-tokens",
                "6144",
                "--enforce-eager",
            ],
        ),
        "stage2b_ocr": StageModelSpec(
            stage_id="stage2b_ocr",
            role="Precision crop OCR transcription anchored to Stage 2-A draft (Colab T4 16GB FP16)",
            repo_id="Qwen/Qwen3.5-4B",
            parallel_mode="single",
            dtype="float16",
            max_model_len=8192,
            gpu_memory_utilization=0.82,
            temperature=0.0,
            guided_json=True,
            extra_vllm_args=["--max-num-seqs", "2", "--enforce-eager"],
        ),
        "stage3_verify": StageModelSpec(
            stage_id="stage3_verify",
            role="Visual-grounded snippet patch verification preserving historical orthography (Colab T4 16GB FP16)",
            repo_id="Qwen/Qwen3.5-4B",
            parallel_mode="single",
            dtype="float16",
            max_model_len=8192,
            gpu_memory_utilization=0.82,
            temperature=0.0,
            guided_json=True,
            extra_vllm_args=["--max-num-seqs", "2", "--enforce-eager"],
        ),
    }


def _build_colab_a100_40g_stages() -> Dict[str, StageModelSpec]:
    """Google Colab A100 40GB 단일 GPU 스테이지 (Qwen3.8-27B-FP8 Marlin + Qwen3.5-9B BF16)."""
    return {
        "stage1a_layout": StageModelSpec(
            stage_id="stage1a_layout",
            role="Deterministic layout block detection (PP-DocLayoutV3 + OpenCV rule lines)",
            repo_id="PaddlePaddle/PP-DocLayoutV3_safetensors",
            parallel_mode="local_cv",
            dtype="float32",
            guided_json=False,
        ),
        "stage1a_visual": StageModelSpec(
            stage_id="stage1a_visual",
            role="Visual asset vs inverted text banner refinement (Colab A100 40GB)",
            repo_id="Qwen/Qwen3.8-27B-FP8",
            parallel_mode="single",
            dtype="fp8",
            max_model_len=12288,
            gpu_memory_utilization=0.88,
            temperature=0.0,
            guided_json=True,
            extra_vllm_args=["--max-num-seqs", "4"],
        ),
        "stage1b_grouping": StageModelSpec(
            stage_id="stage1b_grouping",
            role="SoM article grouping, reading order, and standalone separation (Colab A100 40GB)",
            repo_id="Qwen/Qwen3.8-27B-FP8",
            parallel_mode="single",
            dtype="fp8",
            max_model_len=12288,
            gpu_memory_utilization=0.88,
            temperature=0.0,
            guided_json=True,
            extra_vllm_args=["--max-num-seqs", "4"],
        ),
        "stage2a_draft": StageModelSpec(
            stage_id="stage2a_draft",
            role="Fast anti-hallucination raw OCR draft per crop (Colab A100 40GB)",
            repo_id="PaddlePaddle/PaddleOCR-VL-1.6",
            parallel_mode="single",
            dtype="bfloat16",
            max_model_len=12288,
            gpu_memory_utilization=0.85,
            temperature=0.0,
            guided_json=False,
            extra_vllm_args=[
                "--no-enable-prefix-caching",
                "--mm-processor-cache-gb",
                "0",
                "--max-num-batched-tokens",
                "12288",
            ],
        ),
        "stage2b_ocr": StageModelSpec(
            stage_id="stage2b_ocr",
            role="Precision crop OCR transcription anchored to Stage 2-A draft (Colab A100 40GB)",
            repo_id="Qwen/Qwen3.8-27B-FP8",
            parallel_mode="single",
            dtype="fp8",
            max_model_len=12288,
            gpu_memory_utilization=0.88,
            temperature=0.0,
            guided_json=True,
            extra_vllm_args=["--max-num-seqs", "4"],
        ),
        "stage3_verify": StageModelSpec(
            stage_id="stage3_verify",
            role="Visual-grounded snippet patch verification preserving historical orthography (Colab A100 40GB)",
            repo_id="Qwen/Qwen3.5-9B",
            parallel_mode="single",
            dtype="bfloat16",
            max_model_len=12288,
            gpu_memory_utilization=0.88,
            temperature=0.0,
            guided_json=True,
            extra_vllm_args=["--max-num-seqs", "4"],
        ),
    }


def _build_colab_a100_80g_stages() -> Dict[str, StageModelSpec]:
    """Google Colab A100 80GB / H100 / G4 단일 GPU 고정밀 스테이지 (Qwen3.8-27B BF16 + EXAONE-4.5-33B BF16)."""
    return {
        "stage1a_layout": StageModelSpec(
            stage_id="stage1a_layout",
            role="Deterministic layout block detection (PP-DocLayoutV3 + OpenCV rule lines)",
            repo_id="PaddlePaddle/PP-DocLayoutV3_safetensors",
            parallel_mode="local_cv",
            dtype="float32",
            guided_json=False,
        ),
        "stage1a_visual": StageModelSpec(
            stage_id="stage1a_visual",
            role="Visual asset vs inverted text banner refinement (Colab A100 80GB)",
            repo_id="Qwen/Qwen3.8-27B",
            parallel_mode="single",
            dtype="bfloat16",
            max_model_len=16384,
            gpu_memory_utilization=0.90,
            temperature=0.0,
            guided_json=True,
        ),
        "stage1b_grouping": StageModelSpec(
            stage_id="stage1b_grouping",
            role="SoM article grouping, reading order, and standalone separation (Colab A100 80GB)",
            repo_id="Qwen/Qwen3.8-27B",
            parallel_mode="single",
            dtype="bfloat16",
            max_model_len=16384,
            gpu_memory_utilization=0.90,
            temperature=0.0,
            guided_json=True,
        ),
        "stage2a_draft": StageModelSpec(
            stage_id="stage2a_draft",
            role="Fast anti-hallucination raw OCR draft per crop (Colab A100 80GB)",
            repo_id="PaddlePaddle/PaddleOCR-VL-1.6",
            parallel_mode="single",
            dtype="bfloat16",
            max_model_len=16384,
            gpu_memory_utilization=0.88,
            temperature=0.0,
            guided_json=False,
            extra_vllm_args=[
                "--no-enable-prefix-caching",
                "--mm-processor-cache-gb",
                "0",
                "--max-num-batched-tokens",
                "16384",
            ],
        ),
        "stage2b_ocr": StageModelSpec(
            stage_id="stage2b_ocr",
            role="Precision crop OCR transcription anchored to Stage 2-A draft (Colab A100 80GB)",
            repo_id="Qwen/Qwen3.8-27B",
            parallel_mode="single",
            dtype="bfloat16",
            max_model_len=16384,
            gpu_memory_utilization=0.90,
            temperature=0.0,
            guided_json=True,
        ),
        "stage3_verify": StageModelSpec(
            stage_id="stage3_verify",
            role="Visual-grounded snippet patch verification preserving historical orthography (Colab A100 80GB)",
            repo_id="LGAI-EXAONE/EXAONE-4.5-33B",
            parallel_mode="single",
            dtype="bfloat16",
            max_model_len=8192,
            gpu_memory_utilization=0.92,
            temperature=0.0,
            guided_json=True,
            extra_vllm_args=["--max-num-seqs", "4"],
        ),
    }


V2_PROFILES: Dict[str, V2ProfileConfig] = {
    "v2-50k": V2ProfileConfig(
        name="v2-50k",
        description="5만 면 이상 대량 고속 처리용 FP8/DP2 최적화 프로파일",
        commercial_safe=False,
        stages=_build_50k_stages(),
    ),
    "v2-100k": V2ProfileConfig(
        name="v2-100k",
        description="최고 정확도 2x H100(80GB) TP2/BF16 표준 프로파일",
        commercial_safe=False,
        stages=_build_100k_stages(),
    ),
    "v2-commercial": V2ProfileConfig(
        name="v2-commercial",
        description="상업적 이용 허용 모델(HyperCLOVAX-SEED-Think-32B) 교열 프로파일",
        commercial_safe=True,
        stages=_build_commercial_stages(),
    ),
    "v2-24g": V2ProfileConfig(
        name="v2-24g",
        description="단일 24GB GPU(RTX PRO 4000 / RTX 4090 / L4) 시스템 실험·검증용 경량 프로파일 (Qwen3.5-9B + PaddleOCR-VL-1.6)",
        commercial_safe=True,
        stages=_build_24g_stages(),
    ),
    "v2-colab-t4": V2ProfileConfig(
        name="v2-colab-t4",
        description="Google Colab T4(16GB, FP16 전용) 샘플 실험용 초경량 프로파일 (Qwen3.5-4B + PaddleOCR-VL-1.6)",
        commercial_safe=True,
        stages=_build_colab_t4_stages(),
    ),
    "v2-colab-l4": V2ProfileConfig(
        name="v2-colab-l4",
        description="Google Colab L4(24GB, Ada) 검증·튜닝용 경량 프로파일 (Qwen3.5-9B + PaddleOCR-VL-1.6)",
        commercial_safe=True,
        stages=_build_24g_stages(),
    ),
    "v2-colab-a100-40g": V2ProfileConfig(
        name="v2-colab-a100-40g",
        description="Google Colab A100 40GB 단일 GPU 고정밀 검증 프로파일 (Qwen3.8-27B-FP8 + Qwen3.5-9B)",
        commercial_safe=True,
        stages=_build_colab_a100_40g_stages(),
    ),
    "v2-colab-a100-80g": V2ProfileConfig(
        name="v2-colab-a100-80g",
        description="Google Colab A100 80GB 단일 GPU 풀스케일 검증 프로파일 (Qwen3.8-27B BF16 + EXAONE-4.5-33B BF16)",
        commercial_safe=False,
        stages=_build_colab_a100_80g_stages(),
    ),
}

_PROFILE_ALIASES = {
    "24g": "v2-24g",
    "v2-rtx4000": "v2-24g",
    "v2-single-24g": "v2-24g",
    "rtx4000": "v2-24g",
    "colab-t4": "v2-colab-t4",
    "t4": "v2-colab-t4",
    "colab-l4": "v2-colab-l4",
    "l4": "v2-colab-l4",
    "colab-a100": "v2-colab-a100-40g",
    "colab-a100-40g": "v2-colab-a100-40g",
    "a100-40g": "v2-colab-a100-40g",
    "colab-a100-80g": "v2-colab-a100-80g",
    "a100-80g": "v2-colab-a100-80g",
}


def get_v2_profile(
    profile_name: str = DEFAULT_V2_PROFILE,
    commercial_license: bool = False,
) -> V2ProfileConfig:
    """프로파일 이름에 해당하는 V2ProfileConfig 사본을 반환합니다.

    - `v2-colab-auto` / `colab` 요청 시 현재 호스트의 GPU VRAM을 감지하여 최적 Colab 프로파일을 자동 선택합니다.
    - `commercial_license=True` 인 경우 EXAONE-4.5-33B* 단계를
      naver-hyperclovax/HyperCLOVAX-SEED-Think-32B (원본 프로파일이 single GPU면 single 유지, 아니면 dp2)로 자동 교체합니다.
    """
    key = (profile_name or DEFAULT_V2_PROFILE).strip().lower()
    if key in {"v2-colab-auto", "colab", "colab-auto"}:
        from gp_newspaper_ocr.v2.colab_support import resolve_profile_name

        key = resolve_profile_name(key).strip().lower()
    key = _PROFILE_ALIASES.get(key, key)
    if key not in V2_PROFILES:
        raise ValueError(
            f"Unknown v2 profile {profile_name!r}. Available profiles: {sorted(V2_PROFILES.keys())}"
        )

    profile = copy.deepcopy(V2_PROFILES[key])
    if commercial_license:
        for spec in profile.stages.values():
            if "exaone-4.5-33b" in spec.repo_id.lower():
                was_single = spec.parallel_mode == "single"
                spec.repo_id = COMMERCIAL_VERIFIER_MODEL
                spec.parallel_mode = "single" if was_single else "dp2"
                spec.dtype = "bfloat16"
                spec.max_model_len = min(spec.max_model_len, 8192)
                spec.gpu_memory_utilization = max(spec.gpu_memory_utilization, 0.92)
                if not was_single and "--kv-cache-dtype" not in spec.extra_vllm_args:
                    spec.extra_vllm_args = ["--kv-cache-dtype", "fp8", "--max-num-seqs", "4"]
                elif was_single and "--max-num-seqs" not in spec.extra_vllm_args:
                    spec.extra_vllm_args = ["--max-num-seqs", "4"]
        profile.commercial_safe = True
    return profile
