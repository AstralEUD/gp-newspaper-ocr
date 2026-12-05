# HANDOFF

## 2026-12-05 v2 파이프라인 진단 및 일괄 수정
- 게이트 판정: 탐색 `DELEGATE_EXPLORE`(19개, exit 10) → 서서브 `Good Free Preset`(`56f4563f-e5fc-4594-9b34-5d76d63f815d`) 진단 후 메인 교차 검증, 구현 `DELEGATE_CODE`(15개, exit 11) → 서브 `(OC) DeepSeek V4.1 Flash 1017`(`b057a7e4-6fdf-4a02-a636-d952f7e3f581`) 위임 완료.
- 수정 파일: `src/gp_newspaper_ocr/v2/{vllm_controller,remote_daemon,pipeline_runner,providers,client_pool,storage_sync,stage3_verifier,config_v2}.py`, `scripts/deploy_remote_gpu.sh`, `notebooks/colab_v2_runner.ipynb`, `requirements.txt`, `pyproject.toml`, `tests/test_v2_{pipeline,remote,colab}.py`.
- 핵심 변경: CC<8.9 `--attention-config.indexer_kv_dtype` 제거 및 상대 VRAM 임계값, 데몬 Bearer 토큰 인증(`V2_REMOTE_DAEMON_TOKEN`)·`extra_vllm_args` 화이트리스트, 단건 분석 `auto_stop` 기본 차단·워커 즉시 취소·`has_embedded_images` 캐시, Colab `on_pod` unassign 가드·시크릿 마스킹, `schema_downgrades` 리셋, 스테이징 중간 산출물 정리 옵션, EXAONE 공식 레포 정밀 매칭, 배포 스크립트 Python SSOT·폰트 폴백.
- 검증: `python3 -m compileall -q src tests` 통과, `bash -n scripts/deploy_remote_gpu.sh` 통과, `colab_v2_runner.ipynb` JSON 파싱 통과, 의존성 없는 단위·AST 검증 15/15 통과.
- 다음 할 일: `pytest`/의존성 설치된 환경에서 `pytest tests/test_v2_*.py` 전체 회귀 실행 및 실제 GPU에서 Qwen4/vLLM 플래그 기동 확인.

## 완료 (2026-12-05)
- v2 모델 세대 최신화: `Qwen4-35B-A3B-FP8`, `Qwen3.8-Flash-Next-FP8`, `PaddleOCR-VL-1.8`, `PP-DocLayoutV4`.
- `v2-100k`/`v2-50k`/`v2-commercial`은 Qwen4 DP=2 기반으로, `v2-flash-next` 실험 프로파일(2x H100 + 51GB host RAM)을 신규 추가.
- 24GB/T4/A100 40·80GB는 VRAM 제약상 기존 Qwen3.5/3.8 조합 유지.
- `PPDocLayoutV4Detector` 도입(기존 V3 이름은 별칭 유지), 원격 배포 스크립트·Colab 노트북·README/.env·UI 라벨 동기화.
- `detect-layout` CLI 신규 구현, CC<8.9에서 `nvfp4`/`fp8` KV cache 자동 제거 가드 추가.
- 검증: `compileall`, `bash -n scripts/deploy_remote_gpu.sh`, notebook JSON, 프로파일 모델 ID 일관성 검사 통과.
- 미검증: 이 셸에는 pydantic/pytest/vLLM이 없어 실제 `pytest`와 GPU 서빙은 실행하지 못함.
- 다음: 실제 2x H100에서 `v2-100k` 및 `v2-flash-next` 프리플라이트→소량 배치 검증, Qwen4 vLLM 이미지/버전 고정 여부 확인.

## 2026-12-05 위임 게이트 장치
- `~/.config/opencode/scripts/delegation_gate.py` 추가: 파일 수·유형·의도 기반 `DIRECT/DELEGATE_EXPLORE/DELEGATE_CODE/DELEGATE_DOCS` 판정 및 종료 코드 0/10/11/12.
- 전역 `AGENTS.md` 4장, `/delegation-gate` 명령, `delegation-gate` 스킬 추가.
- 게이트 자체 테스트 7개 통과. 이 작업은 5개 설정 파일 변경으로 `DELEGATE_CODE` 대상이나, 현재 세션이 이미 실행 프로필이라 재위임 금지 예외로 직접 수행.

## 2026-12-05 Antigravity 기준 Paseo 위임 훅·게이트 재구축
- 게이트 판정: `DELEGATE_CODE` (파일 6개, exit 11) → 서브 `(OC) DeepSeek V4.1 Flash 1017` (`5d8bb5e4-891f-4d88-9abb-20f64a95568c`)에 스크립트·훅·테스트 3개 파일 위임 완료.
- 구성: `~/.gemini/config/hooks.json` (`PreToolUse`/`PostToolUse`), `~/.agents/scripts/{delegation_gate.py,agy_delegation_hook.py,test_delegation_gate.py}`, `~/.agents/skills/delegation-gate/SKILL.md` (Antigravity·OpenCode 심볼릭 링크 통합), `~/AGENTS.md` 갱신.
- 정책: 예비 OpenRouter DeepSeek·메인 역호출 하드 차단, 3개 이상 파일 수정 하드 차단(`직접 처리`·위임 후 검수 예외), 3개 이상 파일 읽기 1회 소프트 브레이크.
- 검증: `hooks.json` 파싱, `py_compile`, `unittest` 32/32 통과, 훅 stdin/stdout 스모크 테스트 통과.
- 다음 할 일: 새 Antigravity 세션에서 훅·`delegation-gate` 스킬 자동 적용 확인 및 Paseo UI의 `Gemini 4 Neon` 프로필 `systemPrompt`에서 `profileId` 문구 교체.
