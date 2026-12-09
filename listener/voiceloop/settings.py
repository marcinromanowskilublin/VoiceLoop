from __future__ import annotations

import os
import secrets
import stat
from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LISTENER_DIR = PROJECT_ROOT / "listener"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=LISTENER_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    deepgram_api_key: SecretStr | None = None
    voiceloop_token: SecretStr | None = None

    voiceloop_host: str = "127.0.0.1"
    voiceloop_port: int = 8765
    voiceloop_log_level: str = "INFO"
    voiceloop_data_dir: str = "../data"

    n8n_enabled: bool = False
    n8n_base_url: str = "http://127.0.0.1:5678"
    n8n_webhook_url: str = "http://127.0.0.1:5678/webhook/voice-command-v1"
    n8n_token: SecretStr | None = None
    n8n_timeout_seconds: float = 5.0

    lm_studio_base_url: str = "http://127.0.0.1:1234/v1"
    lm_studio_api_key: SecretStr = SecretStr("lm-studio")
    lm_studio_model: str | None = None
    lm_studio_timeout_seconds: float = 90.0

    llm_primary: str = "local"
    conversation_context_policy: str = "auto"
    cloud_llm_enabled: bool = False
    cloud_llm_base_url: str | None = None
    cloud_llm_api_key: SecretStr | None = None
    cloud_llm_model: str | None = None

    gemini_api_key: SecretStr | None = None
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    gemini_model: str = "gemini-3.6-flash"
    gemini_timeout_seconds: float = 90.0

    web_search_enabled: bool = True
    web_search_provider: str = "duckduckgo"
    web_search_fallback_provider: str = "duckduckgo"
    web_search_api_key: SecretStr | None = None
    web_search_gemini_model: str = "gemini-3.6-flash"
    web_search_timeout_seconds: float = 12.0
    web_search_max_results: int = 5
    knowledge_tools_enabled: bool = True
    knowledge_tools_max_results: int = 5
    knowledge_tools_timeout_seconds: float = 15.0
    knowledge_tools_cache_ttl_seconds: float = 300.0

    local_embeddings_enabled: bool = True
    local_embeddings_base_url: str | None = None
    local_embeddings_api_key: SecretStr | None = None
    local_embeddings_model: str | None = None
    local_embeddings_timeout_seconds: float = 30.0
    vector_memory_context_limit: int = 8
    # Zmierzone na kolekcji produkcyjnej: najniższy cosinus, jaki nomic-v2-moe
    # w ogóle produkuje dla tych danych, to 0.441, a mediany szumu per oś leżą
    # między 0.567 i 0.647. Próg 0.15 nie odrzucał niczego i nie mógł, a jedna
    # liczba na pięć osi znaczyłaby w każdej co innego. Zostaje 0.0, żeby kod nie
    # obiecywał bramki, której nie ma. RRF działa na rangach, więc jej nie
    # potrzebuje. Absolutne progi trzymamy tam, gdzie są skalibrowane — przy
    # deduplikacji.
    vector_memory_min_score: float = 0.0
    vector_memory_adaptive_query_weights: bool = True
    vector_memory_weight_semantic: float = 0.40
    vector_memory_weight_topic: float = 0.20
    vector_memory_weight_intent: float = 0.15
    vector_memory_weight_decision: float = 0.15
    vector_memory_weight_person_context: float = 0.10
    vector_memory_rrf_k: int = 60
    # Strażnik progów. Powstał, bo trzy progi w tym projekcie stały martwe
    # miesiącami, choć jedna trzecia kodu zajmuje się mierzeniem systemu — pomiar
    # nie miał konsumenta. Doba wystarcza: rozkłady w kolekcji zmieniają się
    # w tempie napływu pamięci, nie zapytań.
    threshold_guard_enabled: bool = True
    threshold_guard_interval_seconds: int = 86400
    threshold_guard_sample: int = 40
    capability_embeddings_enabled: bool = True
    capability_match_limit: int = 5
    capability_match_min_score: float = 0.20
    routing_v2_enabled: bool = True
    routing_v2_shadow_mode: bool = True
    routing_v2_execute: bool = False
    routing_v2_canary_enabled: bool = True
    routing_v2_canary_action_ids: str = (
        "describe_active_window,describe_recent_activity,describe_text_target,"
        "recall,open_url,open_browser,open_folder,open_app"
    )
    routing_v2_candidate_limit: int = 10
    routing_v2_execute_min_score: float = 0.50
    routing_v2_execute_min_margin: float = 0.10
    routing_v2_max_subtasks: int = 12
    routing_v2_shadow_timeout_seconds: float = 5.0
    commitment_shadow_enabled: bool = True
    routing_v2_quality_gate_file: str = "corpus/eval/routing-v2-metrics.json"
    routing_v2_calibration_mode: str = "off"
    routing_v2_calibration_artifact_file: str = (
        "corpus/eval/routing-calibration-artifact-v1.json"
    )
    routing_v2_calibration_store_file: str = (
        "corpus/routing_calibration/observations-v1.db"
    )
    routing_v2_calibration_queue_limit: int = 4096
    # Wąski tor demo: Router V1 + Notatnik. Nie obchodzi bramki V2.
    notepad_voice_lane: bool = False
    voice_action_allowlist: str = ""
    qdrant_enabled: bool = True
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "voiceloop_memory"
    qdrant_context_episode_collection: str = "voiceloop_context_episodes_v1"
    qdrant_capability_collection: str = "voiceloop_capabilities_v1"
    qdrant_memory_next_collection: str | None = None
    qdrant_capability_next_collection: str | None = None
    qdrant_timeout_seconds: float = 10.0
    qdrant_dual_write: bool = True
    vector_memory_ttl_days: int = 14
    vector_memory_prune_enabled: bool = False
    vector_memory_prune_interval_seconds: int = 86400
    behavior_digest_enabled: bool = True
    behavior_digest_model: str | None = None
    behavior_digest_timeout_seconds: float = 240.0
    behavior_digest_poll_seconds: int = 300
    behavior_digest_recent_minutes: int = 10
    behavior_digest_max_contexts: int = 24
    behavior_digest_min_confidence: float = 0.65
    corpus_enabled: bool = True
    corpus_style_profile_enabled: bool = False
    corpus_style_profile_file: str = "style/profile-v1.json"
    corpus_routing_margin_threshold: float = 0.05

    screenpipe_enabled: bool = True
    screenpipe_base_url: str = "http://127.0.0.1:3030"
    screenpipe_api_token: SecretStr | None = None
    screenpipe_timeout_seconds: float = 5.0
    screenpipe_recent_window_seconds: int = 90
    screenpipe_history_limit: int = 20
    screenpipe_lookback_days: int = 14
    screenpipe_deepgram_blocked_hosts: str = (
        "youtube.com,www.youtube.com,m.youtube.com,music.youtube.com,youtu.be"
    )
    screenpipe_deepgram_call_hosts: str = (
        "meet.google.com,teams.microsoft.com,zoom.us,discord.com,webex.com"
    )
    screenpipe_deepgram_call_apps: str = (
        "zoom,teams,discord,webex,skype,slack"
    )
    screenpipe_deepgram_enabled: bool = False
    screenpipe_deepgram_poll_seconds: int = 30
    screenpipe_deepgram_meeting_grace_seconds: int = 90
    screenpipe_deepgram_max_file_mb: int = 100
    meeting_recording_poll_seconds: int = 5
    meeting_recording_finalize_seconds: int = 25
    meeting_recording_archive_audio: bool = False
    meeting_audio_retention_days: int = 7
    command_transcript_retention_days: int = 30
    private_data_prune_enabled: bool = True
    private_data_prune_dry_run: bool = False
    private_data_prune_interval_seconds: int = 3600
    private_data_rollout_grace_days: int = 7
    meeting_audio_orphan_grace_seconds: int = 300
    retention_migration_enabled: bool = False
    retention_migration_dry_run: bool = True
    retention_migration_grace_days: int = 30
    meeting_recording_audio_chunk_seconds: int = 15
    meeting_recording_output_sample_rate: int = 48000
    screenpipe_vector_memory_enabled: bool = False
    screenpipe_vector_poll_seconds: int = 300
    screenpipe_vector_recent_minutes: int = 10
    context_timeline_recall_enabled: bool = False
    context_timeline_bucket_minutes: int = 10
    context_timeline_max_results: int = 500
    context_timeline_auto_ttl_days: int = 14
    context_timeline_windows_projection_enabled: bool = False
    context_timeline_deictic_screen_enabled: bool = False
    context_timeline_commitment_review_enabled: bool = False
    context_cascade_shadow_enabled: bool = False
    context_cascade_shadow_qmax: int = 5
    context_cascade_shadow_wave_size: int = 2
    context_cascade_shadow_timeout_seconds: float = 5.0
    context_dual_track_enabled: bool = False
    context_dual_track_max_inflight: int = 1
    context_dual_track_timeout_seconds: float = 5.0
    context_dual_track_trace_retention_days: int = 30
    windows_context_enabled: bool = True
    windows_context_roots: str = ""
    windows_context_reconcile_seconds: int = 120
    windows_context_ttl_seconds: int = 300
    windows_context_retention_days: int = 90
    windows_context_max_records: int = 10000
    windows_context_journal_limit: int = 1000
    windows_context_screenpipe_cache_limit: int = 500

    voiceattack_exe: str | None = None
    voiceattack_registration_key: SecretStr | None = None
    hume_api_key: SecretStr | None = None
    hume_emotion_analysis_enabled: bool = False
    hume_emotion_endpoint: str = "wss://api.hume.ai/v0/evi/chat"
    hume_emotion_timeout_seconds: float = 30.0
    hume_emotion_top_n: int = 3
    hume_emotion_min_score: float = 0.05
    azure_tts_enabled: bool = False
    azure_tts_key: SecretStr | None = None
    azure_tts_region: str | None = None
    azure_tts_voice: str = "pl-PL-ZofiaNeural"
    azure_tts_timeout_seconds: float = 20.0
    tts_rate_percent: int = -20
    tts_pitch_percent: int = -5
    uivision_home: str | None = None
    uivision_timeout_seconds: int = 60

    command_dedupe_seconds: float = 2.0
    command_queue_limit: int = 10
    auto_start_listening: bool = False
    auto_start_conversation: bool = False
    conversation_greeting: str = (
        "Cześć. Możemy porozmawiać albo możesz od razu wydać polecenie. "
        "Możesz też zapytać, co potrafię. W czym mogę pomóc?"
    )
    conversation_cooldown_ms: int = 100
    conversation_barge_in_after_ms: int = 3000
    conversation_stream_reuse_enabled: bool = True
    conversation_hybrid_barge_in_enabled: bool = True
    conversation_hybrid_barge_in_grace_ms: int = 350
    conversation_barge_in_stability_ms: int = 150
    conversation_barge_in_profile: str = "auto"
    conversation_direct_address_after_seconds: float = 30.0
    conversation_ignore_multi_speaker: bool = True
    stt_min_action_confidence: float = 0.75
    deepgram_model: str = "nova-3"
    deepgram_language: str = "pl"
    deepgram_diarization_enabled: bool = True
    deepgram_diarization_model: str = "latest"
    deepgram_endpointing_ms: int = 300
    deepgram_utterance_end_ms: int = 1200
    microphone_device: str | int | None = None
    sample_rate: int = 16000

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT

    @property
    def listener_dir(self) -> Path:
        return LISTENER_DIR

    @property
    def panel_dir(self) -> Path:
        return PROJECT_ROOT / "panel"

    @property
    def data_dir(self) -> Path:
        path = Path(self.voiceloop_data_dir)
        if not path.is_absolute():
            path = LISTENER_DIR / path
        return path.resolve()

    @property
    def logs_dir(self) -> Path:
        return PROJECT_ROOT / "logs"

    @property
    def corpus_dir(self) -> Path:
        return self.data_dir / "corpus"

    @property
    def corpus_style_profile_path(self) -> Path:
        path = Path(self.corpus_style_profile_file)
        if not path.is_absolute():
            path = self.corpus_dir / path
        return path.resolve()

    @property
    def routing_v2_quality_gate_path(self) -> Path:
        path = Path(self.routing_v2_quality_gate_file)
        if not path.is_absolute():
            path = self.data_dir / path
        return path.resolve()

    @property
    def routing_v2_calibration_artifact_path(self) -> Path:
        path = Path(self.routing_v2_calibration_artifact_file)
        if not path.is_absolute():
            path = self.data_dir / path
        return path.resolve()

    @property
    def routing_v2_calibration_store_path(self) -> Path:
        path = Path(self.routing_v2_calibration_store_file)
        if not path.is_absolute():
            path = self.data_dir / path
        return path.resolve()

    @property
    def resolved_voice_action_allowlist(self) -> frozenset[str]:
        raw = self.voice_action_allowlist.strip()
        if not raw and self.notepad_voice_lane:
            raw = "read_active_notepad,write_active_notepad"
        return frozenset(part.strip() for part in raw.split(",") if part.strip())

    @property
    def vector_memory_weights(self) -> dict[str, float]:
        return {
            "semantic": self.vector_memory_weight_semantic,
            "topic": self.vector_memory_weight_topic,
            "intent": self.vector_memory_weight_intent,
            "decision": self.vector_memory_weight_decision,
            "person_context": self.vector_memory_weight_person_context,
        }

    @property
    def ui_vision_home_path(self) -> Path:
        if self.uivision_home:
            return Path(os.path.expandvars(self.uivision_home)).expanduser()
        return Path.home() / "Desktop" / "uivision"

    @property
    def voiceattack_path(self) -> Path:
        if self.voiceattack_exe:
            return Path(os.path.expandvars(self.voiceattack_exe)).expanduser()
        return (
            Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
            / "VoiceAttack"
            / ("VoiceAttack.exe")
        )

    def ensure_local_token(self) -> str:
        if self.voiceloop_token:
            value = self.voiceloop_token.get_secret_value().strip()
            if value:
                return value

        self.data_dir.mkdir(parents=True, exist_ok=True)
        token_path = self.data_dir / "voiceloop.token"
        try:
            os.lstat(token_path)
        except FileNotFoundError:
            pass
        else:
            return _read_existing_private_token(token_path)

        value = secrets.token_urlsafe(32)
        if os.name == "nt":
            _create_private_token_windows(token_path, value)
            return value
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        flags |= getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(token_path, flags, 0o600)
        try:
            os.fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8", closefd=False) as token_file:
                token_file.write(value)
                token_file.flush()
                os.fsync(descriptor)
        finally:
            os.close(descriptor)
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def _validate_token_value(value: str) -> str:
    cleaned = value.strip()
    if not 32 <= len(cleaned) <= 512:
        raise RuntimeError("Local token file has an invalid token length.")
    if not all(char.isalnum() or char in {"-", "_"} for char in cleaned):
        raise RuntimeError("Local token file has an invalid token format.")
    return cleaned


def _read_existing_private_token(token_path: Path) -> str:
    if os.name == "nt":
        return _read_existing_private_token_windows(token_path)
    before = os.lstat(token_path)
    if not stat.S_ISREG(before.st_mode) or stat.S_ISLNK(before.st_mode):
        raise RuntimeError("Local token path must be a regular non-symlink file.")
    if hasattr(os, "getuid") and before.st_uid != os.getuid():
        raise RuntimeError("Local token file is owned by another user.")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(token_path, flags)
    try:
        opened = os.fstat(descriptor)
        if (
            not stat.S_ISREG(opened.st_mode)
            or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino)
        ):
            raise RuntimeError("Local token file changed during secure open.")
        os.fchmod(descriptor, 0o600)
        raw = os.read(descriptor, 513)
        if len(raw) > 512:
            raise RuntimeError("Local token file is too large.")
    finally:
        os.close(descriptor)
    return _validate_token_value(raw.decode("utf-8", errors="strict"))


def _windows_token_security():
    import ntsecuritycon
    import pywintypes
    import win32api
    import win32con
    import win32security

    process_token = win32security.OpenProcessToken(
        win32api.GetCurrentProcess(),
        win32con.TOKEN_QUERY,
    )
    try:
        user_sid = win32security.GetTokenInformation(
            process_token,
            win32security.TokenUser,
        )[0]
    finally:
        process_token.Close()
    access = (
        ntsecuritycon.FILE_GENERIC_READ
        | ntsecuritycon.FILE_GENERIC_WRITE
        | ntsecuritycon.DELETE
        | ntsecuritycon.READ_CONTROL
        | ntsecuritycon.WRITE_DAC
    )
    dacl = win32security.ACL()
    dacl.AddAccessAllowedAce(win32security.ACL_REVISION, access, user_sid)
    descriptor = win32security.SECURITY_DESCRIPTOR()
    descriptor.SetSecurityDescriptorOwner(user_sid, False)
    descriptor.SetSecurityDescriptorDacl(True, dacl, False)
    descriptor.SetSecurityDescriptorControl(
        win32security.SE_DACL_PROTECTED,
        win32security.SE_DACL_PROTECTED,
    )
    security_attributes = pywintypes.SECURITY_ATTRIBUTES()
    security_attributes.SECURITY_DESCRIPTOR = descriptor
    return user_sid, dacl, security_attributes


def _create_private_token_windows(token_path: Path, value: str) -> None:
    import win32con
    import win32file

    _, _, security_attributes = _windows_token_security()
    handle = win32file.CreateFile(
        str(token_path),
        win32con.GENERIC_WRITE | win32con.READ_CONTROL | win32con.WRITE_DAC,
        0,
        security_attributes,
        win32con.CREATE_NEW,
        win32con.FILE_ATTRIBUTE_NORMAL,
        None,
    )
    try:
        win32file.WriteFile(handle, value.encode("utf-8"))
        win32file.FlushFileBuffers(handle)
    finally:
        handle.Close()


def _read_existing_private_token_windows(token_path: Path) -> str:
    import win32con
    import win32file
    import win32security

    file_flag_open_reparse_point = 0x00200000
    # Pywin32 parses SECURITY_INFORMATION as signed C long on Windows.
    protected_dacl_security_information = -0x80000000
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    before = os.lstat(token_path)
    attributes = int(getattr(before, "st_file_attributes", 0))
    if (
        not stat.S_ISREG(before.st_mode)
        or stat.S_ISLNK(before.st_mode)
        or attributes & reparse_flag
    ):
        raise RuntimeError("Local token path must be a regular non-reparse file.")
    user_sid, dacl, _ = _windows_token_security()
    handle = win32file.CreateFile(
        str(token_path),
        win32con.GENERIC_READ | win32con.READ_CONTROL | win32con.WRITE_DAC,
        0,
        None,
        win32con.OPEN_EXISTING,
        file_flag_open_reparse_point,
        None,
    )
    try:
        information = win32file.GetFileInformationByHandle(handle)
        attributes = int(information[0])
        if attributes & (
            win32con.FILE_ATTRIBUTE_DIRECTORY
            | win32con.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise RuntimeError("Local token path must be a regular non-reparse file.")
        security = win32security.GetSecurityInfo(
            handle,
            win32security.SE_FILE_OBJECT,
            win32security.OWNER_SECURITY_INFORMATION,
        )
        owner_sid = security.GetSecurityDescriptorOwner()
        if win32security.ConvertSidToStringSid(
            owner_sid
        ) != win32security.ConvertSidToStringSid(user_sid):
            raise RuntimeError("Local token file is owned by another user.")
        win32security.SetSecurityInfo(
            handle,
            win32security.SE_FILE_OBJECT,
            (
                win32security.DACL_SECURITY_INFORMATION
                | protected_dacl_security_information
            ),
            None,
            None,
            dacl,
            None,
        )
        raw = win32file.ReadFile(handle, 513)[1]
        if len(raw) > 512:
            raise RuntimeError("Local token file is too large.")
    finally:
        handle.Close()
    return _validate_token_value(raw.decode("utf-8", errors="strict"))
