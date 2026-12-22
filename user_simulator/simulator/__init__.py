"""Conversation rollout engine for Mind2Dialogue.

Public API:
    rollout_conversation(...) — main rollout loop
    generate_user_turn(...) — stateful user turn (state + behavior)
    generate_user_turn_vanilla(...) — vanilla user turn (no state)

The internals are split across submodules:
    rollout       — main loop, intent guessing, initial-state template
    user_turn     — stateful and vanilla user-turn generators
    parsing       — output parsing for <user_state>, <message>, JSON, end-tags
    persona_block — persona → prompt-block helpers
    behavior/     — behavior library, selection, and block rendering

Selected prompt and behavior helpers are re-exported for the diagnostic tools
and tests.
"""

from user_simulator.simulator.behavior import (
    _BEHAVIOR_ORDER,
    _BEHAVIOR_SPEC,
    _BEHAVIORS,
    _CTRL_SYSTEM_RENDERED,
    _DEFAULT_BEHAVIOR,
    _SIM_PROJECTION,
    _TMPL_CTRL_SYSTEM,
    _TMPL_CTRL_USER,
    _extract_bullets,
    _infer_disclosure_stage,
    _make_behavior_block,
    _select_behavior_random,
    _select_behavior_with_controller,
)
from user_simulator.simulator.parsing import (
    _extract_end_signal,
    _extract_json,
    _parse_user_output,
    _strip_tags,
)
from user_simulator.simulator.persona_block import (
    _persona_behavior_metadata_text,
    _persona_profile_summary,
)
from user_simulator.simulator.rollout import (
    _INITIAL_STATE,
    _TMPL_ASST_ORACLE,
    _TMPL_ASST_ORACLE_PROFILE_ONLY,
    _guess_intent,
    rollout_conversation,
)
from user_simulator.simulator.user_turn import (
    _TMPL_USER_S3,
    _TMPL_USER_VANILLA,
    generate_user_turn,
    generate_user_turn_vanilla,
)

__all__ = [
    "rollout_conversation",
    "generate_user_turn",
    "generate_user_turn_vanilla",
]
