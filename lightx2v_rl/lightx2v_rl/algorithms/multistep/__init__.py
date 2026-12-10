"""Sampling policies shared by multi-step image trainers."""

POLICY_SAMPLERS = {
    "flow_grpo": "sde",
    "flow_grpo_fast": "cps",
    "dancegrpo": "dance",
    "flow_dppo": "sde",
}
