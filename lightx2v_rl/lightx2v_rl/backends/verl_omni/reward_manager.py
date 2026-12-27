"""Preserve LightX2V reward detail keys with verl-omni named-model routing."""

from verl_omni.reward_loop.reward_manager import MultiVisualRewardManager


class LightX2VVisualRewardManager(MultiVisualRewardManager):
    async def run_single(self, data):
        output = await super().run_single(data)
        prefix = "reward/visual/"
        details = output["reward_extra_info"]
        details.update({name.removeprefix(prefix): value for name, value in details.items() if name.startswith(prefix)})
        return output
