from xihevideo_causal_qa.tools.causal.adapters.base import MappingLocalizationAdapter


class TaskLocalizationAdapter(MappingLocalizationAdapter):
    locator_role = "task"


__all__ = ["TaskLocalizationAdapter"]
