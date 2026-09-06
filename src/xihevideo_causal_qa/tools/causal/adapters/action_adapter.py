from xihevideo_causal_qa.tools.causal.adapters.base import MappingLocalizationAdapter


class ActionLocalizationAdapter(MappingLocalizationAdapter):
    locator_role = "action"


__all__ = ["ActionLocalizationAdapter"]
